"""アームの制御器（応用編2 第5回「ロボット制御」の内容を自前で実装）。

  JointMove      … 関節空間の軌道追従。計算トルク法 τ = M(q)(q̈_d + Kp e + Kd ė) + h(q, q̇)
  WipeController … 手先のインピーダンス制御＋板面の法線方向だけ力制御（ハイブリッド制御）
                   force_control=False にすると、同じ経路を高剛性の位置制御だけでなぞる（比較用）

どちらも、sim が制御周期ごとに controller(sim) を呼び、関節トルク（6個）を受け取る。
制御器が使うのは、関節角・関節速度・力覚センサの値と、自前の運動学・動力学モデルだけ。
"""
import numpy as np

import kinematics as kin


def quintic(s):
    """5次多項式の時間スケーリング。s∈[0,1] に対して (位置, 速度, 加速度) の係数を返す。両端で速度・加速度が 0。"""
    s = min(max(s, 0.0), 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5, 30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4, 60 * s - 180 * s ** 2 + 120 * s ** 3


class Trapezoid:
    """台形速度プロファイル。長さ length を、最高速度 v_max・加速度 a_max で進む。"""

    def __init__(self, length, v_max, a_max):
        self.length = max(float(length), 0.0)
        self.a = a_max
        self.v = min(v_max, np.sqrt(self.length * a_max)) if self.length > 0 else 0.0   # 短い区間は三角形になる
        self.t_ramp = self.v / a_max if self.length > 0 else 0.0
        self.duration = self.length / self.v + self.t_ramp if self.length > 0 else 0.0

    def at(self, t):
        """時刻 t での (進んだ距離, 速さ)。"""
        if self.length <= 0 or t >= self.duration:
            return self.length, 0.0
        if t <= 0:
            return 0.0, 0.0
        if t < self.t_ramp:
            return 0.5 * self.a * t * t, self.a * t
        if t > self.duration - self.t_ramp:
            left = self.duration - t
            return self.length - 0.5 * self.a * left * left, self.a * left
        return self.v * (t - self.t_ramp / 2), self.v


class JointMove:
    """関節空間で q_goal まで滑らかに動き、その後は q_goal を保持する（計算トルク法）。"""

    def __init__(self, dyn, q_start, q_goal, duration, kp=225.0, kd=30.0):
        self.dyn = dyn
        self.q_start = np.array(q_start, dtype=float)
        self.q_goal = np.array(q_goal, dtype=float)
        self.duration = max(float(duration), 1e-3)
        self.kp, self.kd = kp, kd
        self.t0 = None
        self.error = np.inf

    def __call__(self, sim):
        if self.t0 is None:
            self.t0 = sim.time
        s, ds, dds = quintic((sim.time - self.t0) / self.duration)
        if sim.time - self.t0 >= self.duration:
            ds = dds = 0.0
        span = self.q_goal - self.q_start
        q_ref = self.q_start + s * span
        qd_ref = ds / self.duration * span
        qdd_ref = dds / self.duration ** 2 * span
        q, qd = sim.q, sim.qd
        self.error = float(np.abs(self.q_goal - q).max())
        adjoints = self.dyn.link_adjoints(q)
        accel = qdd_ref + self.kp * (q_ref - q) + self.kd * (qd_ref - qd)
        # 慣性行列で加速度をトルクに直し、コリオリ・重力・粘性摩擦を打ち消す
        return self.dyn.mass_matrix(q, adjoints) @ accel + self.dyn.bias(q, qd, adjoints) + self.dyn.damping * qd

    def done(self, sim, tolerance=0.01):
        return self.t0 is not None and sim.time - self.t0 >= self.duration and self.error < tolerance


class WipeController:
    """板面を、決めた力で押しながら経路をなぞる。

    座標はすべてアーム基部 {A}。board は板面の座標系（4x4。原点＝ボード中心、x＝右、y＝上、z＝法線）で、
    カメラで推定した値を渡す。実際の板面とのずれは、接触するまで近づくこと（ガード付き移動）と、
    法線方向の力制御で吸収する。

    段階：approach（近づく）→ settle（力を立ち上げる）→ stroke（経路をなぞる）→ lift（離れる）→ done
    """

    def __init__(self, dyn, board, path, force=8.0, speed=0.12, force_control=True,
                 k_tangent=1500.0, d_tangent=70.0, k_normal=800.0, d_normal=60.0,
                 k_rot=(4.0, 4.0, 12.0), d_rot=(0.5, 0.5, 1.0), kf_p=0.3, kf_i=6.0,
                 contact_threshold=1.5, approach_speed=0.03, max_travel=0.12, press_depth=0.0):
        self.dyn = dyn
        self.origin = board[:3, 3].copy()
        self.x_axis, self.y_axis, self.normal = board[:3, 0].copy(), board[:3, 1].copy(), board[:3, 2].copy()
        # 目標姿勢：パッドの法線（ツール z）を板に向け、パッドの長辺（ツール x）をボードの x に合わせる
        self.rot_d = np.column_stack([self.x_axis, -self.y_axis, -self.normal])
        self.path = [np.asarray(p, dtype=float) for p in path]
        self.force_d, self.speed, self.force_control = float(force), float(speed), force_control
        self.k_tangent, self.d_tangent, self.k_normal, self.d_normal = k_tangent, d_tangent, k_normal, d_normal
        self.k_rot, self.d_rot = np.asarray(k_rot, dtype=float), np.asarray(d_rot, dtype=float)
        self.kf_p, self.kf_i = kf_p, kf_i
        self.contact_threshold, self.approach_speed, self.max_travel = contact_threshold, approach_speed, max_travel
        self.press_depth = press_depth            # 位置制御だけのとき、推定した板面からどれだけ押し込むか [m]
        self.phase = "approach"
        self.t_phase = None
        self.x_ref = None                         # 目標位置（{A}）
        self.v_ref = np.zeros(3)
        self.integral = 0.0
        self.force_cmd = 0.0
        self.segment = 0
        self.profile = None
        self.contact_offset = None                # 接触して分かった板面の位置と、推定との差 [m]（＋は推定より手前）
        self.forces = []                          # なぞっている間の押し付け力（力覚センサ）
        self.failed = None
        self.torque_force = np.zeros(3)

    # ------------------------------------------------------------ 経路
    def point(self, xy):
        """ボード座標 (x, y) の点を {A} で表す（推定した板面の上）。"""
        return self.origin + xy[0] * self.x_axis + xy[1] * self.y_axis

    def start_pose(self, standoff=0.04):
        """最初の経由点の手前（法線方向に standoff だけ離れた所）の目標姿勢。逆運動学に渡す。"""
        return kin.make_transform(self.rot_d, self.point(self.path[0]) + standoff * self.normal)

    def _next_segment(self, now):
        self.segment += 1
        if self.segment >= len(self.path):
            self.profile = None
            return False
        a, b = self.path[self.segment - 1], self.path[self.segment]
        self.profile = Trapezoid(np.linalg.norm(b - a), self.speed, 0.5)
        self.t_phase = now
        return True

    # ------------------------------------------------------------ 制御則
    def __call__(self, sim):
        now, dt = sim.time, sim.control_dt
        q, qd = sim.q, sim.qd
        tool, jv, jw = kin.tool_kinematics(q)
        x, rot = tool[:3, 3], tool[:3, :3]
        v, omega = jv @ qd, jw @ qd
        force_tool, _ = sim.tool_wrench()
        pressing = -force_tool[2]                 # 板を押している力（ツール z の負方向に押し返される）
        n = self.normal
        if self.t_phase is None:
            self.t_phase = now
            self.x_ref = x.copy()
            self.x_start = x.copy()
        force_mode = False

        if self.phase == "approach":
            # ガード付き移動：一定速度で板に近づき、力を感じたら止まる
            self.x_ref = self.x_ref - n * self.approach_speed * dt
            self.v_ref = -n * self.approach_speed
            travelled = (self.x_start - self.x_ref) @ n
            if self.force_control and pressing > self.contact_threshold:
                self.contact_offset = float((x - self.origin) @ n)
                self.phase, self.t_phase, self.force_cmd = "settle", now, pressing
                self.x_ref = x.copy()
            elif not self.force_control and (self.x_ref - self.origin) @ n <= -self.press_depth:
                self.phase, self.t_phase = "settle", now
            elif travelled > self.max_travel:
                self.failed = "板面に触れませんでした"
                self.phase, self.t_phase = "lift", now
                self.lift_from = x.copy()
        elif self.phase == "settle":
            self.v_ref = np.zeros(3)
            force_mode = self.force_control
            self.force_cmd = min(self.force_d, self.force_cmd + self.force_d / 0.4 * dt)
            if now - self.t_phase > 0.7:
                self.phase, self.segment = "stroke", 0
                if not self._next_segment(now):
                    self.phase, self.t_phase = "lift", now
                    self.lift_from = x.copy()
        elif self.phase == "stroke":
            force_mode = self.force_control
            self.force_cmd = self.force_d
            a, b = self.path[self.segment - 1], self.path[self.segment]
            distance, speed = self.profile.at(now - self.t_phase)
            direction = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            xy = a + direction * distance
            depth = (self.x_ref - self.origin) @ n            # 法線方向の目標は変えない（力制御中は使わない）
            self.x_ref = self.point(xy) + depth * n
            self.v_ref = speed * (direction[0] * self.x_axis + direction[1] * self.y_axis)
            self.forces.append(pressing)
            if now - self.t_phase >= self.profile.duration and not self._next_segment(now):
                self.phase, self.t_phase = "lift", now
                self.lift_from = x.copy()
        elif self.phase == "lift":
            s, ds, _ = quintic((now - self.t_phase) / 1.0)
            self.x_ref = self.lift_from + n * 0.06 * s
            self.v_ref = n * 0.06 * ds
            if now - self.t_phase > 1.2:
                self.phase = "done"
        # done：最後の目標を保持

        # --- 並進：接線方向はばね・ダンパ（インピーダンス）、法線方向は位置または力
        error, d_error = self.x_ref - x, self.v_ref - v
        tangent = np.eye(3) - np.outer(n, n)
        force = self.k_tangent * (tangent @ error) + self.d_tangent * (tangent @ d_error)
        if force_mode:
            self.integral = float(np.clip(self.integral + self.kf_i * (self.force_cmd - pressing) * dt, -8.0, 8.0))
            push = self.force_cmd + self.kf_p * (self.force_cmd - pressing) + self.integral
            force += -n * push - n * self.d_normal * (n @ v)
        else:
            force += n * (self.k_normal * (n @ error) + self.d_normal * (n @ d_error))
        # --- 回転：姿勢の誤差（回転ベクトル）に、ツール座標で定義したばねをかける。面内2軸は柔らかくして面にならわせる
        rot_error = kin.log_so3(self.rot_d @ rot.T)
        moment = rot @ (self.k_rot * (rot.T @ rot_error) - self.d_rot * (rot.T @ omega))
        self.torque_force = force
        # τ = Jᵀ F + 重力・コリオリの補償
        return jv.T @ force + jw.T @ moment + self.dyn.bias(q, qd)

    def done(self, sim=None):
        return self.phase == "done"

    def summary(self):
        forces = np.array(self.forces) if self.forces else np.zeros(1)
        return {"contact_offset": self.contact_offset, "force_mean": float(forces.mean()),
                "force_std": float(forces.std()), "force_max": float(forces.max()),
                "force_min": float(forces.min()), "failed": self.failed}
