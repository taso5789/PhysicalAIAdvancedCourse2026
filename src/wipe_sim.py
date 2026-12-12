"""ホワイトボード拭き取りのシミュレーション環境（応用編2）。

ロボットが使ってよい情報と、評価のためだけの真値を分けている。
  ロボットが使う：関節角・関節速度、車輪の回転角、手首の力覚センサ、頭部カメラ（色・距離）
  真値（評価・表示用）：ロボットやボードの位置、インクの残量、パッドとボードの接触力
インクは 1 cm 角のセルで表し、「押し付け圧 × こすった距離」に比例して薄くなる（消しゴム・イレーザーの摩耗モデル）。
"""
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

import kinematics as kin
from dynamics import ArmDynamics

XML = Path(__file__).resolve().parents[1] / "assets" / "wipe_room.xml"
COLORS = ["red", "green", "blue"]
ARM_JOINTS = ["j1", "j2", "j3", "j4", "j5", "j6"]

WHEEL_RADIUS = 0.12
WHEEL_SEPARATION = 0.47
CELL = 0.01                      # インクのセルの一辺 [m]
WRITABLE = (0.30, 0.20)          # 落書きが置かれる範囲（ボード中心から ±x, ±y）[m]
PAD_HALF = (0.07, 0.05)          # パッドの半分の寸法 [m]
PAD_AREA = 4 * PAD_HALF[0] * PAD_HALF[1]
PANEL_RGB = np.array([0.97, 0.97, 0.95])
ARM_STOWED = np.array([2.4, 1.9, -2.6, -1.5, 0.0, 0.0])    # アームをたたんだ姿勢（初期姿勢）[rad]

# インクの種類：色、摩耗係数 k [1/(Pa·m)]、落ち始める圧力 p0 [Pa]
#   1回こすったときに減る量 = k × max(p - p0, 0) × こすった距離
INKS = {
    "water": {"rgb": np.array([0.07, 0.07, 0.09]), "k": 0.020, "p0": 100.0, "label": "水性"},
    "oil": {"rgb": np.array([0.36, 0.12, 0.42]), "k": 0.016, "p0": 480.0, "label": "油性"},
}


# --------------------------------------------------------------------------- 落書きの生成
def stroke_cells(points, width=0.025):
    """折れ線（ボード座標 [m]）を太さ width でなぞり、インクが載るセル番号 (ix, iy) の配列を返す。"""
    nx, ny = round(WRITABLE[0] / CELL), round(WRITABLE[1] / CELL)
    ix, iy = np.meshgrid(np.arange(-nx, nx), np.arange(-ny, ny), indexing="ij")
    centers = np.stack([(ix + 0.5) * CELL, (iy + 0.5) * CELL], axis=-1).reshape(-1, 2)
    nearest = np.full(len(centers), np.inf)
    points = np.asarray(points, dtype=float)
    for a, b in zip(points[:-1], points[1:]):
        ab = b - a
        t = np.clip((centers - a) @ ab / max(ab @ ab, 1e-12), 0.0, 1.0)
        nearest = np.minimum(nearest, np.linalg.norm(centers - (a + t[:, None] * ab), axis=1))
    keep = nearest <= width / 2
    return np.stack([ix.reshape(-1)[keep], iy.reshape(-1)[keep]], axis=1)


def _smooth(points, rounds=3):
    """角を丸める（Chaikin の方法）。"""
    points = np.asarray(points, dtype=float)
    for _ in range(rounds):
        q = 0.75 * points[:-1] + 0.25 * points[1:]
        r = 0.25 * points[:-1] + 0.75 * points[1:]
        points = np.vstack([points[:1], np.stack([q, r], axis=1).reshape(-1, 2), points[-1:]])
    return points


def make_shape(shape, rng=None, center=(0.0, 0.0), size=0.14):
    """落書きの形を作る。shape は scribble / cross / circle / zigzag。"""
    rng = rng or np.random.default_rng(0)
    cx, cy = center
    if shape == "cross":
        cells = [stroke_cells([[cx - size, cy - size], [cx + size, cy + size]]),
                 stroke_cells([[cx - size, cy + size], [cx + size, cy - size]])]
        return np.unique(np.vstack(cells), axis=0)
    if shape == "circle":
        angle = np.linspace(0, 2 * np.pi, 49)
        return stroke_cells(np.stack([cx + size * np.cos(angle), cy + size * np.sin(angle)], axis=1))
    if shape == "zigzag":
        xs = np.linspace(cx - 1.8 * size, cx + 1.8 * size, 7)
        ys = cy + size * np.array([-1, 1, -1, 1, -1, 1, -1])
        return stroke_cells(np.stack([xs, ys], axis=1))
    if shape == "scribble":
        half = np.array([min(2.0 * size, WRITABLE[0] - 0.03), min(1.2 * size, WRITABLE[1] - 0.03)])
        points = np.array([cx, cy]) + rng.uniform(-half, half, size=(7, 2))
        return stroke_cells(_smooth(points))
    raise ValueError(f"未対応の形です: {shape}")


@dataclass
class BoardInk:
    """1枚のボードに描かれた落書き。"""
    kind: str                    # "water" / "oil"
    cells: np.ndarray            # (N, 2) セル番号
    shape: str = "scribble"

    @property
    def xy(self):
        """セル中心のボード座標 [m]。"""
        return (self.cells + 0.5) * CELL


def default_layout(seed=0):
    """標準の配置：赤＝水性の落書き、青＝油性の落書き、緑＝水性の落書き。"""
    rng = np.random.default_rng(seed)
    return {"red": BoardInk("water", make_shape("scribble", rng), "scribble"),
            "green": BoardInk("water", make_shape("zigzag", rng, size=0.10), "zigzag"),
            "blue": BoardInk("oil", make_shape("scribble", rng), "scribble")}


def parse_layout(spec, seed=0):
    """"red=water,green=none,blue=oil/cross" のような指定から配置を作る。

    色ごとに「インクの種類/形」を書く。形を省くと scribble、種類が none のボードには何も描かない。
    """
    rng = np.random.default_rng(seed)
    layout = {}
    for item in spec.split(","):
        color, _, value = item.strip().partition("=")
        kind, _, shape = value.partition("/")
        shape = shape or "scribble"
        if color not in COLORS or kind not in (*INKS, "none"):
            raise ValueError(f"配置の指定を読めません: {item}")
        if kind != "none":
            layout[color] = BoardInk(kind, make_shape(shape, rng, size=0.10 if shape == "zigzag" else 0.14), shape)
    return layout


# --------------------------------------------------------------------------- シミュレーション本体
class WipeSim:
    control_decimation = 2       # 制御周期 = 物理ステップ 2 回分（250 Hz）

    def __init__(self, layout=None, start=(0.0, 0.0, 0.0), seed=0, depth_scale=1.0, depth_noise=0.002,
                 force_noise=0.05):
        """layout: {色: BoardInk}。start: ロボットの初期位置 (x, y, 向き[rad])。

        depth_scale: 距離画像の倍率誤差（1.01 なら 1% 遠く見える）。カメラ較正の誤差を模擬する。
        """
        self.layout = default_layout(seed) if layout is None else layout
        self.rng = np.random.default_rng(seed)
        self.depth_scale, self.depth_noise, self.force_noise = depth_scale, depth_noise, force_noise
        spec = mujoco.MjSpec.from_file(str(XML))
        for color, ink in self.layout.items():
            body = spec.body(f"board_{color}")
            rgba = [*INKS[ink.kind]["rgb"], 1.0]
            for k, (x, y) in enumerate(ink.xy):
                body.add_geom(name=f"ink_{color}_{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                              size=[CELL / 2, CELL / 2, 0.0004], pos=[x, y, 0.0004], rgba=rgba,
                              contype=0, conaffinity=0)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.dt = m.opt.timestep
        self.control_dt = self.dt * self.control_decimation
        self.robot_body = m.body("robot").id
        self.pad_body = m.body("pad").id
        self.pad_geom = m.geom("pad").id
        self.tool_site = m.site("tool").id
        self.arm_qadr = np.array([m.joint(n).qposadr[0] for n in ARM_JOINTS])
        self.arm_dadr = np.array([m.joint(n).dofadr[0] for n in ARM_JOINTS])
        self.arm_act = np.array([m.actuator(f"m{i}").id for i in range(1, 7)])
        self.torque_limit = m.actuator_ctrlrange[self.arm_act, 1].copy()
        self.wheel_qadr = np.array([m.joint("left").qposadr[0], m.joint("right").qposadr[0]])
        self.wheel_act = np.array([m.actuator("left_motor").id, m.actuator("right_motor").id])
        self.force_adr = m.sensor("ft_force").adr[0]
        self.torque_adr = m.sensor("ft_torque").adr[0]
        self.arm_offset = m.body("arm_base").pos.copy()              # {R} から見たアーム基部 {A}
        # 力覚センサより先にある工具（パッド）の質量・重心と、センサ原点からツール点までのベクトル（センサ座標）
        mujoco.mj_forward(m, self.data)
        ft = m.site("ft").id
        rot_ft, p_ft = self.data.site_xmat[ft].reshape(3, 3), self.data.site_xpos[ft]
        tool_bodies = [self.pad_body]
        self.tool_mass = float(sum(m.body_mass[b] for b in tool_bodies))
        self.tool_com = rot_ft.T @ (sum(m.body_mass[b] * self.data.xipos[b] for b in tool_bodies) / self.tool_mass - p_ft)
        self.ft_to_tool = rot_ft.T @ (self.data.site_xpos[self.tool_site] - p_ft)
        cam = m.camera("head").id
        self.cam_id = cam
        self.cam_pos = m.cam_pos[cam].copy()                         # {R} から見たカメラの位置
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, m.cam_quat[cam])
        self.cam_rot = rot.reshape(3, 3)                             # 列＝カメラの x（右）・y（上）・z（後ろ）
        self.cam_fovy = float(m.cam_fovy[cam])
        self.dyn = ArmDynamics.from_mujoco(m, ARM_JOINTS, "arm_base")
        # ボードとインク
        self.boards = {}
        for color in COLORS:
            body = m.body(f"board_{color}").id
            ink = self.layout.get(color)
            geoms = np.array([m.geom(f"ink_{color}_{k}").id for k in range(len(ink.cells))]) if ink else np.array([], int)
            self.boards[color] = {"body": body, "ink": ink, "geoms": geoms,
                                  "amount": np.ones(len(geoms)), "xy": ink.xy if ink else np.zeros((0, 2))}
        self.board_of_geom = {}
        for color in COLORS:
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == self.boards[color]["body"] and m.geom_contype[g] != 0:
                    self.board_of_geom[g] = color
        sx, sy = np.meshgrid(np.linspace(-1, 1, 7) * PAD_HALF[0], np.linspace(-1, 1, 5) * PAD_HALF[1], indexing="ij")
        self._pad_samples = np.stack([sx.ravel(), sy.ravel(), np.zeros(sx.size)], axis=1)     # パッド表面上の点（ツール座標）
        self.arm_controller = None       # 制御周期ごとに呼ぶ関数 controller(sim) -> 関節トルク(6)
        self.on_step = []                # 物理ステップごとに呼ぶ関数（録画・記録用）
        self._renderers = {}
        self.reset(start)

    # ------------------------------------------------------------------ 初期化
    def reset(self, start=(0.0, 0.0, 0.0), arm=None):
        mujoco.mj_resetData(self.model, self.data)
        x, y, yaw = start
        self.data.qpos[0:2] = [x, y]
        self.data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.data.qpos[self.arm_qadr] = ARM_STOWED if arm is None else arm
        for board in self.boards.values():
            board["amount"][:] = 1.0
            self._paint(board, np.arange(len(board["geoms"])))
        mujoco.mj_forward(self.model, self.data)
        self._tick = 0
        self._base_target = np.zeros(2)          # 指令 (v, ω)
        self._base_command = np.zeros(2)         # 加速度制限をかけた後の指令
        self._wheel_hold = self.wheel_angles.copy()
        self._holding = True
        self.odom = np.zeros(3)                  # 車輪オドメトリによる自己位置 (x, y, θ)
        self._wheel_last = self.wheel_angles.copy()
        self._force_filtered = np.zeros(3)
        self._torque_filtered = np.zeros(3)
        self._wiping = None                      # (ボードの色, 直前のパッド位置)
        self.wiped_distance = 0.0                # 真値：接触したままこすった距離の合計 [m]
        self.contact_now = (0.0, None)           # 真値：直前のステップの（押している力, 触れているボード）
        self.tau = np.zeros(6)

    # ------------------------------------------------------------------ ロボットが読めるもの
    @property
    def time(self):
        return self.data.time

    @property
    def q(self):
        return self.data.qpos[self.arm_qadr].copy()

    @property
    def qd(self):
        return self.data.qvel[self.arm_dadr].copy()

    @property
    def wheel_angles(self):
        return self.data.qpos[self.wheel_qadr].copy()

    def tool_wrench(self):
        """パッドが外から受けている力とモーメント（ツール座標系、ツール点まわり）。

        力覚センサの値（ローパス後）から、パッド自身の重さを差し引く（工具の重力補償）。
        """
        rot = (kin.forward_kinematics(self.q))[:3, :3]              # {A} から見たツール（＝センサ）の向き
        weight = rot.T @ np.array([0.0, 0.0, -self.tool_mass * 9.81])  # センサ座標で見た工具の重さ
        # センサの値は「手首が工具を支える力」なので、符号を反転すると「工具が外から受ける力」になる
        force = -self._force_filtered - weight
        torque = -self._torque_filtered - np.cross(self.tool_com, weight)
        return force, torque - np.cross(self.ft_to_tool, force)

    def camera(self, width=640, height=360):
        """頭部カメラの色画像（uint8）と距離画像（光軸方向の距離 [m]、雑音と倍率誤差つき）。"""
        renderer = self._renderer(width, height)
        mujoco.mj_forward(self.model, self.data)
        renderer.update_scene(self.data, camera=self.cam_id)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().astype(float)
        renderer.disable_depth_rendering()
        depth = depth * self.depth_scale + self.rng.normal(scale=self.depth_noise, size=depth.shape)
        return rgb, depth

    def _renderer(self, width, height):
        key = (width, height)
        if key not in self._renderers:
            renderer = mujoco.Renderer(self.model, height=height, width=width)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0      # ロボットのカメラ画像には影を描かない（描画が速い）
            self._renderers[key] = renderer
        return self._renderers[key]

    @property
    def camera_model(self):
        """頭部カメラの較正値（認識部に渡す）。"""
        from board_perception import Camera
        return Camera(self.cam_pos, self.cam_rot, self.cam_fovy)

    def close(self):
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers = {}

    # ------------------------------------------------------------------ ロボットへの指令
    def drive(self, linear=0.0, angular=0.0):
        """台車の速度指令 [m/s], [rad/s]。0, 0 なら、その場で車輪の角度を保つ。"""
        self._base_target[:] = [linear, angular]

    def _control(self):
        # --- 台車：加速度を制限し、止まっているときは車輪を位置保持する
        step = np.array([1.0, 3.5]) * self.control_dt
        self._base_command += np.clip(self._base_target - self._base_command, -step, step)
        v, w = self._base_command
        angles = self.wheel_angles
        moving = abs(v) > 1e-4 or abs(w) > 1e-4 or np.any(np.abs(self._base_target) > 0)
        if moving:
            speeds = np.array([v - w * WHEEL_SEPARATION / 2, v + w * WHEEL_SEPARATION / 2]) / WHEEL_RADIUS
            self._holding = False
        else:
            if not self._holding:
                self._wheel_hold = angles.copy()
                self._holding = True
            speeds = 25.0 * (self._wheel_hold - angles)
        self.data.ctrl[self.wheel_act] = speeds
        # --- オドメトリ（車輪の回転角の差分から）
        delta = (angles - self._wheel_last) * WHEEL_RADIUS
        self._wheel_last = angles
        distance, turn = delta.mean(), (delta[1] - delta[0]) / WHEEL_SEPARATION
        self.odom[0] += distance * np.cos(self.odom[2] + turn / 2)
        self.odom[1] += distance * np.sin(self.odom[2] + turn / 2)
        self.odom[2] += turn
        # --- アーム
        if self.arm_controller is not None:
            self.tau = np.clip(self.arm_controller(self), -self.torque_limit, self.torque_limit)
        else:
            self.tau = np.clip(self.dyn.gravity_torque(self.q), -self.torque_limit, self.torque_limit)
        self.data.ctrl[self.arm_act] = self.tau

    def step(self, count=1):
        for _ in range(count):
            if self._tick % self.control_decimation == 0:
                self._control()
            mujoco.mj_step(self.model, self.data)
            self._tick += 1
            self._after_step()

    def run(self, seconds=None, until=None, timeout=30.0):
        """seconds 秒だけ進める。または until() が真になるまで進める（真になれば True）。"""
        if seconds is not None:
            self.step(round(seconds / self.dt))
            return True
        end = self.time + timeout
        while self.time < end:
            self.step(self.control_decimation)
            if until():
                return True
        return False

    def _after_step(self):
        # 力覚センサ：雑音を加え、1次ローパス（遮断 約25 Hz）を通す
        raw_force = self.data.sensordata[self.force_adr:self.force_adr + 3] + self.rng.normal(scale=self.force_noise, size=3)
        raw_torque = self.data.sensordata[self.torque_adr:self.torque_adr + 3] + self.rng.normal(scale=self.force_noise * 0.02, size=3)
        alpha = self.dt / (1.0 / (2 * np.pi * 25.0) + self.dt)
        self._force_filtered += alpha * (raw_force - self._force_filtered)
        self._torque_filtered += alpha * (raw_torque - self._torque_filtered)
        self._erase()
        for callback in self.on_step:
            callback(self)

    # ------------------------------------------------------------------ インクが消える仕組み（真値の側）
    def contact_force(self):
        """真値：パッドがボードを押している力の合計 [N] と、触れているボードの色（無ければ None）。"""
        total, touched = 0.0, None
        wrench = np.zeros(6)
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            other = contact.geom2 if contact.geom1 == self.pad_geom else contact.geom1 if contact.geom2 == self.pad_geom else None
            if other is None or other not in self.board_of_geom:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, wrench)
            total += wrench[0]
            touched = self.board_of_geom[other]
        return total, touched

    def _erase(self):
        force, color = self.contact_now = self.contact_force()
        if color is None or force <= 0.0:
            self._wiping = None
            return
        board = self.boards[color]
        rot_b = self.data.xmat[board["body"]].reshape(3, 3)
        p_b = self.data.xpos[board["body"]]
        rot_p = rot_b.T @ self.data.site_xmat[self.tool_site].reshape(3, 3)       # ボードから見たパッド表面（ツール座標系）
        centre = rot_b.T @ (self.data.site_xpos[self.tool_site] - p_b)            # パッド表面の中心
        if self._wiping is None or self._wiping[0] != color:
            self._wiping = (color, centre[:2].copy())
            return
        slid = float(np.linalg.norm(centre[:2] - self._wiping[1]))
        self._wiping = (color, centre[:2].copy())
        self.wiped_distance += slid
        # パッド表面のうち、板面に触れている割合（傾いて片当たりしていると小さくなる）
        height = (self._pad_samples @ rot_p.T + centre)[:, 2]
        fraction = max(np.mean(height < 0.001), 1.0 / len(height))
        pressure = force / (PAD_AREA * fraction)
        if len(board["geoms"]) == 0 or slid <= 0.0:
            return
        local = (np.column_stack([board["xy"], np.zeros(len(board["xy"]))]) - centre) @ rot_p     # ツール座標でのセル位置
        under = ((np.abs(local[:, 0]) <= PAD_HALF[0]) & (np.abs(local[:, 1]) <= PAD_HALF[1])
                 & (local[:, 2] < 0.001) & (board["amount"] > 0))
        if not under.any():
            return
        ink = INKS[board["ink"].kind]
        index = np.flatnonzero(under)
        board["amount"][index] = np.maximum(board["amount"][index] - ink["k"] * max(pressure - ink["p0"], 0.0) * slid, 0.0)
        self._paint(board, index)

    def _paint(self, board, index):
        if len(index) == 0:
            return
        amount = board["amount"][index, None]
        rgb = INKS[board["ink"].kind]["rgb"] * amount + PANEL_RGB * (1 - amount)
        self.model.geom_rgba[board["geoms"][index], :3] = rgb

    # ------------------------------------------------------------------ 真値（評価・表示用。ロボットの判断には使わない）
    def ink_remaining(self, color):
        """真値：残っているインクの割合（0〜1）。落書きが無いボードは 0。"""
        amount = self.boards[color]["amount"]
        return float(amount.mean()) if len(amount) else 0.0

    def robot_pose(self):
        """真値：ワールド座標でのロボットの (x, y, 向き)。"""
        rot = self.data.xmat[self.robot_body].reshape(3, 3)
        return np.array([*self.data.xpos[self.robot_body][:2], np.arctan2(rot[1, 0], rot[0, 0])])

    def board_in_robot(self, color):
        """真値：ロボット座標系 {R} から見たボード座標系（4x4）。"""
        rot_r = self.data.xmat[self.robot_body].reshape(3, 3)
        body = self.boards[color]["body"]
        return kin.make_transform(rot_r.T @ self.data.xmat[body].reshape(3, 3),
                                  rot_r.T @ (self.data.xpos[body] - self.data.xpos[self.robot_body]))

    def tool_in_world(self):
        return self.data.site_xpos[self.tool_site].copy(), self.data.site_xmat[self.tool_site].reshape(3, 3).copy()
