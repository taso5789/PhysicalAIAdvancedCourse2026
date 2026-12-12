"""6自由度アームの運動学（指数積 PoE による順運動学・ヤコビアン・逆運動学）。

講義（応用編2 第2〜3回）の記法に合わせ、ツイストは (ω, v) の順に並べる。
MuJoCo には依存しない。モデル（assets/wipe_room.xml）との一致は tests/test_kinematics.py で確かめる。
"""
import math

import numpy as np

# ---- アームの寸法 [m]（零姿勢：アームを真上に伸ばした状態。座標系はアーム基部 {A}、x 前・y 左・z 上） ----
D1 = 0.10   # 基部（J1）から肩（J2）まで
L1 = 0.34   # 上腕（J2→J3）
L2 = 0.30   # 前腕（J3→J4）
D4 = 0.07   # J4 から手首中心（J5・J6 の交点）まで
D6 = 0.10   # 手首中心からパッド表面（ツール点）まで
H2, H3, H4 = D1, D1 + L1, D1 + L1 + L2
H5 = H4 + D4
H_TOOL = H5 + D6

# 関節の可動範囲 [rad]（MJCF と同じ値）
JOINT_LIMITS = np.array([[-2.8, 2.8], [-2.0, 2.0], [-2.7, 2.7], [-2.1, 2.1], [-1.7, 1.7], [-3.0, 3.0]])


def _screw(omega, q):
    """回転軸の向き omega と、軸上の1点 q から、空間系のスクリュー軸 (ω, v=-ω×q) を作る。"""
    omega = np.asarray(omega, dtype=float)
    return np.concatenate([omega, -np.cross(omega, np.asarray(q, dtype=float))])


# 空間系 {A} で表したスクリュー軸（列が各関節）。J1:z, J2〜J4:y, J5:x, J6:z
SLIST = np.column_stack([
    _screw([0, 0, 1], [0, 0, 0]),
    _screw([0, 1, 0], [0, 0, H2]),
    _screw([0, 1, 0], [0, 0, H3]),
    _screw([0, 1, 0], [0, 0, H4]),
    _screw([1, 0, 0], [0, 0, H5]),
    _screw([0, 0, 1], [0, 0, H5]),
])
# 零姿勢でのツール座標系（パッド表面の中心。z 軸がパッドの外向き法線）
M_HOME = np.eye(4)
M_HOME[2, 3] = H_TOOL


# ---------------------------------------------------------------- 剛体運動の基本演算
def skew(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def exp_so3(w):
    """回転ベクトル w（向き＝軸、大きさ＝角度）から回転行列を作る（ロドリゲスの式）。"""
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        return np.eye(3) + skew(w)
    k = skew(w / theta)
    return np.eye(3) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)


def log_so3(rot):
    """回転行列から回転ベクトルを求める。"""
    cos_theta = np.clip((np.trace(rot) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta < 1e-9:
        return np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]]) / 2.0
    if np.pi - theta < 1e-6:
        # 180度付近：対角成分から軸を求める
        axis = np.sqrt(np.maximum((np.diag(rot) + 1.0) / 2.0, 0.0))
        i = int(np.argmax(axis))
        axis = (rot[:, i] + np.eye(3)[i]) / (2.0 * axis[i])
        return theta * axis / np.linalg.norm(axis)
    return theta / (2.0 * np.sin(theta)) * np.array(
        [rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])


def exp_se3(screw, theta):
    """スクリュー軸 (ω, v) と変位 theta から同次変換行列 e^{[S]θ} を作る（‖ω‖=1 の回転関節用）。"""
    omega, v = screw[:3], screw[3:]
    transform = np.eye(4)
    k = skew(omega)
    transform[:3, :3] = np.eye(3) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)
    transform[:3, 3] = (np.eye(3) * theta + (1.0 - np.cos(theta)) * k + (theta - np.sin(theta)) * (k @ k)) @ v
    return transform


def log_se3(transform):
    """同次変換行列からツイスト (ω, v)·θ を求める（逆運動学の誤差に使う）。"""
    rot, p = transform[:3, :3], transform[:3, 3]
    w = log_so3(rot)
    theta = np.linalg.norm(w)
    if theta < 1e-9:
        return np.concatenate([w, p])
    k = skew(w / theta)
    g_inv = np.eye(3) / theta - 0.5 * k + (1.0 / theta - 0.5 / np.tan(theta / 2.0)) * (k @ k)
    return np.concatenate([w, (g_inv @ p) * theta])


def adjoint(transform):
    rot, p = transform[:3, :3], transform[:3, 3]
    adj = np.zeros((6, 6))
    adj[:3, :3] = rot
    adj[3:, 3:] = rot
    adj[3:, :3] = skew(p) @ rot
    return adj


def inverse(transform):
    rot, p = transform[:3, :3], transform[:3, 3]
    out = np.eye(4)
    out[:3, :3] = rot.T
    out[:3, 3] = -rot.T @ p
    return out


def make_transform(rot, p):
    out = np.eye(4)
    out[:3, :3] = rot
    out[:3, 3] = p
    return out


# ---------------------------------------------------------------- 順運動学とヤコビアン
def forward_kinematics(q, slist=SLIST, home=M_HOME):
    """順運動学 T(q) = e^{[S1]q1} … e^{[S6]q6} M。基部 {A} から見たツール座標系を返す。"""
    transform = np.eye(4)
    for i, angle in enumerate(q):
        transform = transform @ exp_se3(slist[:, i], angle)
    return transform @ home


def jacobian_space(q, slist=SLIST):
    """空間ヤコビアン。第 i 列は Ad(e^{[S1]q1}…e^{[S(i-1)]q(i-1)}) S_i。"""
    jac = np.zeros((6, len(q)))
    transform = np.eye(4)
    for i, angle in enumerate(q):
        jac[:, i] = adjoint(transform) @ slist[:, i]
        transform = transform @ exp_se3(slist[:, i], angle)
    return jac


def jacobian_body(q, slist=SLIST, home=M_HOME):
    """物体ヤコビアン（ツール座標系で表したツイスト）。"""
    return adjoint(inverse(forward_kinematics(q, slist, home))) @ jacobian_space(q, slist)


def jacobian_geometric(q, slist=SLIST, home=M_HOME):
    """ツール点の並進速度と角速度を、基部 {A} の向きで表すヤコビアン。(Jv, Jw) を返す。

    制御（τ = Jᵀ F）で使う。物体ヤコビアンの (ω_b, v_b) を回転行列で基部の向きに直したもの。
    """
    rot = forward_kinematics(q, slist, home)[:3, :3]
    jb = jacobian_body(q, slist, home)
    return rot @ jb[3:], rot @ jb[:3]


class ScrewExp:
    """1本のスクリュー軸の指数写像 e^{[S]θ} を速く計算する（θ に依らない行列を前もって作っておく）。"""

    def __init__(self, screw):
        k = skew(screw[:3])
        self.k, self.k2 = k, k @ k
        self.v, self.kv, self.k2v = screw[3:].copy(), k @ screw[3:], k @ k @ screw[3:]

    def __call__(self, theta):
        s, c = math.sin(theta), 1.0 - math.cos(theta)
        transform = np.eye(4)
        transform[:3, :3] += s * self.k + c * self.k2
        transform[:3, 3] = theta * self.v + c * self.kv + (theta - s) * self.k2v
        return transform


_ARM_EXP = [ScrewExp(SLIST[:, i]) for i in range(SLIST.shape[1])]


def tool_kinematics(q):
    """制御ループ用。ツール座標系 T と、並進・角速度のヤコビアン (Jv, Jw) を1回の走査で求める。

    forward_kinematics / jacobian_geometric と同じ結果を返す（tests/test_kinematics.py で照合）。
    空間ヤコビアンの列 (ω_i, v_i) を作りながら進み、最後にツール点の速度 v_i + ω_i × p に直す。
    """
    n = len(q)
    transform = np.eye(4)
    omega = np.empty((n, 3))
    linear = np.empty((n, 3))
    origin = np.empty((n, 3))
    for i in range(n):
        rot = transform[:3, :3]
        omega[i] = rot @ SLIST[:3, i]
        linear[i] = rot @ SLIST[3:, i]
        origin[i] = transform[:3, 3]
        transform = transform @ _ARM_EXP[i](q[i])
    tool = transform @ M_HOME
    jv = linear + cross_rows(omega, tool[:3, 3] - origin)     # v_i + p_i × ω_i + ω_i × p = v_i + ω_i × (p - p_i)
    return tool, jv.T, omega.T


def cross_rows(a, b):
    """行ごとの外積（np.cross は小さな配列では遅いので、成分で書く）。"""
    out = np.empty(np.broadcast_shapes(a.shape, b.shape))
    out[..., 0] = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
    out[..., 1] = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    out[..., 2] = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return out


def skew_rows(w):
    """(n, 3) のベクトルをまとめて (n, 3, 3) の歪対称行列にする。"""
    out = np.zeros(w.shape[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2] = -w[..., 2], w[..., 1]
    out[..., 1, 0], out[..., 1, 2] = w[..., 2], -w[..., 0]
    out[..., 2, 0], out[..., 2, 1] = -w[..., 1], w[..., 0]
    return out


# ---------------------------------------------------------------- 逆運動学
def inverse_kinematics(target, q0, *, limits=JOINT_LIMITS, tol_rot=1e-4, tol_pos=1e-5,
                       damping=0.02, max_iter=200, slist=SLIST, home=M_HOME):
    """減衰最小二乗法による数値逆運動学。(q, 収束したか) を返す。

    ツール座標系で見た誤差ツイスト V_b = log(T(q)^{-1} T_d) を、物体ヤコビアンで関節の修正量に直す。
    特異姿勢の近くでも発散しないよう、(J Jᵀ + λ²I)^{-1} を使う。
    """
    q = np.array(q0, dtype=float)
    for _ in range(max_iter):
        error = log_se3(inverse(forward_kinematics(q, slist, home)) @ target)
        if np.linalg.norm(error[:3]) < tol_rot and np.linalg.norm(error[3:]) < tol_pos:
            return q, True
        jb = jacobian_body(q, slist, home)
        step = jb.T @ np.linalg.solve(jb @ jb.T + damping ** 2 * np.eye(6), error)
        largest = np.max(np.abs(step))
        if largest > 0.3:           # 1回の修正量を抑える
            step *= 0.3 / largest
        q = np.clip(q + step, limits[:, 0], limits[:, 1])
    error = log_se3(inverse(forward_kinematics(q, slist, home)) @ target)
    return q, bool(np.linalg.norm(error[:3]) < tol_rot * 10 and np.linalg.norm(error[3:]) < tol_pos * 10)


def manipulability(q):
    """可操作度 sqrt(det(J Jᵀ))。0 に近いほど特異姿勢に近い。"""
    jv, jw = jacobian_geometric(q)
    jac = np.vstack([jv, jw])
    return float(np.sqrt(max(np.linalg.det(jac @ jac.T), 0.0)))
