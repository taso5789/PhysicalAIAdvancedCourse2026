"""6自由度アームの動力学（ニュートン・オイラー法による逆動力学・慣性行列・重力トルク）。

講義（応用編2 第4回）の「ツイスト・レンチによる再帰計算」をそのまま実装している。
  往路：基部から手先へ、各リンクのツイスト V_i と加速度 V̇_i を求める
  復路：手先から基部へ、各リンクに必要なレンチ F_i を求め、関節トルク τ_i = F_iᵀ A_i を得る
計算は numpy のみ。リンクの質量・重心・慣性は MJCF から読み取る（実機での URDF に相当）。
MuJoCo の結果との一致は tests/test_dynamics.py で確かめる。
"""
import numpy as np

import kinematics as kin


def ad(twist):
    """リー括弧の行列 [ad_V]。ad_V1(V2) = [V1, V2]。"""
    out = np.zeros((6, 6))
    out[:3, :3] = out[3:, 3:] = kin.skew(twist[:3])
    out[3:, :3] = kin.skew(twist[3:])
    return out


class ArmDynamics:
    """剛体リンク＋回転子慣性（armature）のモデル。座標系はアーム基部 {A}。"""

    def __init__(self, masses, coms, inertias, armature, damping, slist=kin.SLIST, gravity=9.81):
        self.n = len(masses)
        self.masses = np.asarray(masses, dtype=float)
        self.coms = np.asarray(coms, dtype=float)          # 零姿勢での各リンク重心（{A} 座標）
        self.inertias = np.asarray(inertias, dtype=float)  # 重心まわりの慣性テンソル（零姿勢で {A} と同じ向き）
        self.armature = np.asarray(armature, dtype=float)
        self.damping = np.asarray(damping, dtype=float)    # 関節の粘性摩擦係数
        self.slist = np.asarray(slist, dtype=float)
        self.gravity = float(gravity)
        # リンク座標系 {i} は重心に置き、零姿勢で {A} と同じ向きにする
        # リンク座標系 {i} は重心に置き、零姿勢で {A} と同じ向きにする（そのため M_{i,i-1} は並進だけになる）
        homes = [kin.make_transform(np.eye(3), com) for com in self.coms]
        self.axes = np.array([kin.adjoint(kin.inverse(homes[i])) @ self.slist[:, i] for i in range(self.n)])  # A_i
        self.spatial_inertia = np.zeros((self.n, 6, 6))                                                       # G_i
        self.spatial_inertia[:, :3, :3] = self.inertias
        self.spatial_inertia[:, 3:, 3:] = self.masses[:, None, None] * np.eye(3)
        previous = np.vstack([np.zeros(3), self.coms[:-1]])
        self._home_p = previous - self.coms          # M_{i,i-1} の並進：{i} から見た {i-1} の原点
        self._axis_ad = np.array([ad(axis) for axis in self.axes])     # [ad_{A_i}]
        # e^{-[A_i]q_i} をまとめて計算するための前計算（ロドリゲスの式の、角度に依らない部分）
        self._k = kin.skew_rows(self.axes[:, :3])
        self._k2 = self._k @ self._k
        self._v = self.axes[:, 3:]
        self._kv = np.einsum("nij,nj->ni", self._k, self._v)
        self._k2v = np.einsum("nij,nj->ni", self._k2, self._v)

    # ------------------------------------------------------------ モデルの読み取り
    @classmethod
    def from_mujoco(cls, model, joint_names, base_body, slist=kin.SLIST):
        """コンパイル済みの MuJoCo モデルから、リンクの質量・重心・慣性を読み取る。

        アームの関節より先にあるボディ（工具の取付部や、受動ジンバルで支えたパッド）は、最後のリンクに合成する。
        """
        import mujoco

        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)                      # 零姿勢
        base = model.body(base_body).id
        rot_base, p_base = data.xmat[base].reshape(3, 3), data.xpos[base]
        joint_ids = [model.joint(name).id for name in joint_names]
        link_bodies = [int(model.jnt_bodyid[j]) for j in joint_ids]

        def owner(body):
            """そのボディが属するリンクの番号（アームの外なら None）。"""
            while body > 0:
                if body in link_bodies:
                    return link_bodies.index(body)
                body = int(model.body_parentid[body])
            return None

        groups = [[] for _ in joint_ids]
        for body in range(model.nbody):
            index = owner(body)
            if index is not None:
                groups[index].append(body)
        masses, coms, inertias = [], [], []
        for bodies in groups:
            mass = sum(model.body_mass[b] for b in bodies)
            com = sum(model.body_mass[b] * data.xipos[b] for b in bodies) / mass
            inertia = np.zeros((3, 3))
            for b in bodies:
                rot = data.ximat[b].reshape(3, 3)
                offset = data.xipos[b] - com
                inertia += rot @ np.diag(model.body_inertia[b]) @ rot.T     # 平行軸の定理で合成
                inertia += model.body_mass[b] * (offset @ offset * np.eye(3) - np.outer(offset, offset))
            masses.append(mass)
            coms.append(rot_base.T @ (com - p_base))
            inertias.append(rot_base.T @ inertia @ rot_base)
        dofs = [int(model.jnt_dofadr[j]) for j in joint_ids]
        return cls(masses, coms, inertias, model.dof_armature[dofs], model.dof_damping[dofs],
                   slist=slist, gravity=-model.opt.gravity[2])

    # ------------------------------------------------------------ 逆動力学
    def link_adjoints(self, q):
        """Ad(T_{i,i-1})：{i-1} のツイストを {i} で表す行列。T_{i,i-1} = e^{-[A_i]q_i} M_{i,i-1}。全リンク分を返す。"""
        theta = -np.asarray(q, dtype=float)
        s, c = np.sin(theta), 1.0 - np.cos(theta)
        rot = np.eye(3) + s[:, None, None] * self._k + c[:, None, None] * self._k2
        p = theta[:, None] * self._v + c[:, None] * self._kv + (theta - s)[:, None] * self._k2v
        p = p + np.einsum("nij,nj->ni", rot, self._home_p)
        adj = np.zeros((self.n, 6, 6))
        adj[:, :3, :3] = adj[:, 3:, 3:] = rot
        adj[:, 3:, :3] = kin.skew_rows(p) @ rot
        return adj

    def inverse_dynamics(self, q, qd, qdd, gravity=True, adjoints=None):
        """τ = M(q) q̈ + c(q, q̇) + g(q)。ニュートン・オイラー法（往路・復路の再帰）。粘性摩擦は含めない。"""
        if adjoints is None:
            adjoints = self.link_adjoints(q)
        twist = np.zeros(6)
        accel = np.zeros(6)
        if gravity:
            accel[5] = self.gravity      # 重力は「基部が上向きに g で加速している」として扱う
        twists = np.empty((self.n, 6))
        accels = np.empty((self.n, 6))
        for i in range(self.n):          # 往路：V_i = Ad V_{i-1} + A_i q̇_i、V̇_i = Ad V̇_{i-1} + [V_i, A_i] q̇_i + A_i q̈_i
            twist = adjoints[i] @ twist + self.axes[i] * qd[i]
            accel = adjoints[i] @ accel - (self._axis_ad[i] @ twist) * qd[i] + self.axes[i] * qdd[i]   # [V, A] = -[A, V]
            twists[i] = twist
            accels[i] = accel
        # 各リンクに必要なレンチ G_i V̇_i - ad_{V_i}ᵀ G_i V_i（全リンク分をまとめて計算）
        momentum = np.einsum("nij,nj->ni", self.spatial_inertia, twists)
        need = np.einsum("nij,nj->ni", self.spatial_inertia, accels)
        omega, v = twists[:, :3], twists[:, 3:]
        need[:, :3] += kin.cross_rows(omega, momentum[:, :3]) + kin.cross_rows(v, momentum[:, 3:])
        need[:, 3:] += kin.cross_rows(omega, momentum[:, 3:])
        tau = np.zeros(self.n)
        wrench = np.zeros(6)
        for i in reversed(range(self.n)):   # 復路：F_i = Adᵀ F_{i+1} + （リンク i に必要なレンチ）、τ_i = F_iᵀ A_i
            if i + 1 < self.n:
                wrench = adjoints[i + 1].T @ wrench
            wrench = wrench + need[i]
            tau[i] = wrench @ self.axes[i]
        return tau + self.armature * np.asarray(qdd, dtype=float)

    def bias(self, q, qd, adjoints=None):
        """コリオリ・遠心力と重力の項 h(q, q̇) = c(q, q̇) + g(q)。"""
        return self.inverse_dynamics(q, qd, np.zeros(self.n), adjoints=adjoints)

    def gravity_torque(self, q):
        return self.inverse_dynamics(q, np.zeros(self.n), np.zeros(self.n))

    def mass_matrix(self, q, adjoints=None):
        """慣性行列 M(q)。逆動力学を q̇=0・重力なし・単位加速度で解いたものを、6列まとめて計算する。"""
        if adjoints is None:
            adjoints = self.link_adjoints(q)
        accel = np.zeros((6, self.n))            # 各列が「関節 j だけ単位加速度」のときの V̇_i
        accels = []
        for i in range(self.n):
            accel = adjoints[i] @ accel
            accel[:, i] += self.axes[i]
            accels.append(accel)
        mass = np.zeros((self.n, self.n))
        wrench = np.zeros((6, self.n))
        for i in reversed(range(self.n)):
            if i + 1 < self.n:
                wrench = adjoints[i + 1].T @ wrench
            wrench = wrench + self.spatial_inertia[i] @ accels[i]
            mass[i] = self.axes[i] @ wrench
        return mass + np.diag(self.armature)
