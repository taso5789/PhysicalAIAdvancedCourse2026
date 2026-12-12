"""動力学ライブラリ（src/dynamics.py）を、MuJoCo の計算結果と照合する。API は呼ばない。"""
import sys
import unittest
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import kinematics as kin  # noqa: E402
from dynamics import ArmDynamics  # noqa: E402

ARM_JOINTS = ["j1", "j2", "j3", "j4", "j5", "j6"]


class DynamicsAgainstMujoco(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "wipe_room.xml"))
        cls.data = mujoco.MjData(cls.model)
        cls.qadr = [cls.model.joint(name).qposadr[0] for name in ARM_JOINTS]
        cls.dadr = [cls.model.joint(name).dofadr[0] for name in ARM_JOINTS]
        cls.dyn = ArmDynamics.from_mujoco(cls.model, ARM_JOINTS, "arm_base")
        cls.rng = np.random.default_rng(1)

    def reference(self, q, qd):
        """台車を静止させたときの、アームの慣性行列とバイアス力（MuJoCo による）。"""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qadr] = q
        self.data.qvel[self.dadr] = qd
        mujoco.mj_forward(self.model, self.data)
        full = np.zeros((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, self.data, full)
        return full[np.ix_(self.dadr, self.dadr)], self.data.qfrc_bias[self.dadr].copy()

    def random_state(self):
        lim = kin.JOINT_LIMITS
        return self.rng.uniform(lim[:, 0], lim[:, 1]), self.rng.normal(scale=1.5, size=6)

    def test_total_mass_matches_model(self):
        arm = self.model.body("link1").id
        self.assertAlmostEqual(self.dyn.masses.sum(), self.model.body_subtreemass[arm], places=9)

    def test_mass_matrix_matches_model(self):
        worst = 0.0
        for _ in range(50):
            q, qd = self.random_state()
            mass, _ = self.reference(q, qd)
            own = self.dyn.mass_matrix(q)
            np.testing.assert_allclose(own, own.T, atol=1e-12)
            worst = max(worst, np.abs(own - mass).max())
        self.assertLess(worst, 1e-9)

    def test_bias_and_gravity_match_model(self):
        worst = 0.0
        for _ in range(50):
            q, qd = self.random_state()
            _, bias = self.reference(q, qd)
            worst = max(worst, np.abs(self.dyn.bias(q, qd) - bias).max())
            _, gravity = self.reference(q, np.zeros(6))
            worst = max(worst, np.abs(self.dyn.gravity_torque(q) - gravity).max())
        self.assertLess(worst, 1e-9)

    def test_inverse_dynamics_matches_model(self):
        worst = 0.0
        for _ in range(50):
            q, qd = self.random_state()
            qdd = self.rng.normal(scale=5.0, size=6)
            mass, bias = self.reference(q, qd)
            worst = max(worst, np.abs(self.dyn.inverse_dynamics(q, qd, qdd) - (mass @ qdd + bias)).max())
        self.assertLess(worst, 1e-8)


if __name__ == "__main__":
    unittest.main()
