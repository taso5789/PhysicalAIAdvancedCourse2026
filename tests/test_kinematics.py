"""運動学ライブラリ（src/kinematics.py）を、MuJoCo のモデルと照合する。API は呼ばない。"""
import sys
import unittest
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import kinematics as kin  # noqa: E402

ARM_JOINTS = ["j1", "j2", "j3", "j4", "j5", "j6"]


class KinematicsAgainstMujoco(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "wipe_room.xml"))
        cls.data = mujoco.MjData(cls.model)
        cls.qadr = [cls.model.joint(name).qposadr[0] for name in ARM_JOINTS]
        cls.dadr = [cls.model.joint(name).dofadr[0] for name in ARM_JOINTS]
        cls.tool = cls.model.site("tool").id
        cls.base = cls.model.body("arm_base").id
        cls.rng = np.random.default_rng(0)

    def random_q(self):
        lim = kin.JOINT_LIMITS
        return self.rng.uniform(lim[:, 0], lim[:, 1])

    def set_q(self, q):
        self.data.qpos[self.qadr] = q
        mujoco.mj_forward(self.model, self.data)

    def tool_in_base(self):
        rot_base = self.data.xmat[self.base].reshape(3, 3)
        p_base = self.data.xpos[self.base]
        rot = rot_base.T @ self.data.site_xmat[self.tool].reshape(3, 3)
        p = rot_base.T @ (self.data.site_xpos[self.tool] - p_base)
        return kin.make_transform(rot, p)

    def test_joint_limits_match_model(self):
        for i, name in enumerate(ARM_JOINTS):
            np.testing.assert_allclose(self.model.joint(name).range, kin.JOINT_LIMITS[i])

    def test_forward_kinematics_matches_model(self):
        worst = 0.0
        for _ in range(200):
            q = self.random_q()
            self.set_q(q)
            error = np.abs(kin.forward_kinematics(q) - self.tool_in_base()).max()
            worst = max(worst, error)
        self.assertLess(worst, 1e-9)

    def test_jacobian_matches_model(self):
        rot_base = None
        worst = 0.0
        for _ in range(100):
            q = self.random_q()
            self.set_q(q)
            rot_base = self.data.xmat[self.base].reshape(3, 3)
            jacp = np.zeros((3, self.model.nv))
            jacr = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.tool)
            jv, jw = kin.jacobian_geometric(q)
            worst = max(worst, np.abs(rot_base.T @ jacp[:, self.dadr] - jv).max(),
                        np.abs(rot_base.T @ jacr[:, self.dadr] - jw).max())
        self.assertLess(worst, 1e-9)

    def test_fast_tool_kinematics_matches_reference(self):
        for _ in range(50):
            q = self.random_q()
            tool, jv, jw = kin.tool_kinematics(q)
            ref_jv, ref_jw = kin.jacobian_geometric(q)
            np.testing.assert_allclose(tool, kin.forward_kinematics(q), atol=1e-12)
            np.testing.assert_allclose(jv, ref_jv, atol=1e-12)
            np.testing.assert_allclose(jw, ref_jw, atol=1e-12)

    def test_space_and_body_jacobians_are_consistent(self):
        q = self.random_q()
        transform = kin.forward_kinematics(q)
        np.testing.assert_allclose(kin.adjoint(transform) @ kin.jacobian_body(q), kin.jacobian_space(q), atol=1e-12)

    def test_exp_log_round_trip(self):
        for _ in range(50):
            twist = self.rng.normal(size=6) * np.array([1, 1, 1, 0.3, 0.3, 0.3])
            theta = np.linalg.norm(twist[:3])
            transform = kin.exp_se3(twist / theta, theta)
            np.testing.assert_allclose(kin.log_se3(transform), twist, atol=1e-9)

    def test_inverse_kinematics_reaches_reachable_poses(self):
        solved = 0
        for _ in range(40):
            q_true = self.rng.uniform([-1.0, -0.6, 0.6, -0.6, -0.8, -1.0], [1.0, 0.6, 2.0, 1.2, 0.8, 1.0])
            target = kin.forward_kinematics(q_true)
            q, ok = kin.inverse_kinematics(target, q_true + self.rng.normal(scale=0.25, size=6))
            if ok:
                solved += 1
                np.testing.assert_allclose(kin.forward_kinematics(q), target, atol=1e-4)
        self.assertGreaterEqual(solved, 38)


if __name__ == "__main__":
    unittest.main()
