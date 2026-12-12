"""軌道生成・拭き取り経路・拭き取り制御器の段階の切り替えの単体テスト。物理シミュレーションも API も使わない。"""
import sys
import unittest
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import kinematics as kin                                                     # noqa: E402
from arm_control import Trapezoid, WipeController, quintic                   # noqa: E402
from dynamics import ArmDynamics                                             # noqa: E402
from skills import REACH, STRENGTHS, path_length, raster_path                # noqa: E402
from wipe_sim import ARM_JOINTS, PAD_HALF                                    # noqa: E402


class QuinticTests(unittest.TestCase):
    def test_boundary_conditions(self):
        np.testing.assert_allclose(quintic(0.0), (0.0, 0.0, 0.0), atol=1e-12)
        np.testing.assert_allclose(quintic(1.0), (1.0, 0.0, 0.0), atol=1e-12)
        np.testing.assert_allclose(quintic(0.5)[0], 0.5)

    def test_clamped_outside_the_interval(self):
        self.assertEqual(quintic(-3.0), quintic(0.0))
        self.assertEqual(quintic(7.0), quintic(1.0))

    def test_derivatives_are_consistent(self):
        s = np.linspace(0.0, 1.0, 2001)
        position, velocity, acceleration = np.array([quintic(value) for value in s]).T
        self.assertTrue(np.all(np.diff(position) >= 0))                     # 後戻りしない
        np.testing.assert_allclose(np.gradient(position, s)[1:-1], velocity[1:-1], atol=1e-5)
        np.testing.assert_allclose(np.gradient(velocity, s)[1:-1], acceleration[1:-1], atol=1e-4)
        self.assertAlmostEqual(velocity.max(), 1.875, places=6)             # 最高速度は平均の 15/8 倍


class TrapezoidTests(unittest.TestCase):
    def check(self, length, v_max, a_max):
        profile = Trapezoid(length, v_max, a_max)
        t = np.linspace(0.0, profile.duration, 4001)
        distance, speed = np.array([profile.at(value) for value in t]).T
        self.assertAlmostEqual(distance[0], 0.0)
        self.assertAlmostEqual(distance[-1], length, places=9)
        self.assertTrue(np.all(np.diff(distance) >= -1e-12))
        self.assertLessEqual(speed.max(), v_max + 1e-9)
        self.assertLessEqual(np.abs(np.diff(speed) / np.diff(t)).max(), a_max * 1.001)   # 加速度の上限を守る
        np.testing.assert_allclose(np.gradient(distance, t)[1:-1], speed[1:-1], atol=a_max * (t[1] - t[0]))
        return profile, speed

    def test_long_segment_reaches_cruise_speed(self):
        profile, speed = self.check(0.6, 0.12, 0.5)
        self.assertAlmostEqual(speed.max(), 0.12, places=6)
        self.assertAlmostEqual(profile.duration, 0.6 / 0.12 + 0.12 / 0.5)

    def test_short_segment_is_triangular(self):
        profile, speed = self.check(0.01, 0.12, 0.5)
        self.assertAlmostEqual(profile.v, np.sqrt(0.01 * 0.5))              # 最高速度に届く前に減速を始める
        self.assertLess(speed.max(), 0.12)

    def test_zero_length_and_after_the_end(self):
        self.assertEqual(Trapezoid(0.0, 0.12, 0.5).at(1.0), (0.0, 0.0))
        self.assertEqual(Trapezoid(0.3, 0.12, 0.5).at(100.0), (0.3, 0.0))
        self.assertEqual(Trapezoid(0.3, 0.12, 0.5).at(-1.0), (0.0, 0.0))


class RasterPathTests(unittest.TestCase):
    def covered(self, path, points):
        """各点が、経路上のどこかでパッドの下に入るか（パッドは向きを変えずに動く）。"""
        path = np.array(path)
        inside = np.zeros(len(points), dtype=bool)
        for a, b in zip(path[:-1], path[1:]):
            for centre in np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 0.002) + 1)):
                inside |= (np.abs(points[:, 0] - centre[0]) <= PAD_HALF[0] + 1e-9) & (np.abs(points[:, 1] - centre[1]) <= PAD_HALF[1] + 1e-9)
        return inside

    def test_pad_passes_over_every_point_of_the_box(self):
        rng = np.random.default_rng(0)
        for _ in range(60):
            x_min, y_min = rng.uniform(-0.30, 0.20), rng.uniform(-0.20, 0.12)
            bbox = (x_min, y_min, x_min + rng.uniform(0.01, 0.30 - x_min), y_min + rng.uniform(0.01, 0.20 - y_min))
            path = raster_path(bbox)
            xs, ys = np.meshgrid(np.linspace(bbox[0], bbox[2], 25), np.linspace(bbox[1], bbox[3], 25))
            points = np.column_stack([xs.ravel(), ys.ravel()])
            self.assertTrue(self.covered(path, points).all(), bbox)

    def test_pad_overshoots_the_ends_so_edge_cells_get_a_full_stroke(self):
        """左右の端の点も、パッドの長さ（14 cm）に近い距離だけこすられる。"""
        bbox = (-0.10, -0.03, 0.12, 0.03)
        (x0, _), (x1, _) = raster_path(bbox)[:2]
        for x in (bbox[0] + 0.005, bbox[2] - 0.005):
            stroke = min(x + PAD_HALF[0], x1) - max(x - PAD_HALF[0], x0)   # その点がパッドの下にある間に進む距離
            self.assertGreaterEqual(stroke, 2 * PAD_HALF[0] - 0.006)

    def test_stays_within_reach(self):
        path = np.array(raster_path((-0.30, -0.20, 0.30, 0.20)))            # 落書きを置ける範囲いっぱい
        self.assertLessEqual(np.abs(path[:, 0]).max(), REACH[0] + 1e-9)
        self.assertLessEqual(np.abs(path[:, 1]).max(), REACH[1] + 1e-9)

    def test_rows_alternate_direction(self):
        path = np.array(raster_path((-0.20, -0.18, 0.20, 0.18)))
        self.assertEqual(len(path) % 2, 0)
        rows = path.reshape(-1, 2, 2)
        self.assertGreaterEqual(len(rows), 3)
        for row in rows:
            self.assertAlmostEqual(row[0, 1], row[1, 1])                    # 1往路の間は高さを変えない
        for previous, following in zip(rows[:-1], rows[1:]):
            self.assertAlmostEqual(previous[1, 0], following[0, 0])         # 折り返しは真下へ（斜めに戻らない）
            self.assertLess(following[0, 1], previous[0, 1])                # 上から下へ進む
            self.assertLessEqual(previous[0, 1] - following[0, 1], 2 * PAD_HALF[1] - 0.02 + 1e-9)   # 行どうしが 2 cm 以上重なる

    def test_low_box_needs_a_single_stroke(self):
        path = raster_path((-0.05, 0.02, 0.05, 0.08))
        self.assertEqual(len(path), 2)
        self.assertAlmostEqual(path[0][1], 0.05)
        self.assertAlmostEqual(path[1][1], 0.05)

    def test_path_length(self):
        self.assertAlmostEqual(path_length([(0, 0), (0.3, 0), (0.3, 0.4)]), 0.7)
        self.assertEqual(path_length([(0.1, 0.1)]), 0.0)

    def test_strengths_are_ordered(self):
        self.assertLess(STRENGTHS["gentle"], STRENGTHS["normal"])
        self.assertLess(STRENGTHS["normal"], STRENGTHS["firm"])


class FakeSim:
    """関節を固定したまま、時刻と力覚センサの値だけを与える（制御器の段階の切り替えを確かめる）。"""
    control_dt = 0.004

    def __init__(self, q, pressing=lambda time: 0.0):
        self.q, self.qd, self.time, self.pressing = np.array(q, dtype=float), np.zeros(6), 0.0, pressing

    def tool_wrench(self):
        return np.array([0.0, 0.0, -self.pressing(self.time)]), np.zeros(3)

    def run(self, controller, seconds):
        for _ in range(round(seconds / self.control_dt)):
            torque = controller(self)
            self.time += self.control_dt
        return torque


class WipeControllerPhaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "wipe_room.xml"))
        cls.dyn = ArmDynamics.from_mujoco(model, ARM_JOINTS, "arm_base")
        # ロボットの正面 0.45 m にある、ロボット向きの鉛直な板（{A} 座標）
        cls.board = kin.make_transform(np.column_stack([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]), [0.45, 0.0, 0.35])
        cls.path = [(-0.1, 0.0), (0.1, 0.0)]

    def controller(self, **options):
        return WipeController(self.dyn, self.board, self.path, **options)

    def start_q(self, controller):
        q, ok = kin.inverse_kinematics(controller.start_pose(), np.array([0.0, 0.3, 1.9, -0.63, 0.0, -np.pi / 2]))
        self.assertTrue(ok)
        return q

    def test_goal_orientation_faces_the_board(self):
        controller = self.controller()
        np.testing.assert_allclose(controller.rot_d.T @ controller.rot_d, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(controller.rot_d), 1.0)
        np.testing.assert_allclose(controller.rot_d[:, 2], -self.board[:3, 2])            # パッドの法線は板に向く
        np.testing.assert_allclose(controller.point(np.array([0.1, 0.05])), [0.45, -0.1, 0.40])
        np.testing.assert_allclose(controller.start_pose(0.04)[:3, 3], [0.41, 0.1, 0.35])  # 最初の点の 4 cm 手前

    def test_guarded_approach_stops_at_first_contact(self):
        controller = self.controller(force=8.0)
        sim = FakeSim(self.start_q(controller), pressing=lambda time: 0.0 if time < 0.8 else 2.0)
        sim.run(controller, 0.7)
        self.assertEqual(controller.phase, "approach")
        self.assertIsNone(controller.contact_offset)
        sim.run(controller, 0.2)
        self.assertEqual(controller.phase, "settle")                       # 力を感じた時点で、近づくのをやめる
        self.assertAlmostEqual(controller.contact_offset, 0.04, places=3)  # 触れた場所（ここでは手先を固定しているので 4 cm 手前）
        sim.run(controller, 1.0)
        self.assertEqual(controller.phase, "stroke")
        self.assertEqual(controller.force_cmd, 8.0)                        # 力の目標は、立ち上げたあと指定値になる

    def test_gives_up_when_nothing_is_touched(self):
        controller = self.controller(max_travel=0.05, approach_speed=0.03)
        sim = FakeSim(self.start_q(controller))
        sim.run(controller, 4.5)
        self.assertEqual(controller.phase, "done")
        self.assertEqual(controller.failed, "板面に触れませんでした")
        self.assertEqual(controller.forces, [])                            # 触れなかったので、なぞっていない

    def test_position_mode_does_not_wait_for_contact(self):
        controller = self.controller(force_control=False, press_depth=0.01)
        sim = FakeSim(self.start_q(controller))
        sim.run(controller, 0.04 / 0.03 + 0.01 / 0.03 + 0.1)               # 4 cm 手前から、板面の 1 cm 奥まで進む時間
        self.assertEqual(controller.phase, "settle")
        self.assertIsNone(controller.contact_offset)
        depth = (controller.x_ref - controller.origin) @ controller.normal
        self.assertAlmostEqual(depth, -0.01, delta=0.0003)

    def test_stroke_follows_the_path_and_finishes(self):
        controller = self.controller(speed=0.12)
        sim = FakeSim(self.start_q(controller), pressing=lambda time: 8.0)
        sim.run(controller, 0.9)
        self.assertEqual(controller.phase, "stroke")
        sim.run(controller, 1.0)
        along = (controller.x_ref - controller.origin) @ controller.x_axis
        self.assertTrue(-0.1 < along < 0.1)                                # 経路の途中にいる
        sim.run(controller, 3.0)
        self.assertTrue(controller.done())
        summary = controller.summary()
        self.assertAlmostEqual(summary["force_mean"], 8.0)
        self.assertIsNone(summary["failed"])

    def test_force_error_pushes_harder(self):
        """力が足りないときは、法線方向の押す力が目標より大きくなる（比例＋積分）。"""
        controller = self.controller(force=8.0)
        sim = FakeSim(self.start_q(controller), pressing=lambda time: 5.0)
        sim.run(controller, 1.5)
        push = -controller.torque_force @ controller.normal
        self.assertGreater(push, 8.0 + 0.3 * 3.0)
        self.assertLessEqual(controller.integral, 8.0)                     # 積分項には上限がある


if __name__ == "__main__":
    unittest.main()
