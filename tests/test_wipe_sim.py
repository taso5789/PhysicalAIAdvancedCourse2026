"""物理シミュレーションを通した結合テスト。API は呼ばない。

前半（関節制御・オドメトリ・拭き取り）はカメラを使わず、ボードの位置と落書きの範囲を真値から与える。
最後の通し試験だけ、頭部カメラの描画（OpenGL）を使う。描画できない環境では飛ばす。
"""
import sys
import unittest
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import board_perception as bp                                                # noqa: E402
from agent import run_mock                                                   # noqa: E402
from arm_control import JointMove, quintic                                   # noqa: E402
from navigation import STANDOFF, Navigator                                   # noqa: E402
from skills import STOW, STRENGTHS, TUCK, Robot                              # noqa: E402
from wipe_sim import CELL, INKS, PAD_AREA, PAD_HALF, BoardInk, WipeSim, make_shape, stroke_cells   # noqa: E402

FRONT_OF_RED = (2.951 - STANDOFF, 0.0, 0.0)                                  # 赤のボードの正面（拭き取り位置）


def give_map(sim, robot, cells, plane_shift=0.0):
    """カメラの代わりに、ボードの位置（法線方向に plane_shift だけずらせる）と落書きの範囲を渡す。

    plane_shift が正なら、ロボットは板面を実際より遠くにあると思っている。
    """
    pose = sim.board_in_robot("red")
    pose[:3, 3] -= plane_shift * pose[:3, 2]
    robot.at_board = "red"
    robot.estimates["red"] = bp.BoardEstimate("red", pose, True, (1.02, 0.72), 0, 0.0)
    robot.inks["red"] = bp.InkMap(np.zeros((90, 60)), np.ones((90, 60), dtype=bool), (cells + 0.5) * CELL)


def robot_at_red(cells, kind="water", plane_shift=0.0):
    sim = WipeSim(layout={"red": BoardInk(kind, cells, "test")}, start=FRONT_OF_RED, seed=0)
    robot = Robot(sim)
    give_map(sim, robot, cells, plane_shift)
    return sim, robot


class TrueForce:
    """なぞっている間の、真値の押し付け力を集める。"""

    def __init__(self, sim):
        self.values = []
        sim.on_step.append(self)

    def __call__(self, sim):
        if getattr(sim.arm_controller, "phase", None) == "stroke":
            self.values.append(sim.contact_now[0])

    @property
    def mean(self):
        return float(np.mean(self.values))

    @property
    def contact_ratio(self):
        return float((np.array(self.values) > 0.5).mean())


class JointControlTests(unittest.TestCase):
    def test_computed_torque_tracks_the_trajectory(self):
        sim = WipeSim(layout={}, start=(0.0, 0.0, 0.0))
        q_start = sim.q.copy()
        controller = JointMove(sim.dyn, q_start, TUCK, 1.5)
        errors = []

        def record(sim):
            if controller.t0 is not None:
                s = quintic((sim.time - controller.t0) / controller.duration)[0]
                errors.append(np.abs(q_start + s * (TUCK - q_start) - sim.q).max())

        sim.on_step.append(record)
        sim.arm_controller = controller
        self.assertTrue(sim.run(until=lambda: controller.done(sim), timeout=4.0))
        self.assertLess(max(errors), 0.01)                                  # 動いている間も、目標軌道から 0.01 rad 以内
        self.assertLess(np.abs(sim.q - TUCK).max(), 0.005)
        self.assertLess(np.abs(sim.tau).max(), sim.torque_limit.max())      # トルクの上限に張り付いていない

    def test_arm_holds_the_stowed_pose(self):
        sim = WipeSim(layout={}, start=(0.0, 0.0, 0.0))
        Robot(sim)
        sim.run(1.0)
        self.assertLess(np.abs(sim.q - STOW).max(), 0.002)
        self.assertLess(np.abs(sim.qd).max(), 0.01)


class BaseTests(unittest.TestCase):
    def test_odometry_matches_true_motion(self):
        sim = WipeSim(layout={}, start=(0.0, 0.0, 0.0))                     # 原点から始めるので、オドメトリ座標＝ワールド座標
        Robot(sim)
        for linear, angular, seconds in [(0.4, 0.0, 2.5), (0.0, 0.0, 1.0), (0.0, 0.8, 2.0), (0.0, 0.0, 1.0),
                                         (0.3, 0.3, 2.0), (0.0, 0.0, 1.0)]:
            sim.drive(linear, angular)
            sim.run(seconds)
        truth = sim.robot_pose()
        self.assertGreater(np.linalg.norm(truth[:2]), 0.8)                  # 実際に動いている
        self.assertLess(np.linalg.norm(truth[:2] - sim.odom[:2]), 0.01)
        self.assertLess(abs(truth[2] - sim.odom[2]), np.radians(0.5))

    def test_base_stays_put_when_stopped(self):
        sim = WipeSim(layout={}, start=(0.5, -0.3, 1.0))
        Robot(sim)
        before = sim.robot_pose()
        sim.run(2.0)
        self.assertLess(np.linalg.norm(sim.robot_pose()[:2] - before[:2]), 0.001)

    def test_go_to_reaches_the_goal(self):
        sim = WipeSim(layout={}, start=(0.0, 0.0, 0.0))
        Robot(sim)
        self.assertTrue(Navigator(sim).go_to(1.0, 0.5, np.pi / 2))
        truth = sim.robot_pose()
        self.assertLess(np.linalg.norm(truth[:2] - [1.0, 0.5]), 0.01)
        self.assertLess(abs(truth[2] - np.pi / 2), np.radians(0.5))


class WipeTests(unittest.TestCase):
    cross = make_shape("cross", size=0.07)

    def wipe(self, plane_shift=0.0, **options):
        sim, robot = robot_at_red(self.cross, plane_shift=plane_shift)
        force = TrueForce(sim)
        result = robot.wipe_board("red", "normal", **options)
        self.assertTrue(result["ok"], result)
        return sim, result, force

    def test_force_control_holds_the_target_and_erases_water_ink(self):
        sim, result, force = self.wipe()
        self.assertAlmostEqual(force.mean, 8.0, delta=0.15)
        self.assertGreater(force.contact_ratio, 0.99)
        self.assertAlmostEqual(result["measured_force_n"], force.mean, delta=0.15)   # 力覚センサの値は真値と合う
        self.assertLess(abs(result["surface_offset_mm"]), 1.5)
        self.assertLess(sim.ink_remaining("red"), 0.01)
        self.assertLess(np.abs(sim.q - STOW).max(), 0.01)                   # 終わったらアームをたたんでいる

    def test_force_control_absorbs_a_wrong_plane_estimate(self):
        for shift in (0.010, -0.010):
            with self.subTest(shift=shift):
                sim, result, force = self.wipe(plane_shift=shift)
                self.assertAlmostEqual(force.mean, 8.0, delta=0.15)
                self.assertAlmostEqual(result["surface_offset_mm"], shift * 1000, delta=1.0)   # 触れて、ずれを測れている
                self.assertLess(sim.ink_remaining("red"), 0.01)

    def test_position_only_control_fails_with_the_same_plane_error(self):
        """比較対象：法線方向も位置の目標だけにすると、板面の推定が 1 cm ずれただけで力が大きく変わる。"""
        options = {"force_control": False, "k_normal": 800.0, "press_depth": STRENGTHS["normal"] / 800.0}
        sim, result, force = self.wipe(plane_shift=-0.010, **options)       # 実際の板面が 1 cm 奥
        self.assertLess(force.mean, 2.0)
        self.assertGreater(sim.ink_remaining("red"), 0.9)
        self.assertNotIn("surface_offset_mm", result)
        sim, result, force = self.wipe(plane_shift=0.010, **options)        # 実際の板面が 1 cm 手前
        self.assertGreater(force.mean, 12.0)

    def test_unknown_strength_and_wrong_board_are_rejected(self):
        sim, robot = robot_at_red(self.cross)
        self.assertFalse(robot.wipe_board("red", "hard")["ok"])
        self.assertFalse(robot.wipe_board("blue", "normal")["ok"])          # 青の正面にはいない
        self.assertEqual(sim.ink_remaining("red"), 1.0)
        self.assertEqual(robot.wipes, [])


class WearModelTests(unittest.TestCase):
    """インクの減り方が、摩耗の式  減る量 = k × max(p − p0, 0) × こすった距離  のとおりになるか。

    縦線の落書きを、パッドで横に1回だけなぞる。線の上の点がパッドの下にある間に進む距離は、
    パッドの長さ（14 cm）から、経路の端の余裕の不足分（0.5 cm）を引いた 13.5 cm。
    """
    line = stroke_cells([[0.0, -0.03], [0.0, 0.03]])
    stroke = 2 * PAD_HALF[0] - 0.005

    def expected(self, kind, force):
        ink = INKS[kind]
        return max(1.0 - ink["k"] * max(force / PAD_AREA - ink["p0"], 0.0) * self.stroke, 0.0)

    def test_water_ink_with_gentle_pressure(self):
        sim, robot = robot_at_red(self.line, "water")
        force = TrueForce(sim)
        result = robot.wipe_board("red", "gentle")
        self.assertEqual(result["path_m"], 0.14)                            # 1回だけなぞる経路になっている
        self.assertAlmostEqual(sim.ink_remaining("red"), self.expected("water", force.mean), delta=0.02)
        self.assertAlmostEqual(sim.ink_remaining("red"), 0.50, delta=0.04)

    def test_oil_ink_needs_more_pressure(self):
        sim, robot = robot_at_red(self.line, "oil")
        force = TrueForce(sim)
        remaining = {}
        for strength in ("gentle", "normal", "firm"):
            give_map(sim, robot, self.line)
            force.values.clear()
            before = sim.ink_remaining("red")
            self.assertTrue(robot.wipe_board("red", strength)["ok"])
            remaining[strength] = sim.ink_remaining("red")
            removed = 1.0 - self.expected("oil", force.mean)
            self.assertAlmostEqual(before - remaining[strength], min(removed, before), delta=0.02, msg=strength)
        self.assertGreater(remaining["gentle"], 0.999)                      # 落ち始める圧力に届かない
        self.assertAlmostEqual(remaining["normal"], 0.80, delta=0.04)       # 少しずつしか落ちない
        self.assertEqual(remaining["firm"], 0.0)


class EndToEndTests(unittest.TestCase):
    """カメラで探す → 近づく → 見る → 拭く → 確かめる、を通しで行う（判断は決まった手順の代役）。"""

    @classmethod
    def setUpClass(cls):
        try:
            model = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='0.1'/></worldbody></mujoco>")
            mujoco.Renderer(model, height=8, width=8).close()
        except Exception as error:                                          # noqa: BLE001  描画できない環境
            raise unittest.SkipTest(f"カメラ画像を描画できません: {type(error).__name__}")

    def test_mock_agent_cleans_the_named_boards(self):
        rng = np.random.default_rng(3)
        layout = {"red": BoardInk("oil", make_shape("circle", rng, (0.05, 0.0), 0.08), "circle"),
                  "blue": BoardInk("water", make_shape("cross", rng, (-0.08, 0.02), 0.08), "cross"),
                  "green": BoardInk("water", make_shape("zigzag", rng, size=0.08), "zigzag")}
        sim = WipeSim(layout=layout, start=(0.3, -0.4, 2.0), seed=3, depth_scale=1.012)
        events = []
        robot = Robot(sim, lambda event, **info: events.append(event))
        try:
            report = run_mock("赤と青のボードを消して", robot)
        finally:
            sim.close()
        self.assertEqual([step["result"].get("error") for step in report["steps"] if not step["result"]["ok"]], [])
        self.assertEqual(list(report["boards"]), ["red", "blue"])
        self.assertEqual(report["boards"]["red"]["wipes"], ["normal", "firm"])   # 油性：普通では落ちきらず、強めで落ちる
        self.assertEqual(report["boards"]["blue"]["wipes"], ["normal"])
        self.assertTrue(report["boards"]["red"]["clean"] and report["boards"]["blue"]["clean"])
        self.assertLess(sim.ink_remaining("red"), 0.02)
        self.assertLess(sim.ink_remaining("blue"), 0.02)
        self.assertEqual(sim.ink_remaining("green"), 1.0)                   # 指示されていないボードには触れない
        self.assertEqual(events.count("wipe_start"), 3)
        self.assertEqual(events[-1], "agent_final")
        # 面積は、格子が実際のセルとずれるぶん大きめに出る（境目のセルも数える）。小さく見積もることはない
        first = next(step for step in report["steps"] if step["tool"] == "inspect_board")
        truth = len(layout["red"].cells)                                    # セルは 1 cm 角なので、個数＝面積 [cm²]
        self.assertGreaterEqual(first["result"]["ink_area_cm2"], 0.95 * truth)
        self.assertLessEqual(first["result"]["ink_area_cm2"], 1.35 * truth)


if __name__ == "__main__":
    unittest.main()
