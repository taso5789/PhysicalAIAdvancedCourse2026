"""認識（src/board_perception.py）を、計算で作った画像で確かめる。描画エンジンも API も使わない。"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import board_perception as bp  # noqa: E402
from wipe_sim import make_shape  # noqa: E402

FRAME_RGB = {"red": (255, 13, 13), "green": (13, 217, 13), "blue": (13, 26, 255)}
WALL_RGB, PANEL_RGB, BLACK_INK, PURPLE_INK = (229, 227, 219), (247, 247, 242), (18, 18, 23), (92, 31, 107)
# ロボットの頭部カメラと同じ取り付け（前向き、18度下向き）
CAMERA = bp.Camera(pos=np.array([-0.12, 0.0, 0.95]),
                   rot=np.column_stack([[0.0, -1.0, 0.0], [0.3090, 0.0, 0.9511], [-0.9511, 0.0, 0.3090]]), fovy=70.0)


def board_pose(distance=0.58, lateral=0.0, yaw=0.0, height=0.60):
    """ロボット座標系から見たボード座標系。yaw はボードの向きのずれ [rad]。"""
    normal = np.array([-np.cos(yaw), -np.sin(yaw), 0.0])
    y_axis = np.array([0.0, 0.0, 1.0])
    x_axis = np.cross(y_axis, normal)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2] = x_axis, y_axis, normal
    pose[:3, 3] = -distance * normal + lateral * x_axis + np.array([0.0, 0.0, height])
    return pose


def synthetic_view(pose, color, cells=(), ink_rgb=BLACK_INK, width=640, height=360):
    """ボード1枚と奥の壁だけの場面を、光線と平面の交点から作る。(色画像, 距離画像) を返す。"""
    focal = (height / 2) / np.tan(np.radians(CAMERA.fovy) / 2)
    cols = np.broadcast_to((np.arange(width) + 0.5 - width / 2) / focal, (height, width))
    rows = np.broadcast_to(((np.arange(height) + 0.5 - height / 2) / focal)[:, None], (height, width))
    rays = np.stack([cols, -rows, -np.ones((height, width))], axis=-1) @ CAMERA.rot.T      # 距離 1 あたりの進み
    origin, normal = pose[:3, 3], pose[:3, 2]
    toward = rays @ normal
    t_board = ((origin - CAMERA.pos) @ normal) / toward
    t_wall = ((origin - 0.024 * normal - CAMERA.pos) @ normal) / toward
    hit = CAMERA.pos + t_board[..., None] * rays - origin
    u, v = hit @ pose[:3, 0], hit @ pose[:3, 1]
    frame = (np.abs(u) < bp.FRAME_HALF[0]) & (np.abs(v) < bp.FRAME_HALF[1]) & (t_board > 0)
    panel = frame & (np.abs(u) < bp.PANEL_HALF[0]) & (np.abs(v) < bp.PANEL_HALF[1])
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[:] = WALL_RGB
    rgb[frame] = FRAME_RGB[color]
    rgb[panel] = PANEL_RGB
    if len(cells):
        nx, ny = round(2 * bp.PANEL_HALF[0] / bp.CELL), round(2 * bp.PANEL_HALF[1] / bp.CELL)
        inked = np.zeros((nx, ny), dtype=bool)
        index = np.floor((np.asarray(cells) + bp.PANEL_HALF) / bp.CELL).astype(int)
        inked[index[:, 0], index[:, 1]] = True
        ix = np.clip(np.floor((u + bp.PANEL_HALF[0]) / bp.CELL).astype(int), 0, nx - 1)
        iy = np.clip(np.floor((v + bp.PANEL_HALF[1]) / bp.CELL).astype(int), 0, ny - 1)
        rgb[panel & inked[ix, iy]] = ink_rgb
    depth = np.where(frame, t_board, np.where(t_wall > 0, t_wall, 10.0))
    return rgb, depth


class BoardPoseTests(unittest.TestCase):
    def test_pose_is_recovered(self):
        for color, lateral, yaw in [("red", 0.0, 0.0), ("green", 0.03, np.radians(4.0)), ("blue", -0.05, np.radians(-6.0))]:
            with self.subTest(color=color):
                pose = board_pose(lateral=lateral, yaw=yaw)
                estimate = bp.estimate_board(*synthetic_view(pose, color), color, CAMERA)
                self.assertTrue(estimate.complete)
                self.assertLess(np.linalg.norm(estimate.pose[:3, 3] - pose[:3, 3]), 0.004)
                self.assertLess(np.degrees(np.arccos(np.clip(estimate.pose[:3, 2] @ pose[:3, 2], -1, 1))), 0.3)
                truth = bp.BoardEstimate(color, pose, True, (0, 0), 0, 0.0)
                self.assertAlmostEqual(estimate.distance, truth.distance, delta=0.003)
                self.assertAlmostEqual(estimate.lateral, truth.lateral, delta=0.004)
                self.assertAlmostEqual(estimate.yaw_error, truth.yaw_error, delta=np.radians(0.3))

    def test_other_colours_are_not_detected(self):
        rgb, depth = synthetic_view(board_pose(), "red", make_cells("cross"), PURPLE_INK)
        self.assertIsNone(bp.estimate_board(rgb, depth, "green", CAMERA))
        self.assertIsNone(bp.estimate_board(rgb, depth, "blue", CAMERA))     # 紫のインクを青の枠と間違えない

    def test_cut_off_board_is_marked_incomplete(self):
        estimate = bp.estimate_board(*synthetic_view(board_pose(lateral=0.45), "red"), "red", CAMERA)
        self.assertIsNotNone(estimate)
        self.assertFalse(estimate.complete)

    def test_depth_scale_error_shifts_the_plane(self):
        """距離画像が 1% 遠く写ると、板面は「カメラから板面までの距離 × 1%」だけ奥に推定される。"""
        pose = board_pose()
        rgb, depth = synthetic_view(pose, "red")
        exact = bp.estimate_board(rgb, depth, "red", CAMERA)
        scaled = bp.estimate_board(rgb, depth * 1.01, "red", CAMERA)
        camera_to_plane = (CAMERA.pos - pose[:3, 3]) @ pose[:3, 2]
        self.assertAlmostEqual(scaled.distance - exact.distance, 0.01 * camera_to_plane, delta=0.001)

    def test_plane_fit_ignores_outliers(self):
        rng = np.random.default_rng(0)
        points = np.column_stack([rng.uniform(-0.5, 0.5, 400), rng.uniform(-0.3, 0.3, 400), rng.normal(scale=0.001, size=400)])
        points[:20, 2] += 0.03                                             # 枠の縁で奥の壁の距離を拾った画素
        centre, normal, rms = bp.fit_plane(points)
        self.assertLess(abs(centre[2]), 0.0005)
        self.assertGreater(abs(normal[2]), 0.9999)
        self.assertLess(rms, 0.002)


def make_cells(shape, centre=(0.0, 0.0)):
    return (make_shape(shape, np.random.default_rng(3), centre) + 0.5) * 0.01


class InkMapTests(unittest.TestCase):
    def inspect(self, cells, ink_rgb=BLACK_INK, yaw=0.0, true_pose=False):
        pose = board_pose(yaw=yaw)
        rgb, depth = synthetic_view(pose, "red", cells, ink_rgb)
        estimate = bp.estimate_board(rgb, depth, "red", CAMERA)
        if true_pose:
            estimate = bp.BoardEstimate("red", pose, True, (0, 0), 0, 0.0)
        return bp.ink_map(rgb, depth, estimate, CAMERA)

    def test_cells_are_exact_when_the_pose_is_known(self):
        for shape, centre, ink_rgb in [("cross", (0.05, -0.02), BLACK_INK), ("circle", (-0.08, 0.03), PURPLE_INK)]:
            with self.subTest(shape=shape):
                cells = make_cells(shape, centre)
                ink = self.inspect(cells, ink_rgb, yaw=np.radians(3.0), true_pose=True)
                self.assertEqual(sorted(map(tuple, np.round(ink.cells, 3))), sorted(map(tuple, np.round(cells, 3))))
                self.assertEqual(ink.area, float(len(cells)))

    def test_amount_and_extent_with_the_estimated_pose(self):
        """推定した姿勢が 1〜2 mm ずれても、量（濃さの合計）と範囲はほぼ変わらない。"""
        for shape, centre, ink_rgb in [("cross", (0.05, -0.02), BLACK_INK), ("circle", (-0.08, 0.03), PURPLE_INK),
                                       ("scribble", (0.0, 0.0), BLACK_INK)]:
            with self.subTest(shape=shape):
                cells = make_cells(shape, centre)
                exact = self.inspect(cells, ink_rgb, yaw=np.radians(3.0), true_pose=True)
                ink = self.inspect(cells, ink_rgb, yaw=np.radians(3.0))
                self.assertAlmostEqual(ink.amount, exact.amount, delta=0.10 * exact.amount)
                np.testing.assert_allclose(ink.bbox, exact.bbox, atol=0.011)

    def test_clean_board(self):
        ink = self.inspect(())
        self.assertEqual(ink.area, 0.0)
        self.assertIsNone(ink.bbox)
        self.assertEqual(ink.amount, 0.0)

    def test_faded_ink_counts_less(self):
        cells = make_cells("cross")
        full = self.inspect(cells, BLACK_INK, true_pose=True)
        half_faded = tuple(round(0.5 * ink + 0.5 * white) for ink, white in zip(BLACK_INK, PANEL_RGB))
        faded = self.inspect(cells, half_faded, true_pose=True)
        self.assertAlmostEqual(faded.amount / full.amount, 0.5, delta=0.03)   # 量は濃さに比例する
        self.assertEqual(faded.area, full.area)                               # 面積は変わらない

    def test_single_dark_pixel_is_not_ink(self):
        pose = board_pose()
        rgb, depth = synthetic_view(pose, "red")
        rgb[150, 320] = BLACK_INK                                             # 板面の中の1画素だけが暗い（雑音）
        ink = bp.ink_map(rgb, depth, bp.BoardEstimate("red", pose, True, (0, 0), 0, 0.0), CAMERA)
        self.assertEqual(ink.area, 0.0)


if __name__ == "__main__":
    unittest.main()
