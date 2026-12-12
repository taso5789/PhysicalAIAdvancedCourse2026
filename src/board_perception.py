"""頭部カメラ（色画像＋距離画像）から、ボードの位置・向きと、落書きの分布を推定する。

  1. 距離画像の各画素を、カメラの内部・外部パラメータで3次元点（ロボット座標系 {R}）に直す
  2. 枠の色（赤・緑・青）の画素を集め、その3次元点に平面を当てはめる（特異値分解）
  3. 平面の法線と鉛直方向からボード座標系（x＝右、y＝上、z＝法線）を作り、枠の外形から中心を決める
  4. 板面上の画素をボード座標の 1 cm 格子に集計し、白からどれだけ暗いかで落書きを見つける
シミュレータの真値は使わない。使うのは画像と、カメラの取り付け位置（較正値）だけ。
"""
from dataclasses import dataclass, field

import numpy as np

PANEL_HALF = (0.45, 0.30)        # 板面の半分の寸法 [m]（既知の規格）
FRAME_HALF = (0.51, 0.36)        # 枠の外形の半分の寸法 [m]
CELL = 0.01                      # 落書きの地図の格子 [m]
INK_THRESHOLD = 0.15             # これより暗いセルを「落書きあり」とみなす（0＝白、1＝真っ黒）


@dataclass
class Camera:
    """カメラの較正値。pos・rot は {R} から見たカメラの位置と向き（列＝カメラの右・上・後ろ）。"""
    pos: np.ndarray
    rot: np.ndarray
    fovy: float                   # 垂直画角 [deg]

    def points(self, depth):
        """距離画像（光軸方向の距離 [m]）を、{R} で表した3次元点 (H, W, 3) に直す。"""
        height, width = depth.shape
        focal = (height / 2) / np.tan(np.radians(self.fovy) / 2)
        cols = (np.arange(width) + 0.5 - width / 2) / focal
        rows = (np.arange(height) + 0.5 - height / 2) / focal
        in_camera = np.stack([cols[None, :] * depth, -rows[:, None] * depth, -depth], axis=-1)   # カメラは -z を向く
        return in_camera @ self.rot.T + self.pos


@dataclass
class BoardEstimate:
    color: str
    pose: np.ndarray              # {R} から見たボード座標系（4x4）
    complete: bool                # 枠の全体が画像に収まり、寸法も規格と合っているか
    size: tuple                   # 測った枠の外形（幅, 高さ）[m]
    pixels: int                   # 枠の色の画素数
    rms: float                    # 平面当てはめの残差 [m]

    @property
    def distance(self):
        """ロボットの原点から板面までの距離（法線方向）[m]。"""
        return float(-self.pose[:3, 3] @ self.pose[:3, 2])

    @property
    def lateral(self):
        """ボード中心から見たロボット原点の横ずれ [m]。正なら、ボードに向かって右にずれている。"""
        return float(-self.pose[:3, 3] @ self.pose[:3, 0])

    @property
    def yaw_error(self):
        """ロボットの正面と、ボードの正面（法線の逆向き）のずれ [rad]。正なら左に回ると正対する。"""
        normal = self.pose[:3, 2]
        return float(np.arctan2(-normal[1], -normal[0]))


@dataclass
class InkMap:
    darkness: np.ndarray          # (nx, ny) 各セルの暗さ（0〜1）。見えなかったセルは 0
    seen: np.ndarray              # (nx, ny) そのセルが画像に写っていたか
    cells: np.ndarray = field(default=None)   # 落書きありのセルの中心（ボード座標 [m]）(N, 2)

    @property
    def area(self):
        """落書きの面積 [cm²]。"""
        return float(len(self.cells) * (CELL * 100) ** 2)

    @property
    def amount(self):
        """落書きの量（暗さの合計。1.0 が真っ黒な 1 cm²）。"""
        return float(self.darkness[self.darkness > INK_THRESHOLD].sum())

    @property
    def bbox(self):
        """落書きを囲む長方形 (x_min, y_min, x_max, y_max) [m]。落書きが無ければ None。"""
        if len(self.cells) == 0:
            return None
        low, high = self.cells.min(axis=0) - CELL / 2, self.cells.max(axis=0) + CELL / 2
        return (float(low[0]), float(low[1]), float(high[0]), float(high[1]))


def color_mask(rgb, color):
    """枠の色の画素を選ぶ（応用1の色認識と同じ考え方：その色の成分が強く、他の2成分より十分大きい）。"""
    channel = {"red": 0, "green": 1, "blue": 2}[color]
    pixels = rgb.astype(np.int32)
    selected = pixels[:, :, channel]
    other = np.maximum(pixels[:, :, (channel + 1) % 3], pixels[:, :, (channel + 2) % 3])
    return (selected > 65) & (selected > other * 1.6)


def fit_plane(points):
    """3次元点群に平面を当てはめる。(重心, 単位法線, 残差の RMS) を返す。外れ値を1回取り除く。"""
    for _ in range(2):
        centre = points.mean(axis=0)
        _, _, vt = np.linalg.svd(points - centre, full_matrices=False)
        normal = vt[2]
        residual = (points - centre) @ normal
        rms = float(np.sqrt(np.mean(residual ** 2)))
        keep = np.abs(residual) < max(3 * rms, 0.004)
        if keep.all():
            break
        points = points[keep]
    return centre, normal, rms


def estimate_board(rgb, depth, color, camera, min_pixels=150):
    """枠の色からボードの位置・向きを推定する。見えていなければ None。"""
    mask = color_mask(rgb, color)
    if mask.sum() < min_pixels:
        return None
    points = camera.points(depth)[mask]
    if len(points) > 6000:                                   # 計算を軽くするために間引く
        points = points[:: len(points) // 6000 + 1]
    centre, normal, rms = fit_plane(points)
    if normal @ (camera.pos - centre) < 0:                   # 法線はカメラ側（部屋側）に向ける
        normal = -normal
    up = np.array([0.0, 0.0, 1.0])
    y_axis = up - (up @ normal) * normal                     # 鉛直方向を板面に射影したものがボードの「上」
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, normal)
    # 枠の外形の中央をボードの中心とする。枠の縁の画素は、色は枠でも距離が奥の壁になっていることがあるので、
    # 当てはめた平面の近くにある点だけで外形を測る
    points = points[np.abs((points - centre) @ normal) < 0.008]
    u, v = (points - centre) @ x_axis, (points - centre) @ y_axis
    u_low, u_high = np.percentile(u, [0.5, 99.5])
    v_low, v_high = np.percentile(v, [0.5, 99.5])
    origin = centre + (u_low + u_high) / 2 * x_axis + (v_low + v_high) / 2 * y_axis
    size = (float(u_high - u_low), float(v_high - v_low))
    border = mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
    complete = (not border and abs(size[0] - 2 * FRAME_HALF[0]) < 0.08 and abs(size[1] - 2 * FRAME_HALF[1]) < 0.08)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = x_axis, y_axis, normal, origin
    return BoardEstimate(color, pose, bool(complete), size, int(mask.sum()), rms)


def ink_map(rgb, depth, estimate, camera, margin=0.015):
    """板面に写っている落書きを、ボード座標の格子に集計する。"""
    pose = estimate.pose
    relative = camera.points(depth) - pose[:3, 3]
    u, v, w = relative @ pose[:3, 0], relative @ pose[:3, 1], relative @ pose[:3, 2]
    on_panel = (np.abs(w) < 0.02) & (np.abs(u) < PANEL_HALF[0] - margin) & (np.abs(v) < PANEL_HALF[1] - margin)
    nx, ny = round(2 * PANEL_HALF[0] / CELL), round(2 * PANEL_HALF[1] / CELL)
    darkness, seen = np.zeros((nx, ny)), np.zeros((nx, ny), dtype=bool)
    if on_panel.sum() < 50:
        return InkMap(darkness, seen, np.zeros((0, 2)))
    # インクは少なくとも1つの色成分を吸収するので、3成分の最小値を白と比べる
    value = rgb[on_panel].min(axis=1).astype(float)
    white = np.percentile(value, 90)
    dark = np.clip(1.0 - value / max(white, 1.0), 0.0, 1.0)
    ix = np.clip(((u[on_panel] + PANEL_HALF[0]) / CELL).astype(int), 0, nx - 1)
    iy = np.clip(((v[on_panel] + PANEL_HALF[1]) / CELL).astype(int), 0, ny - 1)
    flat = ix * ny + iy
    count = np.bincount(flat, minlength=nx * ny)
    total = np.bincount(flat, weights=dark, minlength=nx * ny)
    seen = (count > 0).reshape(nx, ny)
    darkness = np.where(count > 0, total / np.maximum(count, 1), 0.0).reshape(nx, ny)
    # 孤立した1セルだけの反応（雑音）は捨てる：周囲 3x3 に落書きセルが2つ以上あるものを残す
    inked = darkness > INK_THRESHOLD
    padded = np.pad(inked, 1).astype(int)
    neighbours = sum(padded[1 + dx:1 + dx + nx, 1 + dy:1 + dy + ny] for dx in (-1, 0, 1) for dy in (-1, 0, 1))
    inked &= neighbours >= 2
    darkness = np.where(inked, darkness, np.minimum(darkness, INK_THRESHOLD * 0.99))
    index = np.argwhere(inked)
    cells = np.stack([(index[:, 0] + 0.5) * CELL - PANEL_HALF[0], (index[:, 1] + 0.5) * CELL - PANEL_HALF[1]], axis=1)
    return InkMap(darkness, seen, cells)
