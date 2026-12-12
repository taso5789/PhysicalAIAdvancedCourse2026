"""ロボットの動作をまとめたスキル（AI が呼び出す単位）。

  approach_board(color)        … ボードを探して正面まで移動する
  inspect_board(color)         … カメラで板面を見て、落書きの量と場所を測る
  wipe_board(color, strength)  … 落書きの範囲を、指定した強さで押しながら拭く

AI（LLM）は「どのボードを・どの順に・どの強さで」を決め、関節やモータの指令はここから下の層が受け持つ。
"""
import numpy as np

import board_perception as bp
import kinematics as kin
from arm_control import JointMove, WipeController
from navigation import Navigator, STANDOFF
from wipe_sim import ARM_STOWED, COLORS, PAD_HALF

STOW = ARM_STOWED.copy()                               # たたんだ姿勢（カメラの視野に入らず、車体の幅に収まる）
TUCK = np.array([0.0, -0.6, 2.6, -0.43, 0.0, 0.0])     # 正面で小さく構えた姿勢（たたみ⇔拭き取りの経由点）
STRENGTHS = {"gentle": 4.0, "normal": 8.0, "firm": 14.0}   # 押し付け力 [N]
REACH = (0.37, 0.20)             # パッド中心を動かしてよい範囲（ボード中心から ±x, ±y）[m]
CLEAN_AREA = 6.0                 # 落書きの面積がこれ未満なら「きれい」とみなす [cm²]


def raster_path(bbox, overlap=0.02):
    """落書きを囲む長方形を、パッドで端から端まで往復してなぞる経路（ボード座標）。

    横方向は、端のセルの上もパッドの幅ぶん通り過ぎるように、長方形の外まで動かす。
    """
    x_min, y_min, x_max, y_max = bbox
    x0 = float(np.clip(x_min - PAD_HALF[0] + 0.01, -REACH[0], REACH[0]))
    x1 = float(np.clip(x_max + PAD_HALF[0] - 0.01, -REACH[0], REACH[0]))
    y_top = y_max - PAD_HALF[1] + 0.01
    y_bottom = y_min + PAD_HALF[1] - 0.01
    if y_bottom > y_top:                                   # 落書きがパッドの高さより低い：1往復で足りる
        y_top = y_bottom = (y_min + y_max) / 2
    y_top, y_bottom = float(np.clip(y_top, -REACH[1], REACH[1])), float(np.clip(y_bottom, -REACH[1], REACH[1]))
    rows = max(1, int(np.ceil((y_top - y_bottom) / (2 * PAD_HALF[1] - overlap) - 1e-9)) + 1)
    path = []
    for index, y in enumerate(np.linspace(y_top, y_bottom, rows)):
        path.extend([(x0, y), (x1, y)] if index % 2 == 0 else [(x1, y), (x0, y)])
    return path


def path_length(path):
    return float(sum(np.linalg.norm(np.subtract(b, a)) for a, b in zip(path[:-1], path[1:])))


class Robot:
    """シミュレータ上のロボットに、スキル単位の命令を出す窓口。"""

    def __init__(self, sim, observer=None):
        self.sim = sim
        self.nav = Navigator(sim)
        self.observer = observer or (lambda event, **info: None)    # 進行状況の通知先（録画・表示用）
        self.at_board = None             # いま正面にいるボードの色
        self.estimates = {}              # 色 -> 拭き取り位置から見たボードの推定
        self.inks = {}                   # 色 -> 最新の落書きの地図
        self.baseline = {}               # 色 -> 最初に測った落書きの量
        self.wipes = []                  # 実行した拭き取りの記録
        self.hold(STOW)
        sim.run(0.3)

    # ------------------------------------------------------------ アームの基本動作
    def hold(self, q):
        self.sim.arm_controller = JointMove(self.sim.dyn, q, q, 0.1)

    def move_arm(self, q_goal, duration):
        controller = JointMove(self.sim.dyn, self.sim.q, q_goal, duration)
        self.sim.arm_controller = controller
        return self.sim.run(until=lambda: controller.done(self.sim), timeout=duration + 3.0)

    def stow(self):
        if np.abs(self.sim.q - STOW).max() > 0.05:
            self.move_arm(TUCK, 1.5)
            self.move_arm(STOW, 2.5)

    # ------------------------------------------------------------ スキル
    def approach_board(self, color):
        self._check_color(color)
        self.observer("skill", name="approach_board", color=color)
        self.stow()
        self.at_board = None
        result = self.nav.approach(color)
        if not result["ok"]:
            return result
        self.at_board = color
        self.estimates[color] = result.pop("estimate")
        return result

    def inspect_board(self, color):
        self._check_color(color)
        if self.at_board != color:
            return {"ok": False, "error": f"{color} のボードの正面にいません。先に approach_board を実行してください"}
        self.observer("skill", name="inspect_board", color=color)
        self.stow()
        rgb, depth = self.sim.camera()
        estimate = bp.estimate_board(rgb, depth, color, self.sim.camera_model)
        if estimate is None or not estimate.complete:
            return {"ok": False, "error": "ボード全体が見えません"}
        ink = bp.ink_map(rgb, depth, estimate, self.sim.camera_model)
        self.estimates[color], self.inks[color] = estimate, ink
        self.baseline.setdefault(color, ink.amount)
        base = self.baseline[color]
        result = {"ok": True, "ink_area_cm2": round(ink.area, 1),
                  "remaining_ratio": round(ink.amount / base, 3) if base > 0 else 0.0,
                  "clean": bool(ink.area < CLEAN_AREA), "image": rgb}
        if ink.bbox is not None:
            result["ink_bbox_m"] = [round(value, 2) for value in ink.bbox]
        self.observer("inspect", color=color, result=result, ink=ink, estimate=estimate)
        return result

    def wipe_board(self, color, strength="normal", **controller_options):
        """controller_options は WipeController にそのまま渡す（比較実験で、力制御を切る・力を変えるときに使う）。"""
        self._check_color(color)
        if strength not in STRENGTHS:
            return {"ok": False, "error": "strength は gentle / normal / firm のいずれかです"}
        if self.at_board != color:
            return {"ok": False, "error": f"{color} のボードの正面にいません。先に approach_board を実行してください"}
        if color not in self.inks:
            checked = self.inspect_board(color)
            if not checked["ok"]:
                return checked
        ink, estimate = self.inks[color], self.estimates[color]
        if ink.bbox is None or ink.area < CLEAN_AREA:
            return {"ok": True, "wiped": False, "note": "落書きが見当たらないので、拭いていません"}
        self.observer("skill", name="wipe_board", color=color, strength=strength)
        board = estimate.pose.copy()                       # {R} → アーム基部 {A}
        board[:3, 3] -= self.sim.arm_offset
        path = raster_path(ink.bbox)
        controller = WipeController(self.sim.dyn, board, path, **{"force": STRENGTHS[strength], **controller_options})
        seed = np.array([0.0, 0.3, 1.9, -0.63, 0.0, -np.pi / 2])
        q_start, reachable = kin.inverse_kinematics(controller.start_pose(), seed)
        q = q_start
        for xy in path:                                    # 経路の全経由点に届くか、前もって逆運動学で確かめる
            if not reachable:
                break
            q, reachable = kin.inverse_kinematics(kin.make_transform(controller.rot_d, controller.point(np.array(xy))), q)
        if not reachable:
            return {"ok": False, "error": "アームが届かない範囲があります"}
        start = self.sim.time
        self.move_arm(TUCK, 2.5)
        self.move_arm(q_start, 1.5)
        self.sim.arm_controller = controller
        self.observer("wipe_start", controller=controller, color=color, strength=strength)
        finished = self.sim.run(until=controller.done, timeout=30.0 + path_length(path) / controller.speed * 1.5)
        summary = controller.summary()
        self.observer("wipe_end", controller=controller, color=color)
        self.hold(self.sim.q)
        self.stow()
        self.inks.pop(color, None)                         # 拭いた後は、もう一度見るまで地図を持たない
        record = {"color": color, "strength": strength, "target_force": controller.force_d, **summary,
                  "path_m": round(path_length(path), 2), "seconds": round(self.sim.time - start, 1)}
        self.wipes.append(record)
        if summary["failed"] or not finished:
            return {"ok": False, "error": summary["failed"] or "拭き取りが時間内に終わりませんでした"}
        result = {"ok": True, "wiped": True, "strength": strength, "target_force_n": controller.force_d,
                  "measured_force_n": round(summary["force_mean"], 1), "path_m": record["path_m"],
                  "seconds": record["seconds"]}
        if summary["contact_offset"] is not None:          # 触れて分かった板面の位置と、カメラの推定との差
            result["surface_offset_mm"] = round(summary["contact_offset"] * 1000, 1)
        return result

    @staticmethod
    def _check_color(color):
        if color not in COLORS:
            raise ValueError(f"色は {COLORS} のいずれかです")
