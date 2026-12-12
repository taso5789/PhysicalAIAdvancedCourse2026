"""台車の移動：車輪オドメトリで自己位置を追い、カメラで見つけたボードの正面まで移動する。

ロボットが使うのは、車輪の回転角（オドメトリ）と頭部カメラだけ。
ボードの位置は、見るたびに推定し直す（遠くからの推定は粗いので、近づいてからもう一度見る）。
"""
import numpy as np

import board_perception as bp

STANDOFF = 0.58          # 拭き取るときの、ロボット原点から板面までの距離 [m]
MID_DISTANCE = 1.35      # いったん立ち寄る中間点の、板面からの距離 [m]


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class Navigator:
    v_max, w_max = 0.5, 1.2

    def __init__(self, sim):
        self.sim = sim
        self.last_image = None            # 最後に撮った色画像（表示・記録用）

    # ------------------------------------------------------------ 基本動作（オドメトリ座標）
    def turn_to(self, heading, tolerance=0.004, timeout=15.0):
        """その場で旋回して、向きを heading [rad] に合わせる。"""
        sim = self.sim

        def settled():
            error = wrap(heading - sim.odom[2])
            sim.drive(0.0, float(np.clip(3.0 * error, -self.w_max, self.w_max)))
            return abs(error) < tolerance
        ok = sim.run(until=settled, timeout=timeout)
        sim.drive(0.0, 0.0)
        sim.run(0.3)
        return ok

    def drive_to(self, x, y, timeout=30.0):
        """(x, y) まで直進する。目標が後ろにあるときは、後退で行く。"""
        sim = self.sim
        goal = np.array([x, y])
        offset = goal - sim.odom[:2]
        if np.linalg.norm(offset) < 0.004:
            return True
        bearing = np.arctan2(offset[1], offset[0])
        reverse = abs(wrap(bearing - sim.odom[2])) > np.radians(100)
        line = wrap(bearing + np.pi) if reverse else bearing        # 走行中に保つ車体の向き
        self.turn_to(line)
        direction = np.array([np.cos(bearing), np.sin(bearing)])

        def arrived():
            remaining = (goal - sim.odom[:2]) @ direction
            offset_now = goal - sim.odom[:2]
            # 遠いうちは目標の方位を、近づいたら直線の向きを保つ（目標の真上で方位が暴れないように）
            target = np.arctan2(offset_now[1], offset_now[0]) + (np.pi if reverse else 0.0) if remaining > 0.2 else line
            speed = float(np.clip(2.0 * remaining, -self.v_max, self.v_max))
            sim.drive(-speed if reverse else speed, float(np.clip(2.5 * wrap(target - sim.odom[2]), -0.8, 0.8)))
            return abs(remaining) < 0.004
        ok = sim.run(until=arrived, timeout=timeout)
        sim.drive(0.0, 0.0)
        sim.run(0.3)
        return ok

    def go_to(self, x, y, heading):
        return self.drive_to(x, y) and self.turn_to(heading)

    def to_odom(self, point):
        """{R} で表した点を、オドメトリ座標の (x, y) に直す。"""
        x, y, yaw = self.sim.odom
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([x + c * point[0] - s * point[1], y + s * point[0] + c * point[1]])

    # ------------------------------------------------------------ 見る・探す
    def look(self, color):
        """カメラで撮り、指定した色のボードの位置・向きを推定する。見えなければ None。"""
        rgb, depth = self.sim.camera()
        self.last_image = rgb
        return bp.estimate_board(rgb, depth, color, self.sim.camera_model)

    def search(self, color, step=np.radians(35)):
        """その場で少しずつ回って、ボードの枠全体が見える向きを探す。"""
        best = None
        for _ in range(12):
            estimate = self.look(color)
            if estimate is not None:
                if estimate.complete:
                    return estimate
                # 一部だけ見えている：枠の中心の方角へ向き直して、もう一度見る
                centre = estimate.pose[:3, 3]
                self.turn_to(self.sim.odom[2] + np.arctan2(centre[1], centre[0]))
                estimate = self.look(color)
                if estimate is not None and estimate.complete:
                    return estimate
                best = estimate or best
            self.turn_to(self.sim.odom[2] + step)
        return best

    # ------------------------------------------------------------ ボードの正面へ
    def approach(self, color, standoff=STANDOFF):
        """ボードを探し、正面の拭き取り位置（板面から standoff）まで移動する。結果を辞書で返す。"""
        estimate = self.look(color)
        if estimate is None or not estimate.complete:
            estimate = self.search(color)
        if estimate is None:
            return {"ok": False, "error": f"{color} のボードが見つかりません"}
        for _ in range(5):
            centre = self.to_odom(estimate.pose[:3, 3])
            normal_r = estimate.pose[:3, 2]
            yaw = self.sim.odom[2]
            normal = np.array([np.cos(yaw) * normal_r[0] - np.sin(yaw) * normal_r[1],
                               np.sin(yaw) * normal_r[0] + np.cos(yaw) * normal_r[1]])
            normal /= np.linalg.norm(normal)
            facing = np.arctan2(-normal[1], -normal[0])
            far = estimate.distance > MID_DISTANCE + 0.4 or abs(estimate.lateral) > 0.3 or not estimate.complete
            distance = MID_DISTANCE if far else standoff
            target = centre + distance * normal
            self.go_to(target[0], target[1], facing)
            estimate = self.look(color)
            if estimate is None:
                estimate = self.search(color)
                if estimate is None:
                    return {"ok": False, "error": f"{color} のボードを見失いました"}
                continue
            if (not far and abs(estimate.distance - standoff) < 0.025 and abs(estimate.lateral) < 0.04
                    and abs(estimate.yaw_error) < np.radians(2.0)):
                return {"ok": True, "estimate": estimate, "distance_m": round(estimate.distance, 3),
                        "lateral_m": round(estimate.lateral, 3), "yaw_deg": round(float(np.degrees(estimate.yaw_error)), 2)}
        return {"ok": False, "error": "ボードの正面に位置決めできませんでした"}
