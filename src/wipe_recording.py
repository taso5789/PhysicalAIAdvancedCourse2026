"""拭き取り作業の録画。シミュレータの映像に、指示・AI の判断・力覚センサの値などを重ねて mp4 にする。

画面の構成（1280x720）
  左上  ：部屋の映像（撮影用カメラ。ロボットは使わない）
  右    ：頭部カメラの画像、落書きの残り（真値とロボットの計測）、押し付け力のグラフ
  下    ：利用者の指示と、AI が選んだ手・その理由・結果
早送りしている区間は、右下に倍率を表示する。LLM の応答を待っている時間は録画に含めない。
"""
import os
from collections import deque
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wipe_sim import COLORS

W, H = 1280, 720
MAIN = (960, 540)
BG, PANEL, LINE = (16, 20, 28), (27, 33, 45), (58, 68, 86)
TEXT, DIM, ACCENT, WARN, GOOD = (236, 239, 244), (150, 160, 176), (110, 212, 255), (255, 209, 102), (120, 220, 140)
BOARD_RGB = {"red": (235, 72, 72), "green": (72, 200, 96), "blue": (84, 124, 245)}
JP = {"red": "赤", "green": "緑", "blue": "青"}
STRENGTH_JP = {"gentle": "優しく 4 N", "normal": "普通 8 N", "firm": "強め 14 N"}
SPEEDS = {"approach_board": 4, "inspect_board": 1, "wipe_board": 2}
# 判断や結果を読めるように、シミュレーションを止めて同じ場面を映す秒数
HOLDS = {"wait": 0.3, "call": 1.0, "inspect": 1.6, "result": 0.6, "final": 6.0}
WHO = {"llm": "AI（Claude）の判断", "local": "ローカル AI（日本語指示の分類）",
       "mock": "決まった手順の代役（AI は使っていません）", "demo": "比較実験（判断役なし）"}


def _font(size, bold=False):
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for name in (["meiryob.ttc"] if bold else []) + ["meiryo.ttc", "YuGothM.ttc", "msgothic.ttc"]:
        if (fonts / name).is_file():
            return ImageFont.truetype(str(fonts / name), size)
    raise ValueError("日本語表示用のフォント（Meiryo など）が見つかりません")


def wrap_text(text, font, width):
    lines, line = [], ""
    for char in text:
        if char == "\n" or (line and font.getlength(line + char) > width):
            lines.append(line)
            line = "" if char == "\n" else char
        else:
            line += char
    if line:
        lines.append(line)
    return lines


def step_label(tool, color, strength=None):
    board = f"{JP.get(color, '?')}のボード"
    if tool == "approach_board":
        return f"移動：{board}へ"
    if tool == "inspect_board":
        return f"確認：{board}をカメラで見る"
    if tool == "wipe_board":
        return f"拭く：{board}（{STRENGTH_JP.get(strength, strength)}）"
    return str(tool)


def result_text(step):
    result = step["result"]
    if not result.get("ok"):
        return "できなかった：" + str(result.get("error", ""))
    if step["tool"] == "approach_board":
        return f"正面に到着（板面まで {result['distance_m']:.2f} m）"
    if step["tool"] == "inspect_board":
        if result["clean"]:
            return "落書きなし（きれい）"
        return f"落書き {result['ink_area_cm2']:.0f} cm²（最初の {result['remaining_ratio']:.0%}）"
    if not result.get("wiped"):
        return "落書きが無いので拭かなかった"
    return f"{result['measured_force_n']:.1f} N で {result['path_m']:.1f} m 拭いた"


class WipeRecorder:
    fps = 20

    def __init__(self, sim, path, instruction="", provider="llm", speeds=None, overwrite=False):
        self.sim = None
        self.path = Path(path)
        if self.path.suffix.lower() != ".mp4":
            raise ValueError("録画の保存先は .mp4 にしてください")
        if self.path.exists() and not overwrite:
            raise ValueError("録画先が既にあります。別のファイル名を指定してください")
        self.fonts = {"tiny": _font(15), "small": _font(17), "body": _font(19), "label": _font(22, True),
                      "text": _font(24), "big": _font(34, True), "title": _font(44, True)}
        self.speeds = {**SPEEDS, **(speeds or {})}
        self.holds = dict(HOLDS)
        self.camera = mujoco.MjvCamera()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = imageio_ffmpeg.write_frames(str(self.path), (W, H), fps=self.fps, codec="libx264", quality=7,
                                                  pix_fmt_out="yuv420p", output_params=["-movflags", "+faststart"])
        self.writer.send(None)
        self.frames = 0
        self._scene = self._head = None
        self._tick = 0
        self.attach(sim)
        self.begin(instruction, provider)

    # ------------------------------------------------------------ 場面の切り替え
    def attach(self, sim):
        """撮影する対象を、別のシミュレーションに切り替える（場面ごとに落書きの配置＝モデルが違うため）。

        sim が None なら、説明用の静止画（card）だけを録画できる。
        """
        self.detach()
        if sim is None:
            return
        self.sim = sim
        self.scene_renderer = mujoco.Renderer(sim.model, height=MAIN[1], width=MAIN[0])
        self.head_renderer = mujoco.Renderer(sim.model, height=180, width=320)
        self.head_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        self._view = None                                  # いまのカメラ（注視点3, 距離, 方位, 仰角）
        self._moving = False                               # カメラが目標の構図へ移動中か
        self._scene = self._head = None
        self._renders = 0
        sim.on_step.append(self._on_step)

    def detach(self):
        if self.sim is None:
            return
        if self._on_step in self.sim.on_step:
            self.sim.on_step.remove(self._on_step)
        self.scene_renderer.close()
        self.head_renderer.close()
        self.sim = None

    def begin(self, instruction, provider, note=None, banner=None, heading="指示"):
        """新しい指示（場面）を始める。表示内容を初期化する。

        banner は映像の左上に出す場面の見出し、heading は下の欄の見出し（既定は「指示」）。
        """
        self.instruction, self.provider, self.note, self.banner, self.heading = instruction, provider, note, banner, heading
        self.history, self.current, self.comment, self.final = [], None, "", None
        self.speed, self.focus, self.close_up = 1, None, False
        self.paused = False                                # True の間は、シミュレーションが進んでも録画しない（場面のカット）
        self.inspect_view = None
        self.measured = {}                                 # 色 -> ロボットが最後に測った残りの割合
        self.wiping, self.force_target = None, None
        self.force_trace = deque(maxlen=600)               # (時刻, 押し付け力)
        self._next = self.sim.time if self.sim is not None else 0.0

    # ------------------------------------------------------------ ロボット・エージェントからの通知
    def observer(self, event, **info):
        if event == "agent_wait":
            self.comment = "（次の手を考えています…）"
            self.hold(self.holds["wait"])
        elif event == "agent_call":
            self.current = step_label(info["name"], info["color"], info["strength"])
            self.comment = f"「{info['comment']}」" if info["comment"] else ""
            self.hold(self.holds["call"])
        elif event == "skill":
            self.speed = self.speeds.get(info["name"], 1)
            self.focus, self.close_up = info["color"], info["name"] != "approach_board"
            self.inspect_view = None
            if info["name"] != "inspect_board":
                self.force_trace.clear()
                self.force_target = None
        elif event == "inspect":
            self.measured[info["color"]] = info["result"]["remaining_ratio"]
            self.inspect_view = self._annotate(info["result"]["image"], info["estimate"], info["ink"], info["result"])
            self.hold(self.holds["inspect"])
        elif event == "wipe_start":
            self.wiping = info["controller"]
            self.force_target = self.wiping.force_d
        elif event == "wipe_end":
            self.wiping = None
        elif event == "agent_result":
            step = info["step"]
            self.history.append((step_label(step["tool"], step.get("color"), step.get("strength")), result_text(step),
                                 bool(step["result"].get("ok"))))
            self.current, self.comment, self.speed = None, "", 1
            self.hold(self.holds["result"])
        elif event == "agent_final":
            self.final, self.speed, self.close_up = info["text"], 1, False
            self.hold(self.holds["final"])

    def _on_step(self, sim):
        if self.paused:
            self._next = sim.time
            return
        self._tick += 1
        if self.wiping is not None and self._tick % 10 == 0:
            force, _ = sim.tool_wrench()
            self.force_trace.append((sim.time, -force[2]))
        if sim.time >= self._next:
            self._next = max(self._next + self.speed / self.fps, sim.time)
            self.frame()

    # ------------------------------------------------------------ 撮影
    def _aim(self):
        """撮影用カメラの目標（注視点, 距離, 方位[deg], 仰角[deg]）。真値を使うが、ロボットの判断には渡さない。"""
        x, y, _ = self.sim.robot_pose()
        robot = np.array([x, y, 0.65])
        if self.focus is None:
            return robot, 3.9, 25.0, -26.0
        body = self.sim.boards[self.focus]["body"]
        board = self.sim.data.xpos[body]
        normal = self.sim.data.xmat[body].reshape(3, 3)[:, 2]
        facing = np.degrees(np.arctan2(-normal[1], -normal[0]))
        if self.close_up:
            return 0.4 * robot + 0.6 * board, 2.05, facing + 42.0, -13.0
        return robot + np.array([0.0, 0.0, 0.1]), 3.5, facing + 34.0, -24.0

    def _render(self):
        lookat, distance, azimuth, elevation = self._aim()
        target = np.array([*lookat, distance, azimuth, elevation])
        if self._view is None:
            self._view = target
        else:
            delta = target - self._view
            delta[4] = (delta[4] + 180.0) % 360.0 - 180.0  # 方位は近い側へ回す
            self._view = self._view + 0.12 * delta
            self._moving = bool(np.abs(delta[:4]).max() > 0.03 or np.abs(delta[4:]).max() > 1.0)
        lookat, distance, azimuth, elevation = self._view[:3], self._view[3], self._view[4], self._view[5]
        direction = np.array([np.cos(np.radians(elevation)) * np.cos(np.radians(azimuth)),
                              np.cos(np.radians(elevation)) * np.sin(np.radians(azimuth)), np.sin(np.radians(elevation))])
        for _ in range(25):                                # カメラが壁の外に出ないように、距離を詰める
            if np.abs((lookat - distance * direction)[:2]).max() < 2.85:
                break
            distance *= 0.95
        self.camera.lookat[:] = lookat
        self.camera.distance, self.camera.azimuth, self.camera.elevation = distance, azimuth, elevation
        self.scene_renderer.update_scene(self.sim.data, camera=self.camera)
        self._scene = self.scene_renderer.render().copy()
        self._renders += 1
        if self._head is None or self._renders % 2 == 0:   # 頭部カメラの小窓は1コマおきに更新する（描画時間の節約）
            self.head_renderer.update_scene(self.sim.data, camera=self.sim.cam_id)
            self._head = self.head_renderer.render().copy()

    def frame(self):
        self._render()
        self._write(self._compose())

    def hold(self, seconds):
        """シミュレーションを進めずに、同じ場面を seconds 秒ぶん映す（判断や結果を読めるようにする）。"""
        image = None
        for _ in range(max(1, round(seconds * self.fps))):
            if image is None or self._moving:              # カメラが構図を変えている間は描き直す
                self._render()
                image = self._compose()
            self._write(image)

    def card(self, title, lines, seconds=4.0, footer=None):
        """説明用の静止画（題名や結果のまとめ）。"""
        canvas = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, 0, W, 8), fill=ACCENT)
        y = 110
        for line in wrap_text(title, self.fonts["title"], W - 160):
            draw.text((80, y), line, font=self.fonts["title"], fill=TEXT)
            y += 62
        y += 26
        for line in lines:
            indent = self.fonts["text"].getlength("・") if line.startswith("・") else 0     # 箇条書きの2行目以降は字下げする
            for index, part in enumerate(wrap_text(line, self.fonts["text"], W - 180 - indent)):
                draw.text((90 + (indent if index else 0), y), part, font=self.fonts["text"], fill=TEXT)
                y += 38
            y += 8
        if footer:
            draw.text((80, H - 70), footer, font=self.fonts["body"], fill=DIM)
        image = np.asarray(canvas)
        for _ in range(round(seconds * self.fps)):
            self._write(image)

    def _write(self, image):
        self.writer.send(np.ascontiguousarray(image))
        if self.frames == 0:
            Image.fromarray(image).save(self.path.with_suffix(".preview.png"))
        self.frames += 1

    # ------------------------------------------------------------ 画面の組み立て
    def _annotate(self, rgb, estimate, ink, result):
        """頭部カメラの画像に、認識結果（落書きを囲む枠）を描き込む。"""
        image = Image.fromarray(rgb).resize((320, 180), Image.LANCZOS)
        draw = ImageDraw.Draw(image)
        if ink.bbox is not None and not result["clean"]:
            cam = self.sim.camera_model
            focal = 90.0 / np.tan(np.radians(cam.fovy) / 2)
            x0, y0, x1, y1 = ink.bbox
            corners = []
            for bx, by in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
                point = estimate.pose[:3, 3] + bx * estimate.pose[:3, 0] + by * estimate.pose[:3, 1]
                local = cam.rot.T @ (point - cam.pos)
                corners.append((160.0 + focal * local[0] / -local[2], 90.0 - focal * local[1] / -local[2]))
            draw.line(corners + corners[:1], fill=(255, 150, 30), width=2)
        label = "落書きなし" if result["clean"] else f"落書き {result['ink_area_cm2']:.0f} cm²"
        draw.rectangle((0, 156, 320, 180), fill=(0, 0, 0))
        draw.text((8, 158), "認識結果：" + label, font=self.fonts["tiny"], fill=WARN)
        return np.asarray(image)

    def _compose(self):
        fonts = self.fonts
        canvas = Image.new("RGB", (W, H), BG)
        canvas.paste(Image.fromarray(self._scene), (0, 0))
        draw = ImageDraw.Draw(canvas)
        if self.banner:                                    # 場面の見出し
            box = (0, 0, round(fonts["label"].getlength(self.banner)) + 36, 44)
            overlay = Image.new("RGB", (box[2], box[3]), (10, 13, 20))
            canvas.paste(Image.blend(canvas.crop(box), overlay, 0.80), (0, 0))
            draw.rectangle((0, 0, 6, 44), fill=ACCENT)
            draw.text((20, 8), self.banner, font=fonts["label"], fill=TEXT)
        # ---- 右：頭部カメラ
        x0 = 972
        draw.text((x0, 6), "頭部カメラ（ロボットの視点）", font=fonts["small"], fill=DIM)
        head = self.inspect_view if self.inspect_view is not None else self._head
        canvas.paste(Image.fromarray(head).resize((300, 169)), (x0, 32))
        # ---- 右：落書きの残り
        y = 214
        draw.text((x0, y), "落書きの残り：真値（ロボットの計測値）", font=fonts["tiny"], fill=DIM)
        for index, color in enumerate(COLORS):
            yy = y + 30 + index * 30
            remaining = self.sim.ink_remaining(color)
            draw.rectangle((x0, yy + 3, x0 + 14, yy + 19), fill=BOARD_RGB[color])
            draw.text((x0 + 20, yy - 2), JP[color], font=fonts["body"], fill=TEXT)
            draw.rectangle((x0 + 48, yy + 4, x0 + 158, yy + 18), fill=LINE)
            if remaining > 0:
                draw.rectangle((x0 + 48, yy + 4, x0 + 48 + round(110 * remaining), yy + 18), fill=BOARD_RGB[color])
            draw.text((x0 + 166, yy - 2), f"{remaining:4.0%}", font=fonts["body"], fill=TEXT)
            if color in self.measured:
                draw.text((x0 + 226, yy), f"({self.measured[color]:.0%})", font=fonts["small"], fill=DIM)
        # ---- 右：押し付け力
        y = 330
        draw.text((x0, y), "押し付け力（手首の力覚センサ）", font=fonts["small"], fill=DIM)
        box = (x0, y + 74, x0 + 300, y + 200)
        draw.rectangle(box, fill=PANEL, outline=LINE)
        top = 18.0                                         # グラフの縦軸の上限 [N]

        def to_y(value):
            return box[3] - (box[3] - box[1]) * min(max(value, 0.0), top) / top

        for level in (4, 8, 14):
            draw.line((box[0], to_y(level), box[2], to_y(level)), fill=LINE)
            draw.text((box[0] + 5, to_y(level) - 18), f"{level}", font=fonts["tiny"], fill=DIM)
        if self.force_target is not None:
            for start in range(box[0], box[2], 12):        # 目標値（破線）
                draw.line((start, to_y(self.force_target), start + 6, to_y(self.force_target)), fill=WARN, width=2)
            draw.text((x0 + 164, y + 38), f"目標 {self.force_target:.0f} N", font=fonts["body"], fill=WARN)
        if self.force_trace:
            now, value = self.force_trace[-1]
            draw.text((x0, y + 26), f"{max(value, 0.0):4.1f} N", font=fonts["big"], fill=TEXT)
            span = 12.0                                    # 横軸：直近 12 秒
            points = [(box[2] - (now - t) / span * (box[2] - box[0]), to_y(f)) for t, f in self.force_trace if now - t <= span]
            if len(points) >= 2:
                draw.line(points, fill=ACCENT, width=2)
        else:
            draw.text((x0, y + 26), " ―  N", font=fonts["big"], fill=LINE)
        # ---- 下：指示と AI の判断
        draw.rectangle((0, MAIN[1], W, H), fill=PANEL)
        draw.rectangle((0, MAIN[1], W, MAIN[1] + 2), fill=LINE)
        draw.rectangle((16, 552, 76, 582), fill=ACCENT)
        draw.text((23, 554), self.heading, font=fonts["label"], fill=BG)
        lines = wrap_text(self.instruction, fonts["text"], 850)
        if len(lines) > 2:
            lines = lines[:2]
            lines[1] = lines[1][:-1] + "…"
        for index, line in enumerate(lines):
            draw.text((88, 551 + index * 30), line, font=fonts["text"], fill=TEXT)
        who = WHO[self.provider]
        draw.text((16, 616), who, font=fonts["small"], fill=ACCENT)
        if self.provider != "demo":                        # 何手目か（比較実験では出さない）
            count = f"{len(self.history) + 1} 手目" if self.current else f"{len(self.history)} 手 完了"
            draw.text((16 + fonts["small"].getlength(who) + 14, 616), count, font=fonts["small"], fill=DIM)
        if self.history:
            label, outcome, ok = self.history[-1]
            draw.text((16, 640), f"{'✓' if ok else '×'} {label} → {outcome}"[:60], font=fonts["body"], fill=GOOD if ok else WARN)
        if self.current:
            draw.text((16, 664), "▶ " + self.current, font=fonts["label"], fill=WARN)
        if self.comment:
            draw.text((16 if not self.current else 44, 692), self.comment[:52], font=fonts["body"], fill=TEXT)
        # ---- 右下：速度と時刻
        speed = "等速" if self.speed == 1 else f"{self.speed} 倍速"
        draw.text((x0, 550), speed, font=fonts["big"], fill=TEXT if self.speed == 1 else WARN)
        draw.text((x0 + 150, 564), f"経過 {self.sim.time:5.1f} 秒", font=fonts["body"], fill=DIM)
        if self.note:
            draw.text((x0, 604), self.note, font=fonts["small"], fill=ACCENT)
        if self.provider == "llm":
            draw.text((x0, 690), "※ LLM の応答待ちは省いています", font=fonts["tiny"], fill=DIM)
        # ---- 完了報告
        if self.final:
            report = wrap_text(self.final, fonts["body"], 560)
            if len(report) > 9:
                report = report[:9]
                report[-1] = report[-1][:-1] + "…"
            box = (16, MAIN[1] - 62 - 27 * len(report), 624, MAIN[1] - 14)
            overlay = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), (10, 13, 20))
            canvas.paste(Image.blend(canvas.crop(box), overlay, 0.88), box[:2])
            draw.rectangle(box, outline=ACCENT, width=2)
            draw.text((box[0] + 20, box[1] + 10), "完了報告" + ("（Claude）" if self.provider == "llm" else ""),
                      font=fonts["label"], fill=ACCENT)
            for index, line in enumerate(report):
                draw.text((box[0] + 20, box[1] + 44 + index * 27), line, font=fonts["body"], fill=TEXT)
        return np.asarray(canvas)

    # ------------------------------------------------------------ 終了
    def close(self):
        try:
            if self.writer is not None:
                self.writer.close()
                self.writer = None
        finally:
            self.detach()

    @property
    def duration(self):
        return self.frames / self.fps
