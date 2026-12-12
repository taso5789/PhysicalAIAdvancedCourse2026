"""評価実験の結果（docs/results/*.json）から、レポート用の図を docs/images/ に描く。

  python scripts/plot_wipe.py            # 結果のあるものを全部描く
  python scripts/plot_wipe.py control    # 図を選んで描く

色は「何を表すか」で決めて、どの図でも同じにする（力制御＝青、位置制御・柔らかいばね＝橙、位置制御・硬いばね＝緑）。
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
import numpy as np                                                # noqa: E402
from matplotlib import font_manager                               # noqa: E402
from matplotlib.lines import Line2D                               # noqa: E402
from matplotlib.patches import PathPatch                          # noqa: E402
from matplotlib.path import Path as MplPath                       # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, IMAGES = ROOT / "docs" / "results", ROOT / "docs" / "images"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RAMP = {"gentle": "#84b9f3", "normal": "#257de0", "firm": "#0f4a96"}        # 弱い → 強い（同じ色相の濃淡）
INK, MUTED, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
MODES = {"force": ("力制御（本作）", BLUE), "position_soft": ("位置の目標だけ・柔らかいばね", ORANGE),
         "position_stiff": ("位置の目標だけ・硬いばね", AQUA)}
STRENGTH_JP = {"gentle": "優しく 4 N", "normal": "普通 8 N", "firm": "強め 14 N"}
CAMERA_TO_BOARD = 0.70           # 拭き取り位置での、カメラから板面までの距離 [m]（0.58 + カメラの取り付け位置 0.12）


def setup():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    family = next((name for name in ("Yu Gothic", "Meiryo", "BIZ UDGothic", "MS Gothic", "Noto Sans CJK JP", "IPAexGothic")
                   if name in installed), None)
    if family is None:
        raise SystemExit("日本語のフォント（Yu Gothic、Meiryo など）が見つかりません")
    plt.rcParams.update({
        "font.family": family, "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": AXIS,
        "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.7, "grid.linestyle": "-",
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.major.size": 3, "ytick.major.size": 0, "legend.frameon": False, "legend.fontsize": 8.5,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "figure.dpi": 100,
        "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    })


def load(name):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def heading(fig, title, subtitle):
    """図の上に、言いたいこと（題）と、何を描いたか（副題）を左寄せで置く。"""
    fig.text(0.012, 0.985, title, fontsize=11.5, fontweight="bold", va="top", ha="left", color=INK)
    fig.text(0.012, 0.985 - 0.26 / fig.get_figheight(), subtitle, fontsize=8.5, va="top", ha="left", color=MUTED,
             linespacing=1.5)


def save(fig, name):
    IMAGES.mkdir(parents=True, exist_ok=True)
    path = IMAGES / f"{name}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"保存：{path.relative_to(ROOT)}")


def markers(ax, x, y, color, **options):
    """線と、白い縁どりの点。"""
    return ax.plot(x, y, color=color, marker="o", markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.4, **options)[0]


def rounded_bars(ax, xs, heights, width, color):
    """上端の角だけを丸めた棒（下端は基線に揃える）。軸の範囲と図の大きさを決めたあとに呼ぶ。"""
    ax.figure.canvas.draw()
    origin, corner = ax.transData.inverted().transform([(0.0, 0.0), (4.0, 4.0)])     # 丸みは画面上で 4 px
    rx, ry = abs(corner[0] - origin[0]), abs(corner[1] - origin[1])
    for x, height in zip(xs, heights):
        if height <= 0:
            continue
        left, right, r_x, r_y = x - width / 2, x + width / 2, min(rx, width / 2), min(ry, height)
        vertices = [(left, 0), (left, height - r_y), (left, height), (left + r_x, height), (right - r_x, height),
                    (right, height), (right, height - r_y), (right, 0), (left, 0)]
        codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CURVE3,
                 MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor=color, edgecolor="none", linewidth=0))


def key(color, label, marker="o"):
    return Line2D([], [], color=color, marker=marker, markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.4,
                  linewidth=1.5, label=label)


# --------------------------------------------------------------------------- 図：力制御の有無
def fig_control(data):
    rows, target = data["rows"], data["target_force"]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.0, 6.0), sharex=True, height_ratios=[1.7, 1.0])
    fig.subplots_adjust(left=0.085, right=0.985, top=0.84, bottom=0.135, hspace=0.16)
    heading(fig, "板面の位置の推定がずれても、力制御なら押す力は 8 N のまま",
            "同じ経路を3通りの制御でなぞった結果（水性インク、1回拭き）\n"
            "上：押し付け力の真値（なぞっている間の平均。縦棒は標準偏差）　下：消えた落書きの割合")
    offsets = sorted({row["offset_mm"] for row in rows})
    top.plot([offsets[0] - 3.4, offsets[-1]], [target, target], color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    top.text(offsets[0] - 3.4, target + 1.2, f"目標 {target:.0f} N", fontsize=8.5, color=MUTED, ha="left", va="bottom")
    for mode, (label, color) in MODES.items():
        chosen = sorted((row for row in rows if row["mode"] == mode), key=lambda row: row["offset_mm"])
        x = [row["offset_mm"] for row in chosen]
        mean, sd = np.array([row["true_mean"] for row in chosen]), np.array([row["true_std"] for row in chosen])
        top.vlines(x, mean - sd, mean + sd, color=color, linewidth=1.1, zorder=2)
        markers(top, x, mean, color, zorder=4 if mode == "force" else 3)
        ending = {"force": "力制御  8.0 N", "position_soft": "柔らかいばね  18 N", "position_stiff": "硬いばね  39 N"}[mode]
        top.text(x[-1] + 1.3, mean[-1], ending, fontsize=8.5, va="center", ha="left", color=INK)
        erased = [100.0 * (1.0 - row["remaining"]) for row in chosen]
        shift = {"force": -2.05, "position_soft": 0.0, "position_stiff": 2.05}[mode]
        bottom.set_xlim(offsets[0] - 4.5, offsets[-1] + 12.5)
        bottom.set_ylim(0, 118)
        rounded_bars(bottom, [value + shift for value in x], erased, 1.75, color)
        for value, percent in zip(x, erased):
            if percent < 99.5:                                    # 100% でない棒にだけ値を書く
                bottom.text(value + shift, percent + 4, f"{percent:.0f}", fontsize=8, ha="center", va="bottom", color=INK)
    top.set_ylim(-2.5, 64)
    top.set_yticks([0, 8, 20, 40, 60])
    top.set_ylabel("押し付け力 [N]")
    top.legend(handles=[key(color, label) for label, color in MODES.values()], loc="upper left", bbox_to_anchor=(0.0, 1.0),
               handlelength=1.6, borderaxespad=0.2)
    worst = max((row for row in rows if row["mode"] == "position_stiff"), key=lambda row: row["offset_mm"])
    top.annotate(f"反力で台車が押され、\n最大 {worst['base_yaw_deg']:.0f} 度回ってしまう", xy=(offsets[-1], worst["true_mean"]),
                 xytext=(offsets[-1] - 11.5, 52),
                 fontsize=8.5, color=INK, ha="left", va="center",
                 arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.7, "shrinkA": 2, "shrinkB": 6})
    bottom.set_yticks([0, 50, 100])
    bottom.set_ylabel("消えた落書き [%]")
    bottom.grid(axis="x", visible=False)
    top.grid(axis="x", visible=False)
    scales = {row["offset_mm"]: row["depth_scale"] for row in rows}
    bottom.set_xticks(offsets)
    bottom.set_xticklabels([f"{value:+.1f}\n（距離が {100 * (scales[value] - 1):+.0f}%）".replace("+0%", "±0%") for value in offsets])
    bottom.set_xlabel("カメラで推定した板面の位置の誤差 [mm]（＋：実際の板面のほうが手前。下段はカメラの距離の倍率誤差）")
    save(fig, "fig_control")


# --------------------------------------------------------------------------- 図：押し付け力の時間変化
def fig_trace(data):
    series = data["series_scale_1.01"]
    stats = {row["mode"]: row for row in data["rows"] if row["depth_scale"] == 1.01}
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.80, bottom=0.115, hspace=0.34)
    heading(fig, "力制御は、触れてから約 0.1 秒で 8 N に落ち着き、往復のあいだ保つ",
            f"板面が推定より {stats['force']['offset_mm']:.1f} mm 手前にある条件（カメラの距離が 1% 遠く見える）での、押し付け力の真値")
    names = {"force": "力制御（本作）", "position_soft": "位置の目標だけ・柔らかいばね"}
    phase_jp = {"approach": "近づく", "settle": "力を立ち上げる", "stroke": "なぞる（往復）", "lift": "離す"}
    for ax, mode in zip(axes, ("force", "position_soft")):
        rows = series[mode]
        time = np.array([row[0] for row in rows])
        force = np.array([row[2] for row in rows])
        phases = [row[3] for row in rows]
        start = time[0]
        ax.axhline(data["target_force"], color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
        ax.plot(time - start, force, color=MODES[mode][1], linewidth=1.0, zorder=3)
        boundaries = [(index, phases[index]) for index in range(len(phases)) if index == 0 or phases[index] != phases[index - 1]]
        for index, phase in boundaries:
            if index > 0:
                ax.axvline(time[index] - start, color=AXIS, linewidth=0.7, zorder=1)
            if phase != "settle":                                 # 「力を立ち上げる」は短いので、ラベルは省く
                ax.text(time[index] - start + 0.15, 21.2, phase_jp[phase], fontsize=8, color=MUTED, va="top", ha="left")
        row = stats[mode]
        ax.set_title(f"{names[mode]}　なぞっている間の平均 {row['true_mean']:.1f} N（標準偏差 {row['true_std']:.2f} N）",
                     fontsize=9, loc="left", color=INK, pad=5)
        ax.set_ylim(0, 22)
        ax.set_yticks([0, 8, 16])
        ax.set_ylabel("押し付け力 [N]")
        ax.grid(axis="x", visible=False)
    axes[0].text(axes[0].get_xlim()[1], data["target_force"] + 0.9, "目標 8 N", fontsize=8.5, color=MUTED, ha="right", va="bottom")
    axes[1].set_xlabel("拭き取りを始めてからの時間 [s]")
    save(fig, "fig_trace")


# --------------------------------------------------------------------------- 図：強さ × インク
def fig_strength(data):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.9), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.80, top=0.66, bottom=0.12, wspace=0.10)
    heading(fig, "水性は普通の強さ1回で消え、油性は強めに押さないと消えない",
            "拭いた回数と、落書きの残り（真値）。押す強さは力制御の目標値")
    for ax, kind in zip(axes, ("water", "oil")):
        for row in (row for row in data["rows"] if row["ink"] == kind):
            remaining = 100.0 * np.array(row["truth"])
            markers(ax, range(len(remaining)), remaining, RAMP[row["strength"]],
                    zorder={"gentle": 3, "normal": 4, "firm": 5}[row["strength"]])
        ax.set_title(f"{data['inks'][kind]['label']}インク", fontsize=9.5, loc="left", color=INK, pad=6)
        ax.set_xticks(range(data["passes"] + 1))
        ax.set_xticklabels(["拭く前"] + [f"{count} 回" for count in range(1, data["passes"] + 1)])
        ax.set_xlim(-0.25, data["passes"] + 0.25)
        ax.set_ylim(-6, 108)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("落書きの残り [%]")
    water = {row["strength"]: row for row in data["rows"] if row["ink"] == "water"}
    oil = {row["strength"]: row for row in data["rows"] if row["ink"] == "oil"}
    axes[0].annotate(f"優しく：1回では {100 * water['gentle']['truth'][1]:.0f}% 残る", xy=(1, 100 * water["gentle"]["truth"][1]),
                     xytext=(1.25, 62), fontsize=8.5, color=INK, ha="left", va="center",
                     arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.7, "shrinkA": 2, "shrinkB": 5})
    axes[0].text(1.95, 12, "普通・強め：\n1回で消える\n（線が重なる）", fontsize=8.5, color=INK, ha="left", va="bottom",
                 linespacing=1.4)
    for strength, label in (("gentle", "優しく：落ちない"), ("normal", f"普通：3回でも\n{100 * oil['normal']['truth'][-1]:.0f}% 残る"),
                            ("firm", "強め：1回で消える")):
        axes[1].text(data["passes"] + 0.18, 100 * oil[strength]["truth"][-1], label, fontsize=8.5, color=INK, ha="left",
                     va="center", clip_on=False)
    fig.legend(handles=[key(RAMP[name], label) for name, label in STRENGTH_JP.items()], loc="upper left",
               bbox_to_anchor=(0.075, 0.855), ncols=3, handlelength=1.6, columnspacing=1.6, title="押す強さ（線の濃さ）",
               title_fontsize=8.5, alignment="left")
    save(fig, "fig_strength")


# --------------------------------------------------------------------------- 図：押し付け力の上限
def fig_push(data):
    rows = data["rows"]
    force = [row["target_force"] for row in rows]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.0, 4.7), sharex=True, height_ratios=[1.5, 1.0])
    fig.subplots_adjust(left=0.085, right=0.985, top=0.83, bottom=0.165, hspace=0.18)
    heading(fig, "強く押しすぎると、アームより先に台車が押し負ける",
            "力制御の目標値だけを上げていったときの、台車の動きと拭き取りの結果（真値）")
    shift = [row["base_shift_mm"] for row in rows]
    markers(top, force, shift, BLUE)
    top.set_ylim(-12, 240)
    top.set_yticks([0, 100, 200])
    top.set_ylabel("台車が動いた距離 [mm]")
    by_force = {row["target_force"]: row for row in rows}
    top.text(20, 22, f"20 N までは {by_force[20.0]['base_shift_mm']:.1f} mm 以下", fontsize=8.5, color=INK, ha="right", va="bottom")
    top.annotate(f"26 N：滑り始める（{by_force[26.0]['base_shift_mm']:.0f} mm）", xy=(26, by_force[26.0]["base_shift_mm"]),
                 xytext=(18.5, 80), fontsize=8.5, color=INK, ha="right", va="center",
                 arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.7, "shrinkA": 2, "shrinkB": 5})
    top.text(31.2, by_force[32.0]["base_shift_mm"], f"32 N：押し負けて {by_force[32.0]['base_yaw_deg']:.0f} 度回る", fontsize=8.5,
             color=INK, ha="right", va="center")
    bottom.set_xlim(1.5, 42.5)
    bottom.set_ylim(0, 122)
    erased = [100.0 * (1.0 - row["remaining"]) for row in rows]
    rounded_bars(bottom, force, erased, 1.5, BLUE)
    for value, percent in zip(force, erased):
        if percent < 99.5:
            bottom.text(value, percent + 4, f"{percent:.0f}", fontsize=8, ha="center", va="bottom", color=INK)
    bottom.set_yticks([0, 50, 100])
    bottom.set_ylabel("消えた落書き [%]")
    bottom.set_xticks(force)
    names = {4.0: "\n優しく", 8.0: "\n普通", 14.0: "\n強め"}
    bottom.set_xticklabels([f"{value:.0f}{names.get(value, chr(10) + ' ')}" for value in force])
    bottom.set_xlabel("押し付け力の目標 [N]（水性インク、1回拭き）")
    for ax in (top, bottom):
        ax.grid(axis="x", visible=False)
    save(fig, "fig_push")


# --------------------------------------------------------------------------- 図：接触の設定（開発中にぶつかった問題）
def fig_contact(data):
    rows = {row["setting"]: row for row in data["rows"]}
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.765, bottom=0.11, hspace=0.36)
    heading(fig, "接触の設定が既定のままだと、パッドが板面で跳ねて拭き残す",
            "同じ制御器・同じ経路・同じ目標の力（8 N）で拭いたときの、押し付け力の真値。違いは、パッドとボードの接触の設定だけ\n"
            f"なぞっている間の平均はどちらも {rows['tuned']['true_mean']:.1f} N なので、平均だけを見ていると違いに気づけない")
    names = {"default": "MuJoCo の既定の設定", "tuned": "摩擦方向の時定数を長くした設定（本作）"}
    colors = {"default": MUTED, "tuned": BLUE}                    # 本作を色で、比較の相手は灰色で描く
    for ax, setting in zip(axes, ("default", "tuned")):
        series = [row for row in data["series"][setting] if row[3] in ("settle", "stroke", "lift")]
        time = np.array([row[0] for row in series])
        force = np.array([row[2] for row in series])
        ax.axhline(data["target_force"], color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
        ax.plot(time - time[0], force, color=colors[setting], linewidth=0.8, zorder=3)
        row = rows[setting]
        ax.set_title(f"{names[setting]}　標準偏差 {row['true_std']:.1f} N、板に触れていた時間 {100 * row['contact_ratio']:.0f}%、"
                     f"落書きの残り {100 * row['remaining']:.0f}%", fontsize=9, loc="left", color=INK, pad=5)
        ax.set_ylim(0, 66)
        ax.set_yticks([0, 8, 20, 40, 60])
        ax.set_ylabel("押し付け力 [N]")
        ax.grid(axis="x", visible=False)
    axes[0].text(axes[0].get_xlim()[1], data["target_force"] + 2.0, "目標 8 N", fontsize=8.5, color=MUTED, ha="right", va="bottom")
    axes[1].set_xlabel("パッドが板に触れてからの時間 [s]")
    save(fig, "fig_contact")


# --------------------------------------------------------------------------- 図：カメラの誤差と、触れて測った板面の位置
def fig_calibration(data):
    trials = data["trials"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 3.55))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.75, bottom=0.15, wspace=0.26)
    heading(fig, "カメラの距離の誤差は板面の位置のずれになり、そのずれは触れれば測れる",
            f"配置・出発位置・カメラの倍率誤差を乱数で変えた通し試験 {len(trials)} 回の記録")
    scale, offset = [], []
    for trial in trials:
        for approach in trial["approaches"]:
            scale.append(100.0 * (trial["depth_scale"] - 1.0))
            offset.append(approach["offset_mm"])
    line = np.linspace(-1.7, 1.7, 50)
    left.plot(line, 1000.0 * CAMERA_TO_BOARD * (1.0 - 1.0 / (1.0 + line / 100.0)), color=MUTED, linewidth=0.9, zorder=2)
    left.plot(scale, offset, linestyle="none", marker="o", markersize=6, color=MUTED, markeredgecolor=SURFACE,
              markeredgewidth=1.2, zorder=3)
    left.text(-0.45, -6.3, "線：計算値\n（カメラから板面までの\n　距離 0.70 m × 倍率誤差）", fontsize=8.5, color=INK, ha="left", va="top",
              linespacing=1.4)
    left.set_title("カメラで推定した板面の位置の誤差", fontsize=9.5, loc="left", color=INK, pad=6)
    left.set_xlabel("カメラの距離の倍率誤差 [%]")
    left.set_ylabel("板面の位置の誤差 [mm]")
    left.set_xlim(-1.8, 1.8)
    left.set_ylim(-13, 13)
    truth, touched = [], []
    for trial in trials:
        plane = {approach["color"]: approach["offset_mm"] for approach in trial["approaches"]}
        for wipe in trial["wipes"]:
            if wipe["contact_offset"] is not None:
                truth.append(plane[wipe["color"]])
                touched.append(1000.0 * wipe["contact_offset"])
    right.plot([-13, 13], [-13, 13], color=MUTED, linewidth=0.9, zorder=2)
    right.plot(truth, touched, linestyle="none", marker="o", markersize=6, color=BLUE, markeredgecolor=SURFACE,
               markeredgewidth=1.2, zorder=3)
    difference = np.abs(np.array(touched) - np.array(truth))
    right.text(-1.3, -4.4, f"線：一致\n差の平均 {difference.mean():.2f} mm\n（最大 {difference.max():.2f} mm、{len(truth)} 回）",
               fontsize=8.5, color=INK, ha="left", va="top", linespacing=1.4)
    right.set_title("パッドが触れた位置から求めた誤差", fontsize=9.5, loc="left", color=INK, pad=6)
    right.set_xlabel("板面の位置の誤差・真値 [mm]")
    right.set_ylabel("触れて測った誤差 [mm]")
    right.set_xlim(-13, 13)
    right.set_ylim(-13, 13)
    right.set_aspect("equal", adjustable="box")
    save(fig, "fig_calibration")


FIGURES = {"control": ("control", fig_control), "trace": ("control", fig_trace), "strength": ("strength", fig_strength),
           "push": ("push", fig_push), "contact": ("contact", fig_contact), "calibration": ("random", fig_calibration)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    names = sys.argv[1:] or list(FIGURES)
    unknown = [name for name in names if name not in FIGURES]
    if unknown:
        raise SystemExit(f"図の名前は {list(FIGURES)} から選んでください: {unknown}")
    setup()
    for name in names:
        source, draw = FIGURES[name]
        data = load(source)
        if data is None:
            print(f"{name}：docs/results/{source}.json がありません（scripts/evaluate_wipe.py {source} を先に実行）")
            continue
        draw(data)


if __name__ == "__main__":
    main()
