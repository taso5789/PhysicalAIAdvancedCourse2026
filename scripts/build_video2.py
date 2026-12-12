"""提出用の動画（3分以内）を作る。場面ごとに録画して部品（mp4）を作り、最後に1本につなぐ。

  python scripts/build_video2.py                          # 判断役は Claude（API を使う）
  python scripts/build_video2.py --agent local             # 学習した日本語の分類器（オフライン）
  python scripts/build_video2.py --agent mock             # API を使わない下見（判断役は決まった手順の代役）
  python scripts/build_video2.py --scenes hint --force    # 1つの場面だけ撮り直して、つなぎ直す

場面：題名 → all（全部きれいに）→ compare（力制御あり／なしの比較）→ hint（言葉で条件を伝える）
      → refuse（できない仕事）→ まとめ。時間に収まらない場合は refuse、hint の順に省く。
早送りは最大 2 倍で、倍率は画面の右下に出す。画面収録はせず、シミュレータの描画から直接 mp4 を作る
（個人情報が映り込まない）。部品は outputs/video2/<agent>/ に置く。
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent import PROVIDERS, AgentError, run_agent                 # noqa: E402
from navigation import STANDOFF                                   # noqa: E402
from skills import STRENGTHS, Robot                               # noqa: E402
from wipe_main import console                                     # noqa: E402
from wipe_recording import WipeRecorder                           # noqa: E402
from wipe_sim import COLORS, BoardInk, WipeSim, make_shape, parse_layout   # noqa: E402

RESULTS = ROOT / "docs" / "results"
LIMIT = 178.0                    # 動画の長さの上限 [秒]（規定の3分に対して少し余裕を見る）
SPEEDS = {"approach_board": 2, "inspect_board": 1, "wipe_board": 2}
HOLDS = {"wait": 0.2, "call": 0.5, "inspect": 1.3, "result": 0.4, "final": 4.5}
FRONT_OF_RED = (2.951 - STANDOFF, 0.0, 0.0)
RECORDED = ["all", "compare", "hint", "refuse"]                   # シミュレーションを録画する場面
ORDER = ["title", "all", "compare", "hint", "refuse", "summary"]  # つなぐ順番
OPTIONAL = ["refuse", "hint"]                                     # 長さが上限を超えるときに外す順


def load(name):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def new_recorder(sim, path, provider):
    recorder = WipeRecorder(sim, path, provider=provider, overwrite=True)
    recorder.speeds.update(SPEEDS)
    recorder.holds.update(HOLDS)
    return recorder


# --------------------------------------------------------------------------- 場面
def agent_scene(path, agent, options, instruction, banner, boards, seed, start, read_seconds=2.0):
    """選んだ判断役に指示を渡し、作業が終わるまで録画する。"""
    sim = WipeSim(layout=parse_layout(boards, seed), start=start, seed=seed, depth_scale=1.01)
    recorder = new_recorder(sim, path, agent)
    try:
        recorder.begin(instruction, agent, note="カメラの距離の誤差：+1%", banner=banner)

        def observer(event, **info):
            console(event, **info)
            recorder.observer(event, **info)

        robot = Robot(sim, observer)
        recorder.hold(read_seconds)                                # 指示を読む時間
        report = run_agent(instruction, robot, agent, **options)
        truth = {color: round(sim.ink_remaining(color), 3) for color in COLORS}
    finally:
        recorder.close()
        sim.close()
    print("【報告】" + report["final"].replace("\n", " / "), flush=True)
    return {"seconds": recorder.duration, "instruction": instruction, "boards": boards, "steps": report["steps"],
            "final": report["final"], "usage": report["usage"], "model": report["model"], "truth_remaining": truth}


def compare_scene(path):
    """同じ落書き・同じ経路・同じカメラ誤差で、法線方向を「位置の目標だけ」と「力制御」で拭き比べる。

    位置決めとアームの出し入れは録画せず、板に近づいてから離れるまでだけを映す。
    """
    target = STRENGTHS["normal"]
    variants = [("力制御なし（位置の目標だけ）", "推定した板面を目標に、力を見ないでなぞる",
                 {"force_control": False, "k_normal": 800.0, "press_depth": target / 800.0}),
                ("力制御あり", "触れるまで近づき、力覚センサを見て 8 N を保つ", {})]
    recorder, rows = None, []
    try:
        for label, comment, options in variants:
            sim = WipeSim(layout={"red": BoardInk("water", make_shape("cross", size=0.10), "cross")}, start=FRONT_OF_RED,
                          seed=1, depth_scale=0.99)
            robot = Robot(sim)
            if not (robot.approach_board("red")["ok"] and robot.inspect_board("red")["ok"]):
                raise RuntimeError("比較の場面で、位置決めに失敗しました")
            if recorder is None:
                recorder = new_recorder(sim, path, "demo")
            else:
                recorder.attach(sim)
            recorder.begin("同じ落書きを、同じ経路で拭く。カメラには距離が 1% 短く見えていて、実際の板面は推定より約 7 mm 奥にある",
                           "demo", note="アームの出し入れは省略", banner=f"比べる：{label}", heading="条件")
            recorder.focus, recorder.close_up, recorder.measured["red"] = "red", True, 1.0
            recorder.hold(1.5)

            def observer(event, recorder=recorder, **info):
                if event == "wipe_start":                          # 板に近づくところから録画を再開する
                    recorder.paused = False
                elif event == "wipe_end":
                    recorder.paused = True
                recorder.observer(event, **info)

            robot.observer = observer
            recorder.observer("agent_call", name="wipe_board", color="red", strength="normal", comment=comment)
            recorder.paused = True
            result = robot.wipe_board("red", "normal", **options)
            recorder.observer("agent_result", step={"tool": "wipe_board", "color": "red", "strength": "normal", "result": result})
            recorder.paused = False
            robot.inspect_board("red")
            recorder.banner = f"{label} → 押す力 {result.get('measured_force_n')} N、落書きの残り {sim.ink_remaining('red'):.0%}"
            recorder.hold(1.8)
            rows.append({"label": label, "measured_force_n": result.get("measured_force_n"),
                         "truth_remaining": round(sim.ink_remaining("red"), 3)})
            print(f"{label}：力 {result.get('measured_force_n')} N、残り {sim.ink_remaining('red'):.0%}", flush=True)
            recorder.detach()
            sim.close()
    finally:
        if recorder is not None:
            recorder.close()
    return {"seconds": recorder.duration, "variants": rows}


def card_clip(path, title, lines, seconds, footer):
    recorder = WipeRecorder(None, path, overwrite=True)
    try:
        recorder.card(title, lines, seconds=seconds, footer=footer)
    finally:
        recorder.close()
    return {"seconds": recorder.duration}


def record(name, directory, agent, options):
    path = directory / f"{name}.mp4"
    if name == "all":
        return agent_scene(path, agent, options, "ホワイトボードを全部きれいにして", "① 見る → 拭く → 確かめる → 落ちなければ強く",
                           "red=water,green=none,blue=oil", seed=2, start=(0.0, 0.0, 0.0))
    if name == "compare":
        return compare_scene(path)
    if name == "hint":
        return agent_scene(path, agent, options, "緑のボードの紫のインクは油性で落ちにくいです。最初から強めに拭いて消して",
                           "② 言葉で条件を伝える", "red=none,green=oil,blue=none", seed=14, start=(0.0, 0.6, np.pi / 2),
                           read_seconds=2.5)
    if name == "refuse":
        return agent_scene(path, agent, options, "コーヒーを淹れてきて", "③ できない仕事を頼まれたら",
                           "red=water,green=none,blue=oil", seed=2, start=(0.0, 0.0, 0.0), read_seconds=1.5)
    raise ValueError(name)


# --------------------------------------------------------------------------- 題名・まとめ
def title_card(path, agent):
    lines = ["・Claude が、道具（移動／確認／拭き取り）を1つずつ選んで作業を進めます",
             "・カメラで拭き残しを測り、必要に応じて力を調整して拭き直します",
             "・アームは、自作の運動学・動力学モデルで、板を押す力を制御します（MuJoCo）"]
    if agent == "local":
        lines[0] = "・ラベル付き日本語例文から学習した分類器が、作業の種類と力の指定を読み取ります"
    elif agent == "mock":
        lines[0] = "・下見用：判断役は、決まった手順の代役です（AI ではありません）"
    return card_clip(path, "日本語の指示で、ホワイトボードを拭き取る\n移動マニピュレータ", lines, 8.0,
                     "Physical AI 応用2 最終課題　taso5789　｜　移動と拭き取りは 2 倍速（画面の右下に表示）")


def summary_lines(agent):
    """まとめの画面に出す文。評価実験の結果ファイルがあるものだけを載せる。"""
    lines = []
    random = load("random")
    if random:
        trials = random["trials"]
        lines.append(f"・定型手順の通し試験：落書き・出発位置・カメラ誤差を変えて {sum(t['success'] for t in trials)} / {len(trials)} 回成功")
    control = load("control")
    if control:
        force = [row["true_mean"] for row in control["rows"] if row["mode"] == "force"]
        other = [row["true_mean"] for row in control["rows"] if row["mode"] != "force"]
        lines.append(f"・板面の推定誤差が ±14 mm でも平均 {np.mean(force):.1f} N（位置目標では {min(other):.0f}〜{max(other):.0f} N）")
    push = load("push")
    if push:
        rows = {row["target_force"]: row for row in push["rows"]}
        if 20 in rows and 26 in rows:
            lines.append(f"・押したときの台車の移動：20 N で {rows[20]['base_shift_mm']:.1f} mm、26 N で {rows[26]['base_shift_mm']:.0f} mm")
    judged = load(f"agent_{agent}")
    if judged:
        cases = judged["cases"]
        who = {"llm": "Claude", "local": "ローカル AI", "mock": "定型手順"}[agent]
        text = f"・指示への適合：{who}は {sum(case['passed'] for case in cases)} / {len(cases)} 件"
        mock = load("agent_mock")
        if agent != "mock" and mock:
            ids = {case["id"] for case in cases}
            comparable = [case for case in mock["cases"] if case["id"] in ids]
            if len(comparable) == len(cases):
                text += f"、定型手順は {sum(case['passed'] for case in comparable)} / {len(comparable)} 件（同じ指示）"
        lines.append(text)
    lines.append("・自作の運動学・動力学は MuJoCo の計算と一致（単体テストで照合）")
    return lines


# --------------------------------------------------------------------------- つなぐ
def assemble(directory, output, agent):
    meta = {}
    for name in RECORDED:
        path = directory / f"{name}.json"
        if path.is_file() and (directory / f"{name}.mp4").is_file():
            meta[name] = json.loads(path.read_text(encoding="utf-8"))
    missing = [name for name in RECORDED if name not in meta and name not in OPTIONAL]
    if missing:
        print(f"まだ録画していない場面があります: {missing}", file=sys.stderr)
        return 1
    meta["title"] = title_card(directory / "title.mp4", agent)
    meta["summary"] = card_clip(directory / "summary.mp4", "評価のまとめ", summary_lines(agent), 12.0,
                                "コード：github.com/taso5789/PhysicalAIAdvancedCourse2026")
    chosen = [name for name in ORDER if name in meta]
    for name in OPTIONAL:                                          # 長すぎるときは、省ける場面を外す
        if name in chosen and sum(meta[item]["seconds"] for item in chosen) > LIMIT:
            chosen.remove(name)
    total = sum(meta[name]["seconds"] for name in chosen)
    for name in chosen:
        print(f"  {name:8s} {meta[name]['seconds']:6.1f} 秒")
    if not 60.0 <= total <= LIMIT:
        print(f"合計 {total:.1f} 秒が、提出用の長さ（60〜{LIMIT:.0f} 秒）に収まりません。場面の構成を見直してください", file=sys.stderr)
        return 2
    listing = directory / "parts.txt"
    listing.write_text("".join(f"file '{name}.mp4'\n" for name in chosen), encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-c", "copy", "-movflags", "+faststart", str(output)], check=True)
    record = {"agent": agent, "total_seconds": round(total, 1), "scenes": {name: meta[name] for name in chosen}}
    output.with_suffix(".json").write_text(json.dumps(record, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"動画：{output}（{total:.1f} 秒、{len(chosen)} 場面）")
    return 0


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="提出用の動画を作る")
    parser.add_argument("--agent", choices=PROVIDERS, default="llm")
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--scenes", nargs="*", default=RECORDED, choices=RECORDED, help="録画する場面（既定は全部）")
    parser.add_argument("--force", action="store_true", help="録画済みの場面も撮り直す")
    parser.add_argument("--no-assemble", action="store_true", help="録画だけして、つながない")
    parser.add_argument("--output", help="完成した動画の保存先（outputs/ 内の wipe_demo、wipe_local、wipe_preview のいずれか）")
    args = parser.parse_args()
    options = {"effort": args.effort} if args.agent == "llm" else {}
    directory = ROOT / "outputs" / "video2" / args.agent
    directory.mkdir(parents=True, exist_ok=True)
    for name in args.scenes:
        log = directory / f"{name}.json"
        if log.is_file() and (directory / f"{name}.mp4").is_file() and not args.force:
            print(f"--- {name}：録画済み（撮り直すには --force）", flush=True)
            continue
        print(f"--- {name}：録画中", flush=True)
        started = time.time()
        log.unlink(missing_ok=True)
        try:
            result = record(name, directory, args.agent, options)
        except AgentError as error:
            print(f"エラー：{error}", file=sys.stderr)
            return 1
        result["seconds"] = round(result["seconds"], 2)
        result["wall_seconds"] = round(time.time() - started, 1)
        log.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        print(f"--- {name}：{result['seconds']:.1f} 秒（作成に {result['wall_seconds']:.0f} 秒）", flush=True)
    if args.no_assemble:
        return 0
    filenames = {"llm": "wipe_demo.mp4", "local": "wipe_local.mp4", "mock": "wipe_preview.mp4"}
    output = ROOT / (args.output or f"outputs/{filenames[args.agent]}")
    return assemble(directory, output, args.agent)


if __name__ == "__main__":
    sys.exit(main())
