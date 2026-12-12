"""日本語の指示で、ホワイトボードの落書きを拭き取らせる（応用編2 最終課題の実行入口）。

例：
  python src/wipe_main.py "ホワイトボードを全部きれいにして"
  python src/wipe_main.py "青いボードを消して" --agent mock --record outputs/blue.mp4
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from agent import PROVIDERS, AgentError, run_agent
from skills import Robot
from wipe_recording import WipeRecorder, result_text, step_label
from wipe_sim import COLORS, INKS, WipeSim, parse_layout

DEFAULT_BOARDS = "red=water,green=none,blue=oil"


def console(event, **info):
    """進み具合を端末に出す。"""
    if event == "agent_call":
        print(f"▶ {step_label(info['name'], info['color'], info['strength'])}  {info['comment']}", flush=True)
    elif event == "agent_result":
        print(f"   → {result_text(info['step'])}", flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="日本語の指示で、ホワイトボードの落書きを拭き取る")
    parser.add_argument("instruction", help="ロボットへの指示（日本語）")
    parser.add_argument("--agent", choices=PROVIDERS, default="llm",
                        help="llm＝Claude / local＝学習した日本語指示の分類器 / mock＝定型手順の比較用")
    parser.add_argument("--boards", default=DEFAULT_BOARDS,
                        help="落書きの配置。色=インク（water / oil / none）[/形（scribble / cross / circle / zigzag）]")
    parser.add_argument("--seed", type=int, default=0, help="落書きの形とセンサ雑音の乱数の種")
    parser.add_argument("--start", default="0,0,180", help="ロボットの初期位置と向き x,y,角度[deg]")
    parser.add_argument("--depth-scale", type=float, default=1.01, help="距離画像の倍率誤差（1.01＝1%% 遠く見える）")
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"],
                        help="LLM がどれだけ深く考えるか")
    parser.add_argument("--record", help="録画の保存先（.mp4）")
    parser.add_argument("--log", help="記録の保存先（.json）")
    args = parser.parse_args()

    x, y, yaw = (float(value) for value in args.start.split(","))
    sim = WipeSim(layout=parse_layout(args.boards, args.seed), start=(x, y, np.radians(yaw)), seed=args.seed,
                  depth_scale=args.depth_scale)
    recorder = WipeRecorder(sim, args.record, args.instruction, args.agent) if args.record else None

    def observer(event, **info):
        console(event, **info)
        if recorder is not None:
            recorder.observer(event, **info)

    started = time.time()
    try:
        robot = Robot(sim, observer)
        options = {"effort": args.effort} if args.agent == "llm" else {}
        report = run_agent(args.instruction, robot, args.agent, **options)
    except (AgentError, ValueError) as error:
        print(f"エラー：{error}", file=sys.stderr)
        return 1
    finally:
        if recorder is not None:
            recorder.close()
        sim.close()

    print("\n【報告】\n" + report["final"])
    truth = {color: round(sim.ink_remaining(color), 3) for color in COLORS}
    kinds = {color: INKS[sim.layout[color].kind]["label"] if color in sim.layout else "なし" for color in COLORS}
    print("\n【真値】落書きの残り：" + "、".join(f"{color}（{kinds[color]}）{truth[color]:.0%}" for color in COLORS))
    print(f"シミュレーション内の時間 {sim.time:.0f} 秒、実行にかかった時間 {time.time() - started:.0f} 秒")
    if report["usage"]:
        usage = report["usage"]
        print(f"LLM：{report['model']}、呼び出し {usage['api_calls']} 回、入力 {usage['input_tokens']}"
              f"（キャッシュ読み出し {usage['cache_read_input_tokens']}）、出力 {usage['output_tokens']} トークン")
    if recorder is not None:
        print(f"録画：{args.record}（{recorder.duration:.0f} 秒）")
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        record = {**report, "truth_remaining": truth, "ink_kinds": kinds, "boards_spec": args.boards, "seed": args.seed,
                  "start": args.start, "depth_scale": args.depth_scale, "sim_seconds": round(sim.time, 1)}
        Path(args.log).write_text(json.dumps(record, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
        print(f"記録：{args.log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
