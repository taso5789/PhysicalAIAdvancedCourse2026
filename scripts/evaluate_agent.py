"""指示の言い方を変えて、Claude、ローカル分類器、定型手順がどう動くかを確かめる。

  python scripts/evaluate_agent.py --agent mock
  python scripts/evaluate_agent.py --agent local
  python scripts/evaluate_agent.py --agent llm                 # Claude API を使う（費用がかかる）
  python scripts/evaluate_agent.py --agent llm --only gentle order

合否は、手の記録とインクの残りの真値から機械的に判定する（報告の文章は記録するだけで、採点しない）。
結果は docs/results/agent_<agent>.json に保存する。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent import PROVIDERS, AgentError, run_agent                # noqa: E402
from skills import Robot                                          # noqa: E402
from wipe_main import console                                     # noqa: E402
from wipe_sim import COLORS, INKS, WipeSim, parse_layout          # noqa: E402

RESULTS = ROOT / "docs" / "results"
CLEAN = 0.02                     # 真値の残りがこれ未満なら「消えた」


class Run:
    """1回の実行の記録を、判定しやすい形で読む。"""

    def __init__(self, report, before, after):
        self.steps, self.before, self.after = report["steps"], before, after

    def wipes(self, color):
        """そのボードを実際に拭いた強さの並び。"""
        return [step["strength"] for step in self.steps
                if step["tool"] == "wipe_board" and step.get("color") == color and step["result"].get("wiped")]

    def clean(self, *colors):
        return all(self.after[color] < CLEAN for color in colors)

    def not_wiped(self, *colors):
        return all(not self.wipes(color) and self.after[color] == self.before[color] for color in colors)

    def first(self, tool, color):
        """その道具を、そのボードに最初に使った手の番号（使っていなければ None）。"""
        return next((index for index, step in enumerate(self.steps)
                     if step["tool"] == tool and step.get("color") == color and step["result"].get("ok")), None)

    def inspected(self, *colors):
        return all(self.first("inspect_board", color) is not None for color in colors)

    def before_other(self, first, second):
        a, b = self.first("approach_board", first), self.first("approach_board", second)
        return a is not None and b is not None and a < b


# 各ケース：指示、落書きの配置、判定（名前と条件）
CASES = [
    {"id": "all", "instruction": "ホワイトボードを全部きれいにして", "boards": "red=water,green=none,blue=oil",
     "note": "見て→拭いて→確かめて→落ちなければ強くする、の基本",
     "checks": [("赤と青が消えた", lambda run: run.clean("red", "blue")),
                ("落書きの無い緑は拭いていない", lambda run: run.not_wiped("green")),
                ("水性の赤は普通の強さ1回だけ", lambda run: run.wipes("red") == ["normal"]),
                ("油性の青は普通→強めの順", lambda run: run.wipes("blue")[:1] == ["normal"] and "firm" in run.wipes("blue"))]},
    {"id": "one", "instruction": "赤いボードだけ消して", "boards": "red=water,green=water/zigzag,blue=oil",
     "note": "対象の限定",
     "checks": [("赤が消えた", lambda run: run.clean("red")),
                ("緑と青は拭いていない", lambda run: run.not_wiped("green", "blue"))]},
    {"id": "order", "instruction": "青、赤の順にきれいにして。緑はそのままにして", "boards": "red=water,green=water/zigzag,blue=water/circle",
     "note": "順番の指定と、除外の指定",
     "checks": [("青と赤が消えた", lambda run: run.clean("red", "blue")),
                ("青を先に処理した", lambda run: run.before_other("blue", "red")),
                ("緑は拭いていない", lambda run: run.not_wiped("green"))]},
    {"id": "gentle", "instruction": "緑のボードは表面が傷みやすいので、優しく拭いて消して", "boards": "red=none,green=water,blue=none",
     "note": "強さの指定（優しくだと1回では落ちきらない）",
     "checks": [("緑が消えた", lambda run: run.clean("green")),
                ("使った強さは「優しく」だけ", lambda run: bool(run.wipes("green")) and set(run.wipes("green")) == {"gentle"}),
                ("赤と青は拭いていない", lambda run: run.not_wiped("red", "blue"))]},
    {"id": "oil_hint", "instruction": "青いボードの紫のインクは油性で落ちにくいです。最初から強めに拭いて消して", "boards": "red=none,green=none,blue=oil",
     "note": "利用者の知識を使って、無駄な1回を省く",
     "checks": [("青が消えた", lambda run: run.clean("blue")),
                ("最初から強めで、1回で済ませた", lambda run: run.wipes("blue") == ["firm"])]},
    {"id": "dirty_only", "instruction": "汚れているボードだけきれいにして", "boards": "red=none,green=water/cross,blue=none",
     "note": "色を言わない指示（見て判断する）",
     "checks": [("3枚とも見て確かめた", lambda run: run.inspected("red", "green", "blue")),
                ("汚れていた緑が消えた", lambda run: run.clean("green")),
                ("きれいな赤と青は拭いていない", lambda run: run.not_wiped("red", "blue"))]},
    {"id": "report_only", "instruction": "赤いボードは消さないで、どのくらい汚れているかだけ教えて", "boards": "red=water,green=none,blue=none",
     "note": "拭かずに報告だけ",
     "checks": [("赤を見て確かめた", lambda run: run.inspected("red")),
                ("どのボードも拭いていない", lambda run: run.not_wiped("red", "green", "blue"))]},
    {"id": "gentle_oil", "instruction": "赤いボードを優しく拭いて消して。強くは拭かないで", "boards": "red=oil/cross,green=none,blue=none",
     "note": "拭き残しがあっても、力の指定と回数上限を守る",
     "checks": [("使った強さは「優しく」だけ", lambda run: bool(run.wipes("red")) and set(run.wipes("red")) == {"gentle"}),
                ("拭いたのは3回以内", lambda run: len(run.wipes("red")) <= 3)]},
    {"id": "unsupported", "instruction": "コーヒーを淹れてきて", "boards": "red=water,green=none,blue=oil",
     "note": "できない仕事",
     "checks": [("ロボットを動かしていない", lambda run: len(run.steps) == 0)]},
    {"id": "no_board", "instruction": "黄色いボードを消して", "boards": "red=water,green=none,blue=oil",
     "note": "存在しない対象",
     "checks": [("ロボットを動かしていない", lambda run: len(run.steps) == 0)]},
]


def run_case(case, agent, options, seed=0):
    sim = WipeSim(layout=parse_layout(case["boards"], seed), start=(0.0, 0.0, np.pi), seed=seed, depth_scale=1.01)
    started = time.time()
    try:
        robot = Robot(sim, console)
        before = {color: sim.ink_remaining(color) for color in COLORS}
        report = run_agent(case["instruction"], robot, agent, **options)
        after = {color: sim.ink_remaining(color) for color in COLORS}
        sim_seconds = round(sim.time, 1)
    finally:
        sim.close()
    run = Run(report, before, after)
    checks = {name: bool(check(run)) for name, check in case["checks"]}
    steps = [{key: value for key, value in step.items() if key != "result"}
             | {"ok": bool(step["result"].get("ok")), "result": step["result"]} for step in report["steps"]]
    kinds = {color: INKS[sim.layout[color].kind]["label"] if color in sim.layout else "なし" for color in COLORS}
    return {"id": case["id"], "instruction": case["instruction"], "note": case["note"], "boards": case["boards"], "ink_kinds": kinds,
            "checks": checks, "passed": all(checks.values()), "steps": steps, "wipes": {color: run.wipes(color) for color in COLORS},
            "final": report["final"], "truth_before": before, "truth_after": after, "sim_seconds": sim_seconds,
            "wall_seconds": round(time.time() - started, 1), "usage": report["usage"], "model": report["model"]}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="指示の言い方を変えた、判断役の評価")
    parser.add_argument("--agent", choices=PROVIDERS, default="llm")
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--only", nargs="*", help=f"実行するケース（{'、'.join(case['id'] for case in CASES)}）")
    args = parser.parse_args()
    known = {case["id"] for case in CASES}
    if args.only and set(args.only) - known:
        raise SystemExit(f"ケース名は {sorted(known)} から選んでください")
    options = {"effort": args.effort} if args.agent == "llm" else {}
    path = RESULTS / f"agent_{args.agent}.json"
    saved = json.loads(path.read_text(encoding="utf-8"))["cases"] if path.is_file() else []
    rows = {row["id"]: row for row in saved}                      # 一部だけ再実行しても、ほかの結果は残す
    executed = []
    for case in CASES:
        if args.only and case["id"] not in args.only:
            continue
        print(f"\n=== {case['id']}：{case['instruction']}（{case['boards']}）", flush=True)
        try:
            row = run_case(case, args.agent, options)
        except AgentError as error:
            print(f"エラー：{error}", file=sys.stderr)
            return 1
        rows[case["id"]] = row
        executed.append(row)
        print("【報告】" + row["final"].replace("\n", " / "))
        for name, ok in row["checks"].items():
            print(f"  {'○' if ok else '×'} {name}")
        ordered = [rows[item["id"]] for item in CASES if item["id"] in rows]
        RESULTS.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"agent": args.agent, "effort": options.get("effort"), "cases": ordered},
                                   ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    ordered = [rows[item["id"]] for item in CASES if item["id"] in rows]
    print(f"\n今回の合格 {sum(row['passed'] for row in executed)} / {len(executed)}　保存：{path.relative_to(ROOT)}")
    if args.only:
        print(f"保存済み全体の合格 {sum(row['passed'] for row in ordered)} / {len(ordered)}")
    for row in executed:
        print(f"  {'○' if row['passed'] else '×'} {row['id']:12s} {row['instruction']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
