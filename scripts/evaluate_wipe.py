"""応用編2の評価実験。数値は docs/results/*.json に保存する（図は scripts/plot_wipe.py が描く）。

  control  … 板面の法線方向を「力制御する／しない」で、カメラの距離誤差を変えて比べる
  strength … 押し付ける強さ × インクの種類で、拭いた回数ごとの残り
  push     … 押し付け力を上げていくと、どこで台車が押し負けるか
  contact  … パッドとボードの接触の設定を MuJoCo の既定に戻すと、どうなるか（開発中にぶつかった問題の再現）
  random   … 落書き・出発位置・カメラ誤差を乱数で変えた通し試験（判断は決まった手順の代役が行う）

使い方：
  python scripts/evaluate_wipe.py control strength push contact
  python scripts/evaluate_wipe.py random --trials 20
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import board_perception as bp                                    # noqa: E402
from agent import run_mock                                       # noqa: E402
from navigation import STANDOFF                                  # noqa: E402
from skills import STRENGTHS, Robot                              # noqa: E402
from wipe_sim import COLORS, INKS, BoardInk, WipeSim, make_shape   # noqa: E402

RESULTS = ROOT / "docs" / "results"
FRONT_OF_RED = (2.951 - STANDOFF, 0.0, 0.0)                      # 赤のボードの正面（拭き取り位置）


def save(name, data):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"保存：{path.relative_to(ROOT)}", flush=True)


def pose_error(sim, color):
    """真値：拭き取り位置の誤差（距離 [mm]、横ずれ [mm]、向き [deg]）。"""
    truth = bp.BoardEstimate(color, sim.board_in_robot(color), True, (0.0, 0.0), 0, 0.0)
    return (truth.distance - STANDOFF) * 1000, truth.lateral * 1000, float(np.degrees(truth.yaw_error))


def plane_error(sim, robot, color):
    """真値との比較：カメラで推定した板面のずれ。

    offset_mm は法線方向で、＋なら実際の板面が推定より手前にある。centre_mm は面内の中心のずれ、angle_deg は法線の角度。
    """
    estimate, truth = robot.estimates[color].pose, sim.board_in_robot(color)
    difference = truth[:3, 3] - estimate[:3, 3]
    normal = truth[:3, 2]
    in_plane = difference - (difference @ normal) * normal
    angle = np.degrees(np.arccos(np.clip(estimate[:3, 2] @ normal, -1.0, 1.0)))
    return {"offset_mm": float(difference @ normal * 1000), "centre_mm": float(np.linalg.norm(in_plane) * 1000),
            "angle_deg": float(angle)}


class ForceLog:
    """拭いている間の力を記録する。なぞっている区間（stroke）だけを統計に使う。"""

    def __init__(self, sim, every=5):
        self.sim, self.every, self.count = sim, every, 0
        self.stroke = []                 # 真値の押し付け力（なぞっている間、毎ステップ）
        self.series = []                 # (時刻, 力覚センサの値, 真値, 段階)
        sim.on_step.append(self)

    def __call__(self, sim):
        phase = getattr(sim.arm_controller, "phase", None)
        if phase is None:
            return
        true = sim.contact_now[0]
        if phase == "stroke":
            self.stroke.append(true)
        self.count += 1
        if self.count % self.every == 0 and phase != "done":
            self.series.append((round(sim.time, 3), round(float(-sim.tool_wrench()[0][2]), 2), round(float(true), 2), phase))

    def stats(self):
        force = np.array(self.stroke) if self.stroke else np.zeros(1)
        return {"true_mean": float(force.mean()), "true_std": float(force.std()), "true_min": float(force.min()),
                "true_max": float(force.max()), "contact_ratio": float((force > 0.5).mean())}

    def clear(self):
        self.stroke, self.series = [], []


class BaseLog:
    """なぞっている間に、台車が最初の位置からどれだけ動いたか（真値）。押し返す力で台車が動いたかを見る。"""

    def __init__(self, sim):
        self.start, self.shift, self.yaw = None, 0.0, 0.0
        sim.on_step.append(self)

    def __call__(self, sim):
        if getattr(sim.arm_controller, "phase", None) != "stroke":
            return
        pose = sim.robot_pose()
        if self.start is None:
            self.start = pose
        self.shift = max(self.shift, float(np.linalg.norm(pose[:2] - self.start[:2])))
        self.yaw = max(self.yaw, abs(float(pose[2] - self.start[2])))

    def stats(self):
        return {"base_shift_mm": self.shift * 1000, "base_yaw_deg": float(np.degrees(self.yaw))}


def red_board_sim(kind, scale, seed):
    """赤のボードだけに落書きを置き、その正面にロボットを置く。"""
    layout = {"red": BoardInk(kind, make_shape("scribble", np.random.default_rng(0)), "scribble")}
    sim = WipeSim(layout=layout, start=FRONT_OF_RED, seed=seed, depth_scale=scale)
    robot = Robot(sim)
    if not robot.approach_board("red")["ok"]:
        raise RuntimeError("位置決めに失敗しました")
    return sim, robot


# --------------------------------------------------------------------------- 実験1：力制御の有無
def experiment_control():
    """同じ経路を、(a) 法線方向を力制御、(b)(c) 位置の目標だけ（ばねの硬さ2通り）でなぞる。

    (b)(c) は、推定した板面から「目標の力 ÷ ばね定数」だけ奥を目標位置にする。推定が正しければ 8 N になる。
    """
    target = STRENGTHS["normal"]
    modes = {"force": {},
             "position_soft": {"force_control": False, "k_normal": 800.0, "press_depth": target / 800.0},
             "position_stiff": {"force_control": False, "k_normal": 3200.0, "d_normal": 120.0, "press_depth": target / 3200.0}}
    rows, series = [], {}
    for scale in (0.98, 0.99, 1.0, 1.01, 1.02):
        for mode, options in modes.items():
            sim, robot = red_board_sim("water", scale, seed=1)
            inspection = robot.inspect_board("red")
            plane = plane_error(sim, robot, "red")
            log, base = ForceLog(sim), BaseLog(sim)
            result = robot.wipe_board("red", "normal", **options)
            row = {"depth_scale": scale, "mode": mode, **plane, **log.stats(), "ok": bool(result["ok"]),
                   "sensor_mean": result.get("measured_force_n"), "surface_offset_mm": result.get("surface_offset_mm"),
                   "ink_before_cm2": inspection["ink_area_cm2"], "remaining": sim.ink_remaining("red"), **base.stats()}
            rows.append(row)
            if scale == 1.01 and mode != "position_stiff":
                series[mode] = log.series
            print(f"scale {scale:.2f} {mode:15s} 板面誤差 {plane['offset_mm']:+5.1f} mm  力 {row['true_mean']:5.2f}±{row['true_std']:.2f} N"
                  f"  接触 {row['contact_ratio']:.0%}  残り {row['remaining']:.0%}"
                  f"  台車 {row['base_shift_mm']:.1f} mm・{row['base_yaw_deg']:.2f}°", flush=True)
            sim.close()
    save("control", {"target_force": target, "modes": {name: options for name, options in modes.items()},
                     "rows": rows, "series_scale_1.01": series})


# --------------------------------------------------------------------------- 実験2：強さ × インク
def experiment_strength(passes=3):
    rows = []
    for kind in INKS:
        for strength in STRENGTHS:
            sim, robot = red_board_sim(kind, 1.01, seed=2)
            first = robot.inspect_board("red")
            truth, measured, forces = [sim.ink_remaining("red")], [first["remaining_ratio"]], []
            log = ForceLog(sim)
            for _ in range(passes):
                log.clear()
                result = robot.wipe_board("red", strength)
                if result.get("wiped"):
                    forces.append(log.stats()["true_mean"])
                after = robot.inspect_board("red")
                truth.append(sim.ink_remaining("red"))
                measured.append(after["remaining_ratio"])
            rows.append({"ink": kind, "strength": strength, "target_force": STRENGTHS[strength], "truth": truth,
                         "measured": measured, "true_force": forces})
            print(f"{INKS[kind]['label']} {strength:7s} 真値 {['%.2f' % v for v in truth]}  計測 {['%.2f' % v for v in measured]}", flush=True)
            sim.close()
    save("strength", {"passes": passes, "rows": rows,
                      "inks": {kind: {"k": ink["k"], "p0": ink["p0"], "label": ink["label"]} for kind, ink in INKS.items()}})


# --------------------------------------------------------------------------- 実験3：押し付け力の上限
def experiment_push():
    """力制御のまま、目標の力だけを上げていく。アームは力を出せても、床に固定されていない台車が先に押し負ける。"""
    rows = []
    for force in (4.0, 8.0, 14.0, 20.0, 26.0, 32.0, 40.0):
        sim, robot = red_board_sim("water", 1.01, seed=3)
        robot.inspect_board("red")
        log, base = ForceLog(sim), BaseLog(sim)
        result = robot.wipe_board("red", "normal", force=force)
        row = {"target_force": force, **log.stats(), "ok": bool(result["ok"]), "remaining": sim.ink_remaining("red"),
               **base.stats(), "saturated": bool(np.any(np.abs(sim.tau) >= sim.torque_limit - 1e-9))}
        rows.append(row)
        print(f"目標 {force:4.0f} N  力 {row['true_mean']:5.2f}±{row['true_std']:.2f} N  台車の移動 {row['base_shift_mm']:6.1f} mm"
              f"  回転 {row['base_yaw_deg']:5.2f}°  残り {row['remaining']:.0%}  ok {row['ok']}", flush=True)
        sim.close()
    save("push", {"rows": rows})


# --------------------------------------------------------------------------- 実験4：接触モデルの設定
def experiment_contact():
    """パッドとボードの接触の設定（摩擦方向の時定数 solreffriction）が、拭き取りにどう効くか。

    assets/wipe_room.xml では、この接触だけ時定数を長くしてある。MuJoCo の既定に戻すと、滑っている間に
    パッドが板面で跳ねる。制御器・経路・目標の力（8 N）は同じ。
    """
    rows, series = [], {}
    for setting in ("default", "tuned"):
        sim, robot = red_board_sim("water", 1.01, seed=4)
        if setting == "default":
            sim.model.pair_solreffriction[:] = 0.0           # 0 は「法線方向と同じ時定数を使う」（MuJoCo の既定）
        robot.inspect_board("red")
        log = ForceLog(sim)
        result = robot.wipe_board("red", "normal")
        sensor = np.array([row[1] for row in log.series if row[3] == "stroke"])
        row = {"setting": setting, "solreffriction": sim.model.pair_solreffriction[0].tolist(), **log.stats(),
               "sensor_mean": float(sensor.mean()), "sensor_std": float(sensor.std()), "ok": bool(result["ok"]),
               "remaining": sim.ink_remaining("red")}
        rows.append(row)
        series[setting] = log.series
        print(f"{setting:8s} 力 {row['true_mean']:5.2f}±{row['true_std']:5.2f} N（最大 {row['true_max']:.1f} N）  接触 {row['contact_ratio']:.0%}"
              f"  センサ {row['sensor_mean']:.2f}±{row['sensor_std']:.2f} N  残り {row['remaining']:.0%}", flush=True)
        sim.close()
    save("contact", {"target_force": STRENGTHS["normal"], "rows": rows, "series": series})


# --------------------------------------------------------------------------- 実験5：乱数配置での通し試験
def random_layout(rng):
    layout = {}
    for color in COLORS:
        kind = rng.choice(["none", "water", "oil"], p=[0.2, 0.45, 0.35])
        if kind == "none":
            continue
        shape = str(rng.choice(["scribble", "cross", "circle", "zigzag"]))
        centre = (float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-0.06, 0.06)))
        size = float(rng.uniform(0.07, 0.12))
        layout[color] = BoardInk(str(kind), make_shape(shape, rng, centre, size), shape)
    return layout


def experiment_random(trials):
    rows = []
    for trial in range(trials):
        rng = np.random.default_rng(1000 + trial)
        layout = random_layout(rng)
        start = (float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-np.pi, np.pi)))
        scale = float(rng.uniform(0.985, 1.015))
        sim = WipeSim(layout=layout, start=start, seed=1000 + trial, depth_scale=scale)
        approaches = []

        def observer(event, **info):
            if event == "agent_result" and info["step"]["tool"] == "approach_board" and info["step"]["result"]["ok"]:
                color = info["step"]["color"]
                distance, lateral, yaw = pose_error(sim, color)
                approaches.append({"color": color, "distance_mm": distance, "lateral_mm": lateral, "yaw_deg": yaw,
                                   **plane_error(sim, robot, color)})

        robot = Robot(sim, observer)
        started = time.time()
        report = run_mock("ホワイトボードを全部きれいにして", robot)
        remaining = {color: sim.ink_remaining(color) for color in COLORS}
        errors = [step["result"].get("error") for step in report["steps"] if not step["result"].get("ok")]
        row = {"trial": trial, "start": start, "depth_scale": scale,
               "layout": {color: {"ink": ink.kind, "shape": ink.shape, "cells": int(len(ink.cells))} for color, ink in layout.items()},
               "remaining": remaining, "success": bool(max(remaining.values()) < 0.02 and not errors), "errors": errors,
               "boards": report["boards"], "approaches": approaches,
               "wipes": [{key: wipe[key] for key in ("color", "strength", "target_force", "contact_offset", "force_mean", "force_std", "path_m", "seconds")}
                         for wipe in robot.wipes],
               "sim_seconds": round(sim.time, 1), "wall_seconds": round(time.time() - started, 1)}
        rows.append(row)
        print(f"試行 {trial:2d}  成功 {row['success']}  残り最大 {max(remaining.values()):.1%}  拭いた回数 {len(robot.wipes)}"
              f"  {row['sim_seconds']:.0f} s（実行 {row['wall_seconds']:.0f} s）  エラー {errors}", flush=True)
        sim.close()
        save("random", {"trials": rows})                 # 途中で止めても、そこまでの結果が残る
    print(f"成功 {sum(row['success'] for row in rows)} / {len(rows)}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="拭き取りの評価実験")
    parser.add_argument("experiments", nargs="+", choices=["control", "strength", "push", "contact", "random"])
    parser.add_argument("--trials", type=int, default=20, help="random の試行回数")
    args = parser.parse_args()
    for name in args.experiments:
        print(f"=== {name} ===", flush=True)
        if name == "control":
            experiment_control()
        elif name == "strength":
            experiment_strength()
        elif name == "push":
            experiment_push()
        elif name == "contact":
            experiment_contact()
        else:
            experiment_random(args.trials)


if __name__ == "__main__":
    main()
