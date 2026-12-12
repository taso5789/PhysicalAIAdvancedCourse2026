"""エージェント（src/agent.py）の手順を、シミュレータも API も使わずに確かめる。"""
import base64
import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import agent  # noqa: E402
from skills import STRENGTHS  # noqa: E402

# 1回拭いたときに落ちる量（インクの種類 × 強さ）。油性は普通の力ではほとんど落ちない
REMOVAL = {"water": {"gentle": 0.5, "normal": 1.0, "firm": 1.0}, "oil": {"gentle": 0.0, "normal": 0.3, "firm": 1.0}}


class FakeRobot:
    """スキルの代役。inks に無い色のボードは、最初からきれい。"""

    def __init__(self, inks):
        self.sim = SimpleNamespace(time=0.0)
        self.events = []
        self.inks, self.amount = inks, {color: 1.0 for color in inks}
        self.at_board = None

    def observer(self, event, **info):
        self.events.append(event)

    def approach_board(self, color):
        self.at_board = color
        self.sim.time += 20.0
        return {"ok": True, "distance_m": 0.58, "lateral_m": 0.0, "yaw_deg": 0.0}

    def inspect_board(self, color):
        if self.at_board != color:
            return {"ok": False, "error": "正面にいません"}
        amount = self.amount.get(color, 0.0)
        return {"ok": True, "ink_area_cm2": round(300.0 * amount, 1), "remaining_ratio": round(amount, 3),
                "clean": amount < 0.02, "image": np.full((36, 64, 3), 200, dtype=np.uint8)}

    def wipe_board(self, color, strength="normal"):
        if self.at_board != color:
            return {"ok": False, "error": "正面にいません"}
        if self.amount.get(color, 0.0) < 0.02:
            return {"ok": True, "wiped": False}
        self.amount[color] = max(0.0, self.amount[color] - REMOVAL[self.inks[color]][strength])
        self.sim.time += 30.0
        return {"ok": True, "wiped": True, "strength": strength, "target_force_n": STRENGTHS[strength],
                "measured_force_n": STRENGTHS[strength], "path_m": 2.0, "seconds": 30.0}


# ---- API の応答の代役
def tool_use(identifier, name, **arguments):
    return SimpleNamespace(type="tool_use", id=identifier, name=name, input={"comment": "テスト", **arguments})


def text(value):
    return SimpleNamespace(type="text", text=value)


def thinking():
    return SimpleNamespace(type="thinking", thinking="", signature="sig")


def reply(*blocks, stop_reason="tool_use"):
    usage = SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=40, cache_creation_input_tokens=10)
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason, usage=usage)


class FakeClient:
    """決めておいた応答を順に返し、受け取ったリクエストを覚えておく。"""

    def __init__(self, replies):
        self.replies, self.requests = list(replies), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


class MockAgentTests(unittest.TestCase):
    def test_escalates_only_where_normal_is_not_enough(self):
        robot = FakeRobot({"red": "water", "blue": "oil"})
        report = agent.run_agent("ホワイトボードを全部きれいにして", robot, "mock")
        self.assertEqual(report["boards"]["red"]["wipes"], ["normal"])
        self.assertEqual(report["boards"]["green"]["wipes"], [])          # 落書きが無いボードは拭かない
        self.assertEqual(report["boards"]["blue"]["wipes"], ["normal", "firm"])
        self.assertTrue(all(board["clean"] for board in report["boards"].values()))
        self.assertIn("agent_final", robot.events)

    def test_only_named_boards_in_the_order_given(self):
        robot = FakeRobot({"red": "water", "green": "water", "blue": "water"})
        report = agent.run_agent("青と赤のボードを消して", robot, "mock")
        self.assertEqual(list(report["boards"]), ["blue", "red"])
        self.assertEqual(robot.amount["green"], 1.0)

    def test_unreadable_instruction_does_not_move(self):
        robot = FakeRobot({"red": "water"})
        report = agent.run_agent("コーヒーを淹れてきて", robot, "mock")
        self.assertEqual(report["steps"], [])
        self.assertEqual(robot.sim.time, 0.0)

    def test_instruction_length_is_checked(self):
        with self.assertRaises(ValueError):
            agent.run_agent("  ", FakeRobot({}), "mock")
        with self.assertRaises(ValueError):
            agent.run_agent("あ" * 2001, FakeRobot({}), "mock")


class LocalAgentTests(unittest.TestCase):
    def test_adapts_force_after_measuring_ink_again(self):
        robot = FakeRobot({"red": "water", "blue": "oil"})
        report = agent.run_agent("三枚のボードのマーカー跡を取り除いて", robot, "local")
        self.assertEqual(report["boards"]["red"]["wipes"], ["normal"])
        self.assertEqual(report["boards"]["green"]["wipes"], [])
        self.assertEqual(report["boards"]["blue"]["wipes"], ["normal", "firm"])
        self.assertTrue(all(board["clean"] for board in report["boards"].values()))

    def test_keeps_force_and_scope_constraints(self):
        robot = FakeRobot({"red": "water", "blue": "water"})
        instruction = "青いボードの書き込みをそっと消して。赤いボードはそのまま"
        report = agent.run_agent(instruction, robot, "local")
        self.assertEqual(list(report["boards"]), ["blue"])
        self.assertEqual(report["boards"]["blue"]["wipes"], ["gentle", "gentle"])
        self.assertEqual(robot.amount["red"], 1.0)

    def test_inspection_leaves_ink_in_place(self):
        robot = FakeRobot({"blue": "water"})
        report = agent.run_agent("青いボードは消さずに、今の汚れを確認して", robot, "local")
        self.assertEqual([step["tool"] for step in report["steps"]], ["approach_board", "inspect_board"])
        self.assertEqual(robot.amount["blue"], 1.0)

    def test_unrecognized_targets_do_not_move_the_robot(self):
        for instruction in ("黄色いボードの汚れを消してください", "緑の机をピカピカにして"):
            with self.subTest(instruction=instruction):
                robot = FakeRobot({"green": "water"})
                report = agent.run_agent(instruction, robot, "local")
                self.assertEqual(report["steps"], [])
                self.assertEqual(robot.sim.time, 0.0)

    def test_abstains_when_prohibition_scope_is_unclear(self):
        for instruction in (
            "赤いボードの落書きを消さないようにして。",
            "赤いボードを拭かずに、その場にいて。",
            "ホワイトボードを全部きれいにして。青いボードの落書きは消さないで",
            "赤と緑のボードは消さないで。青だけを拭いて",
            "赤、緑のボードは消さないで。青だけを拭いて",
            "青いボード以外はきれいにして",
        ):
            with self.subTest(instruction=instruction):
                robot = FakeRobot({"red": "water", "green": "water", "blue": "water"})
                report = agent.run_agent(instruction, robot, "local")
                self.assertEqual(report["steps"], [])
                self.assertEqual(robot.sim.time, 0.0)

    def test_explicit_board_exclusion_keeps_that_board_untouched(self):
        for instruction, expected in (
            ("青いボードを消して。赤いボードには触らないで。", ["blue"]),
            ("赤を除いた全てのボードをきれいにして。", ["green", "blue"]),
            ("赤いボードは残して、青いボードだけ消して", ["blue"]),
        ):
            with self.subTest(instruction=instruction):
                robot = FakeRobot({"red": "water", "green": "water", "blue": "water"})
                report = agent.run_agent(instruction, robot, "local")
                self.assertEqual(list(report["boards"]), expected)
                self.assertEqual(robot.amount["red"], 1.0)

    def test_negated_strong_force_does_not_trigger_or_allow_escalation(self):
        for instruction in (
            "強めに拭かないで、青いボードは普通の力で拭いて。",
            "強い力は使わないで。青いボードを拭いて",
            "青いボードを強めではなく普通の力で拭いて",
        ):
            with self.subTest(instruction=instruction):
                robot = FakeRobot({"blue": "oil"})
                report = agent.run_agent(instruction, robot, "local")
                self.assertEqual(report["boards"]["blue"]["wipes"], ["normal"] * agent.MAX_WIPES)
                self.assertFalse(report["boards"]["blue"]["clean"])

    def test_mixed_operations_across_boards_abstain(self):
        for instruction in (
            "赤を拭いて、青は汚れを確認して",
            "赤いボードは見るだけ、青いボードは消して。",
            "赤いボードを消して、青いボードは眺めるだけにして",
        ):
            with self.subTest(instruction=instruction):
                robot = FakeRobot({"red": "water", "blue": "water"})
                report = agent.run_agent(instruction, robot, "local")
                self.assertEqual(report["steps"], [])
                self.assertEqual(robot.sim.time, 0.0)


class ToolSessionTests(unittest.TestCase):
    def test_wipe_count_is_limited_per_board(self):
        robot = FakeRobot({"red": "oil"})
        session = agent.ToolSession(robot)
        session.call("approach_board", {"comment": "", "color": "red"})
        for _ in range(agent.MAX_WIPES):
            result, _ = session.call("wipe_board", {"comment": "", "color": "red", "strength": "gentle"})
            self.assertTrue(result["ok"])
        result, _ = session.call("wipe_board", {"comment": "", "color": "red", "strength": "firm"})
        self.assertFalse(result["ok"])
        self.assertEqual(robot.amount["red"], 1.0)                         # 4回目は実行されていない

    def test_invalid_calls_are_returned_as_errors(self):
        session = agent.ToolSession(FakeRobot({}))
        for name, arguments in [("fly_away", {"color": "red"}), ("approach_board", {"color": "yellow"}),
                                ("wipe_board", {"color": "red", "strength": "extreme"}), ("approach_board", None)]:
            with self.subTest(name=name, arguments=arguments):
                result, image = session.call(name, arguments)
                self.assertFalse(result["ok"])
                self.assertIsNone(image)

    def test_total_number_of_calls_is_limited(self):
        robot = FakeRobot({})
        session = agent.ToolSession(robot)
        for _ in range(agent.MAX_STEPS):
            self.assertTrue(session.call("approach_board", {"comment": "", "color": "red"})[0]["ok"])
        result, _ = session.call("approach_board", {"comment": "", "color": "green"})
        self.assertFalse(result["ok"])
        self.assertEqual(robot.at_board, "red")

    def test_image_is_separated_from_the_record(self):
        session = agent.ToolSession(FakeRobot({"red": "water"}))
        session.call("approach_board", {"comment": "", "color": "red"})
        result, image = session.call("inspect_board", {"comment": "", "color": "red"})
        self.assertNotIn("image", result)
        self.assertEqual(image.shape, (36, 64, 3))
        json.dumps(session.steps)                                          # 記録は JSON にできる


class LlmLoopTests(unittest.TestCase):
    def run_script(self, replies, inks):
        robot, client = FakeRobot(inks), FakeClient(replies)
        return agent.run_llm("青いボードを消して", robot, client=client, model="claude-opus-5-5"), robot, client

    def test_feedback_loop_until_clean(self):
        first = reply(thinking(), tool_use("t1", "approach_board", color="blue"))
        report, robot, client = self.run_script([
            first,
            reply(tool_use("t2", "inspect_board", color="blue")),
            reply(tool_use("t3", "wipe_board", color="blue", strength="normal")),
            reply(tool_use("t4", "inspect_board", color="blue")),
            reply(tool_use("t5", "wipe_board", color="blue", strength="firm")),
            reply(tool_use("t6", "inspect_board", color="blue")),
            reply(text("青のボードはきれいになりました。"), stop_reason="end_turn"),
        ], {"blue": "oil"})
        self.assertEqual(report["final"], "青のボードはきれいになりました。")
        self.assertEqual(report["boards"]["blue"], {"wipes": ["normal", "firm"], "clean": True, "remaining": 0.0})
        self.assertEqual(report["usage"], {"api_calls": 7, "input_tokens": 700, "output_tokens": 140,
                                           "cache_read_input_tokens": 280, "cache_creation_input_tokens": 70})
        # リクエストの形：ツールは strict、強制指定はせず、同時に呼べるのは1つ。思考を止める指定は送らない
        request = client.requests[0]
        self.assertTrue(all(tool["strict"] and tool["input_schema"]["additionalProperties"] is False for tool in request["tools"]))
        self.assertEqual(request["tool_choice"], {"type": "auto", "disable_parallel_tool_use": True})
        self.assertNotIn("thinking", request)
        self.assertEqual(request["fallbacks"], "default")
        # 会話は追記だけで伸びる（前のリクエストの内容を書き換えない）。思考ブロックもそのまま返す
        for before, after in zip(client.requests[:-1], client.requests[1:]):
            self.assertEqual(after["messages"][:len(before["messages"])], before["messages"])
            self.assertEqual(after["system"], before["system"])
        self.assertIs(client.requests[1]["messages"][1]["content"][0], first.content[0])
        # 道具の結果は、呼び出しと同じ id で返す。カメラ画像は inspect_board のときだけ付く
        results = [message["content"][0] for message in client.requests[-1]["messages"] if message["role"] == "user"][1:]
        self.assertEqual([block["tool_use_id"] for block in results], ["t1", "t2", "t3", "t4", "t5", "t6"])
        self.assertEqual([len(block["content"]) for block in results], [1, 2, 1, 2, 1, 2])
        source = results[1]["content"][1]["source"]
        self.assertEqual(source["media_type"], "image/jpeg")
        self.assertEqual(Image.open(io.BytesIO(base64.standard_b64decode(source["data"]))).size, (64, 36))
        self.assertEqual(json.loads(results[1]["content"][0]["text"])["remaining_ratio"], 1.0)

    def test_tool_errors_go_back_to_the_model(self):
        report, robot, client = self.run_script([
            reply(tool_use("t1", "wipe_board", color="blue", strength="normal")),      # まだ正面にいない
            reply(text("できませんでした。"), stop_reason="end_turn"),
        ], {"blue": "water"})
        result = client.requests[1]["messages"][2]["content"][0]
        self.assertTrue(result["is_error"])
        self.assertEqual(robot.amount["blue"], 1.0)
        self.assertEqual(report["boards"], {})

    def test_no_tool_call_means_no_motion(self):
        report, robot, _ = self.run_script([reply(text("その作業はできません。"), stop_reason="end_turn")], {"blue": "water"})
        self.assertEqual(report["steps"], [])
        self.assertEqual(robot.sim.time, 0.0)

    def test_refusal_and_truncation_stop_the_run(self):
        for reason in ("refusal", "max_tokens"):
            with self.subTest(reason=reason), self.assertRaises(agent.AgentError):
                self.run_script([reply(stop_reason=reason)], {})

    def test_loop_is_bounded_even_if_the_model_never_stops(self):
        report, robot, client = self.run_script([reply(tool_use("t", "approach_board", color="red"))], {})
        self.assertEqual(len(client.requests), agent.MAX_STEPS + 2)
        self.assertEqual(len(report["steps"]), agent.MAX_STEPS + 2)
        self.assertEqual(sum(step["result"]["ok"] for step in report["steps"]), agent.MAX_STEPS)
        self.assertIn("上限", report["final"])

    def test_blocks_before_a_model_switch_are_not_sent_back(self):
        blocks = [thinking(), tool_use("old", "approach_board", color="red"), text("途中まで"),
                  SimpleNamespace(type="fallback"), thinking(), tool_use("new", "approach_board", color="blue")]
        echoed = agent._echo(blocks)
        self.assertEqual([block.type for block in echoed], ["text", "fallback", "thinking", "tool_use"])
        self.assertEqual(echoed[-1].id, "new")
        self.assertEqual(agent._echo(blocks[4:]), blocks[4:])               # 切り替えが無ければ、そのまま


if __name__ == "__main__":
    unittest.main()
