"""日本語の指示から、ロボットのスキルを1手ずつ選んで作業を進めるエージェント。

LLM（Claude）は「どのボードへ行くか・見るか・どの強さで拭くか・拭き直すか」を決め、スキルの結果
（数値と頭部カメラの画像）を見て次の手を決める。関節やモータの指令は skills.py より下の層が受け持つ。
LLM に任せるのは判断だけで、手数と拭く回数の上限はこのファイルのコードが守る。
"""
import base64
import io
import json
import os
import re
from pathlib import Path

from PIL import Image

from skills import STRENGTHS
from wipe_sim import COLORS

DEFAULT_MODEL = "claude-opus-5-5"
PROVIDERS = ("llm", "local", "mock")
LOCAL_MODEL = "japanese-char-ngram-v1"
# 安全分類器が応答を止めたとき、別のモデルで続ける指定（fallbacks）を受け付けるモデル
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2"}
MAX_STEPS = 24                   # 1つの指示で道具を呼べる回数
MAX_WIPES = 3                    # 1枚のボードを拭ける回数
JP = {"red": "赤", "green": "緑", "blue": "青"}

SYSTEM = f"""あなたは、ホワイトボードの落書きを消す移動ロボット（台車＋6軸アーム＋イレーザーパッド）に指示を出す係です。
部屋の壁には、赤・緑・青の枠のホワイトボードが1枚ずつ掛かっています。利用者の指示を読み、道具を1回に1つ呼んで作業を進めてください。

進め方
- 対象は利用者が指示したボードです。「全部」「すべて」なら3枚とも対象です。
- ボードの状態は見るまで分かりません。拭く前に inspect_board で確かめ、落書きが無ければ拭きません。
- 拭いたあとは inspect_board で落ちたかどうかを確かめます。残っていれば拭き直し、同じ強さで落ちにくいときは強さを上げます。
- 1枚のボードを拭けるのは {MAX_WIPES} 回まで、道具を呼べるのは全部で {MAX_STEPS} 回までです。
- 道具がエラーを返したら、内容を読んで対処します。
- この道具でできないこと（物を運ぶ、字を書く など）を頼まれたときや、どのボードか読み取れないときは、ロボットを動かさずに理由を伝えます。

終わったら、道具を呼ばずに、ボードごとの結果（消えたか、どの強さで何回拭いたか）を日本語で短く報告してください。"""

_COMMENT = {"type": "string", "description": "利用者に見せる一言（日本語、40字以内）。これから何をするか、なぜそうするか。"}
_COLOR = {"type": "string", "enum": COLORS, "description": "ボードの枠の色"}


def _tool(name, description, **extra):
    properties = {"comment": _COMMENT, "color": _COLOR, **extra}
    return {"name": name, "description": description, "strict": True,
            "input_schema": {"type": "object", "additionalProperties": False,
                             "properties": properties, "required": list(properties)}}


TOOLS = [
    _tool("approach_board",
          "指定した色の枠のホワイトボードを探し、拭ける位置（正面 約0.6 m）まで移動する。"
          "あるボードを調べたり拭いたりする前に、必ずそのボードに対して呼ぶ。"
          "返り値：ok、ボードまでの距離 distance_m、横ずれ lateral_m、向きのずれ yaw_deg。見つからなければ ok=false と error。"),
    _tool("inspect_board",
          "いま正面にいるボードを頭部カメラで撮り、落書きの量と範囲を測る。拭く前の確認と、拭いたあとに落ちたかの確認に使う。"
          "返り値：落書きの面積 ink_area_cm2、最初に測った量に対する残りの割合 remaining_ratio、"
          "きれいになったか clean、落書きの範囲 ink_bbox_m（ボード中心からの [左, 下, 右, 上]）。カメラ画像も付く。"),
    _tool("wipe_board",
          "いま正面にいるボードの落書きの範囲を、パッドを板面に押し付けて往復しながら拭く。"
          "strength は押し付ける力で、gentle=4 N、normal=8 N、firm=14 N。まず normal を使う。"
          "firm は板面とパッドを傷めやすいので、normal で拭いても落ちなかったときか、利用者が強く拭くよう求めたときに使う。"
          "gentle は、利用者が優しく拭くよう求めたときに使う。インクによっては normal では落ちきらない。"
          "返り値：力覚センサで測った押し付け力 measured_force_n など。落ちたかどうかは inspect_board で確かめる。",
          strength={"type": "string", "enum": list(STRENGTHS), "description": "押し付ける強さ"}),
]


class AgentError(RuntimeError):
    """エージェントを続けられないとき（API の失敗など）。"""


# --------------------------------------------------------------------------- 道具の実行
class ToolSession:
    """道具の呼び出しを検証して実行し、記録する。手数と拭く回数の上限はここで守る。"""

    def __init__(self, robot):
        self.robot = robot
        self.steps = []                  # 実行した手の記録
        self.wipes = {}                  # 色 -> 拭いた回数

    def call(self, name, args):
        """(結果の辞書, カメラ画像 または None) を返す。エラーも結果として返し、例外にはしない。"""
        result, image = self._run(name, args)
        step = {"tool": name, **{key: args[key] for key in ("color", "strength", "comment") if isinstance(args, dict) and key in args},
                "result": result, "sim_time": round(self.robot.sim.time, 1)}
        self.steps.append(step)
        self.robot.observer("agent_result", step=step)
        return result, image

    def _run(self, name, args):
        if len(self.steps) >= MAX_STEPS:
            return {"ok": False, "error": f"道具を呼べる回数（{MAX_STEPS} 回）を使い切りました。ここまでの結果を報告してください"}, None
        if name not in {tool["name"] for tool in TOOLS} or not isinstance(args, dict):
            return {"ok": False, "error": f"使えない道具です: {name}"}, None
        color, strength = args.get("color"), args.get("strength", "normal")
        if color not in COLORS:
            return {"ok": False, "error": f"color は {COLORS} のいずれかです"}, None
        if name == "wipe_board" and strength not in STRENGTHS:
            return {"ok": False, "error": f"strength は {list(STRENGTHS)} のいずれかです"}, None
        if name == "wipe_board" and self.wipes.get(color, 0) >= MAX_WIPES:
            return {"ok": False, "error": f"{color} のボードは既に {MAX_WIPES} 回拭きました。これ以上は拭けません"}, None
        self.robot.observer("agent_call", name=name, color=color, strength=strength if name == "wipe_board" else None,
                            comment=str(args.get("comment", "")))
        if name == "wipe_board":
            result = dict(self.robot.wipe_board(color, strength))
            if result.get("wiped"):
                self.wipes[color] = self.wipes.get(color, 0) + 1
        else:
            result = dict(getattr(self.robot, name)(color))
        return result, result.pop("image", None)


def summarize(steps):
    """手の記録から、ボードごとの結果をまとめる。{色: {"wipes": [強さ…], "clean": 真偽 or None, "remaining": 割合 or None}}"""
    boards = {}
    for step in steps:
        color, result = step.get("color"), step["result"]
        if color not in COLORS or not result.get("ok"):
            continue
        board = boards.setdefault(color, {"wipes": [], "clean": None, "remaining": None})
        if step["tool"] == "wipe_board" and result.get("wiped"):
            board["wipes"].append(result["strength"])
        elif step["tool"] == "inspect_board":
            board["clean"], board["remaining"] = result["clean"], result["remaining_ratio"]
    return boards


def _report(instruction, provider, model, session, final, usage=None):
    report = {"instruction": instruction, "provider": provider, "model": model, "steps": session.steps,
              "boards": summarize(session.steps), "final": final, "usage": usage or {}}
    session.robot.observer("agent_final", text=final, report=report)
    return report


# --------------------------------------------------------------------------- LLM（Claude）
def _encode(rgb):
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG", quality=85)
    return base64.standard_b64encode(buffer.getvalue()).decode("ascii")


def _echo(content):
    """応答を会話の履歴に戻す形にする。思考ブロックも含めて、原則そのまま返す。

    拒否のため途中で別モデルに切り替わった応答（fallback ブロックを含む）では、切り替え前の
    思考とツール呼び出しだけを除く。fallback ブロックの位置は変えない。
    """
    last = max((index for index, block in enumerate(content) if block.type == "fallback"), default=-1)
    return [block for index, block in enumerate(content)
            if index >= last or block.type not in ("thinking", "redacted_thinking", "tool_use")]


def make_client():
    """認証情報は、環境変数（.env の ANTHROPIC_API_KEY）か `ant auth login` の設定から SDK が読む。"""
    import anthropic
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    try:
        return anthropic.Anthropic(timeout=120.0, max_retries=2)
    except anthropic.AnthropicError:
        raise AgentError("API の認証情報がありません。.env に ANTHROPIC_API_KEY を設定してください") from None


def _create(client, request):
    """API を1回呼ぶ。失敗は種類ごとに、鍵やヘッダを含まない短い説明に直す。"""
    import anthropic

    try:
        return client.beta.messages.create(**request)
    except anthropic.AuthenticationError:
        raise AgentError("API キーが正しくありません（.env の ANTHROPIC_API_KEY を確認してください）") from None
    except anthropic.PermissionDeniedError:
        raise AgentError("この API キーでは、指定したモデルを使えません") from None
    except anthropic.NotFoundError:
        raise AgentError(f"モデル {request['model']} が見つかりません") from None
    except anthropic.RateLimitError:
        raise AgentError("API の利用制限に達しました。時間をおいて実行してください") from None
    except anthropic.BadRequestError as error:
        raise AgentError(f"API がリクエストを受け付けませんでした: {error.message}") from None
    except anthropic.APIStatusError as error:
        raise AgentError(f"API がエラーを返しました（HTTP {error.status_code}）") from None
    except anthropic.APIConnectionError:
        raise AgentError("API に接続できませんでした") from None
    except anthropic.AnthropicError as error:
        raise AgentError(f"API を呼べませんでした（{type(error).__name__}）") from None


def run_llm(instruction, robot, client=None, model=None, effort="medium"):
    """Claude に1手ずつ決めさせて、指示を実行する。結果の記録（辞書）を返す。"""
    client = client or make_client()
    model = model or os.getenv("ANTHROPIC_MODEL", "").strip() or DEFAULT_MODEL
    # 現行モデルはツールの強制指定（tool_choice any/tool）を受け付けないので auto とし、同時に呼べる道具は1つにする。
    # cache_control を付けると、手を重ねるごとに伸びる会話の先頭部分がキャッシュされ、入力の費用が下がる。
    request = dict(model=model, max_tokens=16000, system=SYSTEM, tools=TOOLS,
                   tool_choice={"type": "auto", "disable_parallel_tool_use": True},
                   output_config={"effort": effort}, cache_control={"type": "ephemeral"})
    if model in FALLBACK_MODELS:
        request.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    session = ToolSession(robot)
    messages = [{"role": "user", "content": instruction}]
    usage = {"api_calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
             "cache_creation_input_tokens": 0}
    final = "道具を呼べる回数の上限に達したため、途中で終了しました。"
    for _ in range(MAX_STEPS + 2):
        robot.observer("agent_wait")
        response = _create(client, {**request, "messages": messages})
        usage["api_calls"] += 1
        for key in list(usage)[1:]:
            usage[key] += getattr(response.usage, key, 0) or 0
        if response.stop_reason == "refusal":
            raise AgentError("LLM が応答を拒否しました")
        if response.stop_reason == "max_tokens":
            raise AgentError("LLM の応答が長さの上限で途切れました")
        content = _echo(response.content)
        calls = [block for block in content if block.type == "tool_use"]
        if response.stop_reason != "tool_use" or not calls:
            final = "".join(block.text for block in content if block.type == "text").strip() or "（報告なし）"
            break
        messages.append({"role": "assistant", "content": content})
        results = []
        for call in calls:
            result, image = session.call(call.name, call.input)
            blocks = [{"type": "text", "text": json.dumps(result, ensure_ascii=False, default=float)}]
            if image is not None:
                blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _encode(image)}})
            results.append({"type": "tool_result", "tool_use_id": call.id, "content": blocks,
                            "is_error": not result.get("ok", False)})
        messages.append({"role": "user", "content": results})
    return _report(instruction, "llm", model, session, final, usage)


# --------------------------------------------------------------------------- ローカル推論
_BOARD_NOUN = r"(?:ホワイトボード|ボード|板)"
_BOARD_COLOR_PATTERN = r"(?<![赤緑青])([赤緑青])"
_BOARD_MENTION = rf"{_BOARD_COLOR_PATTERN}(?:い|色|枠)?の?{_BOARD_NOUN}?(?:には|は|を|に)?\s*"
_NAMED_BOARD = re.compile(rf"{_BOARD_COLOR_PATTERN}(?=(?:い|色|枠)?の?{_BOARD_NOUN}|[、,。・とをは]|だけ|以外|の順|$)")
_SCOPE_RESTRICTION = re.compile(
    r"(?:そのまま(?:にして)?|残して|以外|(?<!取り)除(?:く|い(?:て|た))|触(?:ら|れ)(?:ない|なく|ず)(?:で)?)"
)
_SCOPE_EXCLUSION = re.compile(_BOARD_MENTION + _SCOPE_RESTRICTION.pattern)
_LOCAL_CLAUSE = re.compile(r"[。！？!?\n]+|(?<![赤緑青])[、，,.]+")
_WIPE_REQUEST = re.compile(r"拭(?:い|き取っ|き直し)て|消して|きれいにして|掃除して|取り除いて")
_INSPECT_REQUEST = re.compile(
    r"見て|見せて|見るだけ|眺めるだけ|確認して|確認だけ|確かめて|調べて|調べるだけ|点検して|点検だけ|報告して|教えて"
)


def _local_targets(instruction, operation):
    from local_intent import FIRM_PROHIBITION, WIPE_PROHIBITION

    colors = {name: color for color, name in JP.items()}
    action_text = FIRM_PROHIBITION.sub("", instruction)
    clauses = _LOCAL_CLAUSE.split(action_text)
    names = dict.fromkeys(_NAMED_BOARD.findall(action_text))
    wipe_exclusion = re.compile(_BOARD_MENTION + WIPE_PROHIBITION.pattern)
    excluded = set()
    for clause in clauses:
        unmatched_scope = _SCOPE_EXCLUSION.sub("", clause)
        explicit = _SCOPE_EXCLUSION.findall(clause)
        if operation == "wipe":
            explicit.extend(wipe_exclusion.findall(unmatched_scope))
            unmatched_scope = wipe_exclusion.sub("", unmatched_scope)
            if WIPE_PROHIBITION.search(unmatched_scope):
                return []
        # 複数色にかかる除外や、対象色に結び付かない除外があれば動かさない。
        if _SCOPE_RESTRICTION.search(unmatched_scope) or (explicit and len(set(_NAMED_BOARD.findall(clause))) > 1):
            return []
        excluded.update(explicit)

    inspect_request = _INSPECT_REQUEST.search(action_text)
    if operation == "inspect" and not inspect_request and WIPE_PROHIBITION.search(action_text):
        return []
    all_boards = any(re.search(_BOARD_NOUN, clause) and re.search(r"全(?:部|て|枚)|すべて|[3３三]枚", clause)
                     for clause in clauses)
    dirty_boards = not names and re.search(rf"(?:汚れ|落書き)[^。！？]*{_BOARD_NOUN}だけ", action_text)
    if all_boards or dirty_boards:
        names = colors
    targets = [colors[name] for name in names if name not in excluded]
    if len(targets) > 1 and inspect_request and _WIPE_REQUEST.search(action_text):
        return []  # ローカルモードは1指示につき1種の作業を受け付ける。
    return targets


def run_local(instruction, robot):
    """学習済みの指示分類器で目的と力を選び、センサ結果で動作を進める。"""
    from local_intent import classify_instruction

    intent = classify_instruction(_SCOPE_EXCLUSION.sub("", instruction))
    session = ToolSession(robot)
    targets = _local_targets(instruction, intent.operation) if intent.operation != "unsupported" else []
    if not targets:
        return _report(instruction, "local", LOCAL_MODEL, session,
                       "対象のボードと作業を特定できませんでした。対象の色と、拭くか確認するかを指定してください。")

    requested_strength = intent.strength or "normal"
    lines = []
    for color in targets:
        name = JP[color]
        args = {"color": color}
        result, _ = session.call("approach_board", {**args, "comment": f"{name}のボードへ向かいます"})
        if result["ok"]:
            result, _ = session.call("inspect_board", {**args, "comment": "カメラで落書きの量を確かめます"})
        strengths = []
        if intent.operation == "wipe":
            strength = requested_strength
            for attempt in range(MAX_WIPES):
                if not result["ok"] or result["clean"]:
                    break
                if attempt == 0:
                    comment = "指示から拭き取りの強さを選びました" if intent.strength else "普通の強さで拭きます"
                elif strength == "firm" and strengths[-1] == "normal":
                    comment = "拭き残しがあるので強めに拭きます"
                else:
                    comment = "拭き残しを同じ強さで拭き直します"
                wipe, _ = session.call("wipe_board", {**args, "strength": strength, "comment": comment})
                if not wipe["ok"] or not wipe.get("wiped"):
                    break
                strengths.append(strength)
                result, _ = session.call("inspect_board", {**args, "comment": "拭いたあとの残りを測ります"})
                if intent.strength is None:
                    strength = "firm"
        if not result["ok"]:
            state = "確認できませんでした"
        elif result["clean"]:
            state = "きれいです"
        else:
            state = f"落書きが {result['ink_area_cm2']:.0f} cm² 残っています"
        used = " → ".join(f"{STRENGTHS[strength]:.0f} N" for strength in strengths) or "拭き取りなし"
        lines.append(f"{name}：{state}（{used}）")
    return _report(instruction, "local", LOCAL_MODEL, session, "\n".join(lines))


# --------------------------------------------------------------------------- API を使わない代役
def run_mock(instruction, robot):
    """確認用の代役（AI ではない）。指示に出てくる色のボードを、決まった手順で処理する。"""
    session = ToolSession(robot)
    names = {"赤": "red", "緑": "green", "青": "blue"}
    if re.search("全部|すべて|全て", instruction):
        targets = list(COLORS)
    else:
        targets = list(dict.fromkeys(names[match] for match in re.findall("赤|緑|青", instruction)))
    if not targets:
        return _report(instruction, "mock", None, session,
                       "どのボードか読み取れなかったので、動かしていません（mock には色の名前か「全部」が必要です）。")
    for color in targets:
        jp = JP[color]
        result, _ = session.call("approach_board", {"comment": f"{jp}のボードへ向かいます", "color": color})
        if not result["ok"]:
            continue
        result, _ = session.call("inspect_board", {"comment": f"{jp}のボードの落書きを確かめます", "color": color})
        for strength in ("normal", "firm", "firm"):
            if not result["ok"] or result["clean"]:
                break
            comment = "まず普通の強さで拭きます" if strength == "normal" else "落ちきらないので、強めに拭きます"
            result, _ = session.call("wipe_board", {"comment": comment, "color": color, "strength": strength})
            if not result["ok"]:
                break
            result, _ = session.call("inspect_board", {"comment": "落ちたかどうかを確かめます", "color": color})
    lines = []
    for color, board in summarize(session.steps).items():
        if board["clean"] is None:
            state = "確認できませんでした"
        else:
            state = "きれいです" if board["clean"] else f"落書きが残っています（残り {board['remaining']:.0%}）"
        wipes = "、".join(board["wipes"]) if board["wipes"] else "拭いていません"
        lines.append(f"{JP[color]}：{state}（{wipes}）")
    return _report(instruction, "mock", None, session, "\n".join(lines) or "作業できませんでした。")


def run_agent(instruction, robot, provider="llm", **options):
    if not instruction.strip() or len(instruction) > 2000:
        raise ValueError("指示は1〜2000文字にしてください")
    if provider == "llm":
        return run_llm(instruction, robot, **options)
    if provider == "local":
        return run_local(instruction, robot)
    if provider == "mock":
        return run_mock(instruction, robot)
    raise ValueError(f"agent は {', '.join(PROVIDERS)} のいずれかを指定してください")
