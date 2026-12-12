"""Annotate Japanese instructions with a supervised character n-gram classifier.

The training examples below define the small command domain. Inference compares
feature vectors to those examples. Scores are similarities, not probabilities.
Targets and the sequence of robot actions are decided by the caller.
"""

from collections import Counter
from dataclasses import dataclass
from math import log, sqrt
import re
from typing import Literal
import unicodedata


Operation = Literal["wipe", "inspect", "unsupported"]
Strength = Literal["gentle", "normal", "firm"]


@dataclass(frozen=True)
class Intent:
    operation: Operation
    strength: Strength | None
    confidence: float


_OPERATIONS = {
    "wipe": (
        "板を拭いて", "落書きを消してください", "ボードに書いた文字を消そう",
        "板をきれいにしてほしい", "マーカーの跡を消して", "インクの汚れを取り除いて",
        "板を掃除してください", "書き込んだ線を消してくれる？", "拭き直してください",
        "マーカーのインクを落として", "水性の書き込みを拭き取って", "消し残しを拭いて",
        "ボードをピカピカにして", "もっと強い力で拭いてください", "そっとなぞる感じで拭き取って",
        "軽い力で掃除をお願い", "押し当てて汚れを落とそう", "板の汚れを見つけたら落として",
        "書いたメモを消して、もう一枚は触らないで", "指定した板だけやさしく消してほしい",
        "ボードの表面をきれいにしてください", "この書き込みを取り去って", "ボードの拭き掃除をして",
        "板を拭き消して", "ボードを消す作業をお願い", "きれいに拭いて", "ボードを消して",
        "板だけ消そう", "ボードを拭いて", "弱めの力で拭いて消そう", "インクをそっと拭き落として",
    ),
    "inspect": (
        "板の汚れを見せて", "拭かずに残っているインクを調べて", "消さずに板の様子を確認してください",
        "板に何が残っているか報告して", "確認だけお願いします", "落書きはそのままで量を見て",
        "落書きの面積を測ってください", "汚れがあるか教えて", "マーカー跡の有無を確認して",
        "拭き取り前の状態を見たい", "板面の写真を撮ってください", "書き込みを眺めるだけにして",
        "消す必要はないから板面を点検して", "触らないで、板の状態だけ知らせて",
        "落書きはどうなっている？", "このボードはきれいか確認しよう", "消し残しはどれくらい？",
        "ボードは拭かないで。汚れているか答えてほしい", "消さずに書き込みをチェックして",
        "ボードを消しちゃだめ。どれほど汚れているか見て", "板を見て汚れ具合を説明して",
        "汚れの量だけを調べて知らせて", "掃除は後にして、先に汚れを確認して",
    ),
    "unsupported": (
        "板に数字を書いて", "ボードに案内を描いて", "看板の位置を変えて",
        "ボードを持ってきて", "新しいマーカーと交換して", "床をモップで拭いて",
        "机の上の荷物を片づけて", "窓の汚れを拭き取って", "棚からカップを運んで",
        "お茶を入れてください", "食器を洗って", "電気を消してください", "部屋の照明をつけて",
        "板に磁石を貼って", "次の会議を予約して", "おはようございます", "今日はどんな天気ですか",
        "何を作れますか？", "ありがとう、もう十分", "何もせず待っていて", "ロボットを停止して",
        "何ができるロボットですか", "キッチンを掃除して", "メモを読んで声に出して",
        "空調を切って", "エアコンを止めて", "窓ガラスをきれいにして", "ボードを壁から取り外して",
    ),
    "modifier": (
        "力をかけすぎないで", "強くこすらないように", "強く拭くのは避けて", "強い圧は使わないで",
        "力任せに拭くのはやめて", "押し付けすぎないこと", "ごしごし拭かないで", "強くは拭かずに",
        "弱く押す必要はない", "強い力でなくていい", "なるべく力を加えないで",
    ),
}

_STRENGTHS = {
    "gentle": (
        "そっと拭く", "軽い力で", "弱い力でこすって", "やさしく拭き取る", "優しく消す",
        "弱めに", "弱く押す", "強く押さないで", "強くこすらないで", "強い力をかけずに",
        "強くは拭かずに", "ごしごし拭かないで", "優しい力で", "優しく", "やさしく",
        "力を弱めて", "力を抑えて", "力は控えめに", "軽めに", "軽くこする", "軽く",
    ),
    "normal": (
        "通常の力で", "普通の強さで", "ふつうの力で", "標準の設定のままで", "中くらいの強さで",
        "いつもの力で", "中程度の力で", "特に強くも弱くもしないで",
    ),
    "firm": (
        "力を入れて", "強い力で", "強めに", "しっかり押しつける", "強く押す", "力を上げて",
        "最大の力で", "強めの設定で", "強くこすって", "力を強めて", "ぐっと押し付けて",
    ),
}

_CLAUSE = re.compile(r"[。！？、，,.!?\n]+")
_NON_WORD = re.compile(r"[^\w]+")
_BOARD_COLOR = re.compile(r"(?:赤|緑|青)い?(?:の)?(?=ボード|板)")
_COURTESY = re.compile(r"ください|お願いします|いただけますか|くれない|くれる|ほしい|してきて")
WIPE_PROHIBITION = re.compile(
    r"(?:(?:拭(?:か|き取ら)|消さ)(?:ない|なく|ず)"
    r"|(?:拭(?:い|き取っ)|消し)(?:ちゃ|ては)(?:だめ|ダメ|駄目|いけ|行け)"
    r"|(?:拭く|拭き取る|消す)(?:な(?=$|[。！？、，,.!?\s])|必要(?:が|は)?(?:ない|ありませ)|のは(?:避け|やめ)))"
)
FIRM_PROHIBITION = re.compile(
    r"(?:強め(?:に)?|強く|強い(?:力|圧力)(?:で|を)?|ごしごし|ゴシゴシ)(?:は|も)?\s*"
    rf"(?:{WIPE_PROHIBITION.pattern}|(?:使わ|こすら|擦ら|押さ|押し付け)(?:ない|なく|ず)|(?:で(?:は)?|じゃ)なく)"
    r"|(?:力を(?:かけ|掛け)|押し付け)(?:すぎ|過ぎ)(?:ない|なく|ず)"
)


def _normalize(text):
    text = unicodedata.normalize("NFKC", text).lower().replace("ホワイトボード", "ボード")
    text = _COURTESY.sub(lambda match: "して" if match[0] == "してきて" else "", text)
    return _NON_WORD.sub(" ", _BOARD_COLOR.sub("", text))


def _features(text):
    return Counter(part[index:index + size] for part in text.split() for size in (1, 2, 3)
                   for index in range(len(part) - size + 1))


class _Classifier:
    def __init__(self, corpus):
        documents = [(label, _features(_normalize(example))) for label, examples in corpus.items() for example in examples]
        frequencies = Counter(gram for _, counts in documents for gram in counts)
        self.idf = {gram: 1.0 + log((1 + len(documents)) / (1 + count)) for gram, count in frequencies.items()}
        self.unknown_idf = 1.0 + log(1 + len(documents))
        self.examples = [(label, self._vector(counts)) for label, counts in documents]

    def _vector(self, counts):
        weights = {
            gram: (1 + log(count)) * self.idf.get(gram, self.unknown_idf) * (0.25 if len(gram) == 1 else 1.0)
            for gram, count in counts.items()
        }
        length = sqrt(sum(weight * weight for weight in weights.values()))
        return {gram: weight / length for gram, weight in weights.items()} if length else {}

    def scores(self, text):
        vector = self._vector(_features(text))
        scores = {}
        for label, example in self.examples:
            score = sum(weight * vector.get(gram, 0.0) for gram, weight in example.items())
            scores[label] = max(scores.get(label, 0.0), score)
        return sorted(scores.items(), key=lambda item: item[1], reverse=True)


_operation_model = _Classifier(_OPERATIONS)
_strength_model = _Classifier(_STRENGTHS)


def _strength(clauses):
    # Fit each clause to whole preference examples and inspect local windows for a
    # preference embedded in a longer clause, such as an instruction with a reason.
    options = []
    for clause in clauses:
        (candidate, score), (_, second), *_ = _strength_model.scores(clause)
        if score >= 0.31 and score - second >= 0.06:
            options.append((score, candidate))
            continue
        for size in (3, 5, 8, 11):
            for start in range(len(clause) - size + 1):
                (candidate, score), (_, second), *_ = _strength_model.scores(clause[start:start + size])
                if score >= 0.55 and score - second >= 0.11:
                    options.append((score, candidate))
    return max(options)[1] if options else None


def classify_instruction(text: str) -> Intent:
    """Infer an operation and optional strength. Ambiguous operations abstain.

    ``confidence`` is the input's highest cosine similarity to an operation
    example. Out-of-domain instructions and low-evidence inputs both return
    ``unsupported``. The value does not measure the probability of correctness.
    """
    action_text = FIRM_PROHIBITION.sub("", text)
    clauses = [_normalize(clause).strip() for clause in _CLAUSE.split(action_text) if clause.strip()]
    clause_scores = [(clause, _operation_model.scores(clause)) for clause in clauses]
    actions = [(clause, scores) for clause, scores in clause_scores if scores[0][0] != "modifier"]
    scores = dict(_operation_model.scores(" ".join(clause for clause, _ in actions)))
    if len(actions) > 1:
        for _, per_clause in actions:
            for operation, score in per_clause:
                scores[operation] = max(scores[operation], 0.95 * score)
    del scores["modifier"]
    (operation, confidence), (_, next_score), *_ = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if confidence < 0.14 or confidence - next_score < 0.035:
        operation = "unsupported"
    strength = None
    if operation == "wipe":
        strength = _strength(clauses)
        if action_text != text and strength in (None, "firm"):
            strength = "normal"
    return Intent(operation, strength, confidence)
