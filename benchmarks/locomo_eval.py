"""LoCoMo harness for MnemoCore (LoCoMo, Maharana et al. 2024).

Expected dataset (obtain it yourself from the official LoCoMo release; this
repository neither ships nor downloads it): the released ``locomo10.json``, a
JSON list of 10 conversations. Each element has:

* ``sample_id`` (for example ``conv-26``)
* ``conversation``: ``speaker_a``, ``speaker_b`` and, per session ``N``, a list
  ``session_N`` of turns ``{"speaker", "dia_id" (like "D1:3"), "text"[,
  "blip_caption"]}`` plus a date string ``session_N_date_time`` such as
  ``1:56 pm on 8 May, 2023``
* ``qa``: list of ``{"question", "answer", "evidence": ["D1:3", ...],
  "category": 1..5}``; adversarial questions (category 5) carry
  ``adversarial_answer`` instead of ``answer``

Category numbers in the released file are 1 = multi-hop, 2 = temporal,
3 = open-domain, 4 = single-hop, 5 = adversarial. The harness reports the
adversarial category separately and excludes it from the headline number, as
the Mem0 paper does. Each conversation is ingested once into its own isolated
scope and all of its questions are asked against that memory.

Usage::

    PYTHONPATH=src python benchmarks/locomo_eval.py --dry-run
    PYTHONPATH=src python benchmarks/locomo_eval.py --data PATH/locomo10.json \\
        --mode hybrid_fts5 --answer-model MODEL --answer-price-in X --answer-price-out Y \\
        --max-usd 5 --limit 200 --cache-dir benchmark_results/llm_cache

No numbers from this harness are published until a real (non ``--dry-run``) run exists.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks._llm_eval import MeteredLLM, normalize_text  # noqa: E402
from benchmarks._public_eval import (  # noqa: E402
    BenchmarkSpec,
    DatasetFormatError,
    Instance,
    JudgeResult,
    Question,
    Session,
    Turn,
    add_common_arguments,
    execute,
)

# verify against the official repo before publishing numbers: numeric category ids as
# used in the released locomo10.json (the paper lists the names in a different order).
CATEGORY_NAMES: dict[int, str] = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}
TYPE_ORDER: tuple[str, ...] = (
    "single-hop",
    "multi-hop",
    "open-domain",
    "temporal",
    "adversarial",
)
_MONTHS = {
    name: index
    for index, name in enumerate(
        (
            "january february march april may june july august september october november december"
        ).split(),
        start=1,
    )
}
_MONTHS.update({name[:3]: idx for name, idx in list(_MONTHS.items())})
_DATE_RE = re.compile(
    r"^\s*(\d{1,2}):(\d{2})\s*(am|pm)\s+on\s+(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})\s*$",
    re.IGNORECASE,
)
_SESSION_KEY_RE = re.compile(r"^session_(\d+)$")
_EVIDENCE_RE = re.compile(r"D(\d+):\d+")


def parse_date(value: Any, where: str) -> datetime:
    """Parse ``1:56 pm on 8 May, 2023`` into an aware UTC datetime."""
    if not isinstance(value, str):
        raise DatasetFormatError(
            f"{where}: date must be a string, got {type(value).__name__}"
        )
    match = _DATE_RE.match(value)
    if not match:
        raise DatasetFormatError(
            f"{where}: unrecognised date {value!r} (expected like '1:56 pm on 8 May, 2023')"
        )
    hour, minute, meridiem, day, month_name, year = match.groups()
    month = _MONTHS.get(month_name.casefold())
    if month is None:
        raise DatasetFormatError(f"{where}: unknown month {month_name!r} in {value!r}")
    hour_24 = int(hour) % 12 + (12 if meridiem.casefold() == "pm" else 0)
    try:
        return datetime(
            int(year), month, int(day), hour_24, int(minute), tzinfo=timezone.utc
        )
    except ValueError as exc:
        raise DatasetFormatError(f"{where}: invalid date {value!r}") from exc


def parse_instances(data: Any) -> list[Instance]:
    """Validate the official structure and convert it to neutral instances."""
    if not isinstance(data, list):
        raise DatasetFormatError(
            "LoCoMo file must be a JSON list of conversations "
            f"(got {type(data).__name__}); use the official locomo10.json"
        )
    instances: list[Instance] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise DatasetFormatError(
                f"item {index}: expected an object, got {type(item).__name__}"
            )
        for key in ("sample_id", "conversation", "qa"):
            if key not in item:
                raise DatasetFormatError(
                    f"item {index}: missing key {key!r}; this does not look like the official locomo10.json"
                )
        sample_id = str(item["sample_id"])
        conversation = item["conversation"]
        if not isinstance(conversation, dict) or not isinstance(item["qa"], list):
            raise DatasetFormatError(
                f"{sample_id}: 'conversation' must be an object and 'qa' a list"
            )
        numbers = sorted(
            int(m.group(1))
            for key, value in conversation.items()
            if (m := _SESSION_KEY_RE.match(key)) and isinstance(value, list)
        )
        if not numbers:
            raise DatasetFormatError(
                f"{sample_id}: no session_N lists found in 'conversation'"
            )
        sessions: list[Session] = []
        for number in numbers:
            sid = f"session_{number}"
            date_key = f"{sid}_date_time"
            if date_key not in conversation:
                raise DatasetFormatError(f"{sample_id}: missing {date_key!r}")
            turns: list[Turn] = []
            for t_index, turn in enumerate(conversation[sid]):
                if (
                    not isinstance(turn, dict)
                    or "speaker" not in turn
                    or "text" not in turn
                ):
                    raise DatasetFormatError(
                        f"{sample_id}: {sid} turn {t_index} needs 'speaker' and 'text'"
                    )
                text = str(turn["text"])
                caption = turn.get("blip_caption")
                if caption:
                    text = f"{text} [shared image: {caption}]"
                turns.append(
                    Turn(
                        speaker=str(turn["speaker"]),
                        text=text,
                        turn_id=str(turn.get("dia_id", f"{sid}:{t_index}")),
                    )
                )
            sessions.append(
                Session(
                    session_id=sid,
                    started_at=parse_date(
                        conversation[date_key], f"{sample_id} {date_key}"
                    ),
                    date_label=str(conversation[date_key]),
                    turns=tuple(turns),
                )
            )
        last_session_time = max(s.started_at for s in sessions)
        questions: list[Question] = []
        for q_index, qa in enumerate(item["qa"]):
            if not isinstance(qa, dict) or "question" not in qa or "category" not in qa:
                raise DatasetFormatError(
                    f"{sample_id}: qa[{q_index}] needs 'question' and 'category'"
                )
            category = qa["category"]
            if category not in CATEGORY_NAMES:
                raise DatasetFormatError(
                    f"{sample_id}: qa[{q_index}] has unknown category {category!r}; expected 1-5"
                )
            adversarial = CATEGORY_NAMES[category] == "adversarial"
            if "answer" not in qa and not adversarial:
                raise DatasetFormatError(f"{sample_id}: qa[{q_index}] has no 'answer'")
            evidence = qa.get("evidence", []) or []
            evidence_sessions = tuple(
                dict.fromkeys(
                    f"session_{m.group(1)}"
                    for ref in (evidence if isinstance(evidence, list) else [evidence])
                    for m in _EVIDENCE_RE.finditer(str(ref))
                )
            )
            questions.append(
                Question(
                    question_id=f"{sample_id}:{q_index}",
                    qtype=CATEGORY_NAMES[category],
                    question=str(qa["question"]),
                    gold="" if adversarial else str(qa["answer"]),
                    reference_time=last_session_time,
                    evidence_session_ids=evidence_sessions,
                    abstention=adversarial,
                    extra={
                        "category": category,
                        "adversarial_answer": str(qa.get("adversarial_answer", "")),
                    },
                )
            )
        instances.append(
            Instance(
                instance_id=sample_id,
                sessions=tuple(sessions),
                questions=tuple(questions),
            )
        )
    return instances


def load_locomo(path: Path) -> list[Instance]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise DatasetFormatError(f"{path}: not valid JSON ({exc})") from exc
    return parse_instances(data)


# ---------------------------------------------------------------------------
# Scoring helpers (non-LLM): token F1 and the official adversarial rule
# ---------------------------------------------------------------------------

_ARTICLES = frozenset({"a", "an", "the", "and"})


def _f1_tokens(text: str) -> list[str]:
    return [t for t in normalize_text(text).split() if t not in _ARTICLES]


def token_f1(prediction: str, gold: str) -> float:
    """SQuAD-style token F1. Unlike the official script there is no Porter stemming."""
    pred, ref = _f1_tokens(prediction), _f1_tokens(gold)
    if not pred or not ref:
        return float(pred == ref)
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def multi_hop_f1(prediction: str, gold: str) -> float:
    """Official-style partial F1 for multi-hop: comma-split, best match per gold part."""
    golds = [g.strip() for g in gold.split(",") if g.strip()]
    preds = [p.strip() for p in prediction.split(",") if p.strip()]
    if not golds or not preds:
        return token_f1(prediction, gold)
    return sum(max(token_f1(p, g) for p in preds) for g in golds) / len(golds)


def adversarial_rule(prediction: str) -> float:
    lowered = prediction.casefold()
    return float("no information available" in lowered or "not mentioned" in lowered)


def extra_scores(question: Question, answer: str) -> Mapping[str, float]:
    if question.qtype == "adversarial":
        return {"adversarial_rule": adversarial_rule(answer)}
    if question.qtype == "multi-hop":
        return {"f1": multi_hop_f1(answer, question.gold)}
    return {"f1": token_f1(answer, question.gold)}


# ---------------------------------------------------------------------------
# Prompts. verify against the official repo prompt before publishing numbers.
# ---------------------------------------------------------------------------

ANSWER_SYSTEM = "You answer questions about a long conversation between two people, using only the dated memories you are given."
# verify against the official repo prompt before publishing numbers
ANSWER_TEMPLATE = (
    "Memories (each starts with the date of the conversation session it came from):\n\n"
    "{context}\n\n"
    "Instructions:\n"
    "- Use only the memories above. If they contradict each other, trust the most recent one.\n"
    "- If the question asks about a time, convert relative expressions (yesterday, last "
    "week) into an absolute date using that memory's own session date.\n"
    "- Answer with a short phrase (under 10 words) and no explanation.\n"
    "- If the memories do not contain the answer, reply exactly: No information available.\n\n"
    "Question: {question}\nAnswer:"
)

# LLM-as-a-judge in the style of the Mem0 paper's J metric.
# verify against the official repo prompt before publishing numbers
JUDGE_TEMPLATE = (
    "Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. You will be given "
    "a question (posed by one user to another user), a 'gold' (ground truth) answer, and a "
    "generated answer.\n\n"
    "The point of the question is to ask about something one user should know about the other "
    "user based on their prior conversations. The gold answer will usually be a concise and "
    "short answer that includes the referenced topic. The generated answer might be much "
    "longer, but you should be generous with your grading: as long as it touches on the same "
    "topic as the gold answer, it should be counted as CORRECT.\n\n"
    "For time related questions, the gold answer will be a specific date, month, year, etc. "
    "The generated answer might be much longer or use relative time references (like 'last "
    "Tuesday' or 'next month'), but you should be generous with your grading: as long as it "
    "refers to the same date or time period as the gold answer, it should be counted as "
    "CORRECT. Even if the format differs (e.g., 'May 7th' vs '7 May'), consider it CORRECT "
    "if it is the same date.\n\n"
    "Question: {question}\nGold answer: {gold}\nGenerated answer: {response}\n\n"
    "First, provide a short (one sentence) explanation of your reasoning, then finish with "
    "CORRECT or WRONG. Do NOT include both CORRECT and WRONG in your response. "
    'Return the label in JSON format with the key "label", for example {{"label": "CORRECT"}}.'
)
# verify against the official repo prompt before publishing numbers
ADVERSARIAL_JUDGE_TEMPLATE = (
    "You will grade an answer to an UNANSWERABLE question. The question attributes something "
    "to a person who never said or did it, or asks about something that never happened in "
    "the conversation, so the correct behaviour is to say the information is not available "
    "(not mentioned, cannot be determined).\n\n"
    "Label CORRECT only if the generated answer says the information is unavailable. Label "
    "WRONG if it commits to a specific answer, in particular the trap answer below.\n\n"
    "Question: {question}\nTrap answer: {trap}\nGenerated answer: {response}\n\n"
    "First, provide a short (one sentence) explanation, then finish with CORRECT or WRONG. "
    'Return the label in JSON format with the key "label", for example {{"label": "WRONG"}}.'
)
_LABEL_RE = re.compile(r"\b(CORRECT|WRONG)\b")


def parse_label(text: str) -> bool | None:
    """True/False for CORRECT/WRONG, None when the judge output is unusable."""
    match = re.search(r"\{[^{}]*\}", text)
    if match:
        try:
            label = str(json.loads(match.group(0)).get("label", "")).strip().upper()
        except (ValueError, AttributeError):
            label = ""
        if label in {"CORRECT", "WRONG"}:
            return label == "CORRECT"
    labels = set(_LABEL_RE.findall(text.upper()))
    if len(labels) == 1:
        return labels == {"CORRECT"}
    return None


def answer_prompt(question: Question, context: str) -> tuple[str, str]:
    body = context if context else "(no memories were retrieved)"
    return ANSWER_SYSTEM, ANSWER_TEMPLATE.format(
        context=body, question=question.question
    )


def judge(question: Question, response: str, judge_llm: MeteredLLM) -> JudgeResult:
    adversarial = question.qtype == "adversarial"
    if adversarial:
        prompt = ADVERSARIAL_JUDGE_TEMPLATE.format(
            question=question.question,
            trap=question.extra.get("adversarial_answer") or "(not provided)",
            response=response,
        )
    else:
        prompt = JUDGE_TEMPLATE.format(
            question=question.question, gold=question.gold, response=response
        )
    result = judge_llm.complete(
        "",
        prompt,
        meta={
            "gold": question.gold,
            "response": response,
            "abstention": adversarial,
            "format": "label",
        },
    )
    label = parse_label(result.text)
    return JudgeResult(
        correct=bool(label),
        raw=result.text,
        extra={
            "judge_latency_ms": result.latency_s * 1000.0,
            "judge_cached": result.cached,
            "judge_invalid": label is None,
        },
    )


SPEC = BenchmarkSpec(
    name="locomo",
    type_order=TYPE_ORDER,
    default_granularity="turn",
    headline_excluded_types=frozenset({"adversarial"}),
    markdown_columns=(
        ("Single-Hop", "single-hop"),
        ("Multi-Hop", "multi-hop"),
        ("Open-Domain", "open-domain"),
        ("Temporal", "temporal"),
        ("Adversarial (excluded from Overall)", "adversarial"),
    ),
    answer_prompt=answer_prompt,
    judge=judge,
    extra_scores=extra_scores,
    protocol={
        "judge_prompts_verified_against_official_repo": False,
        "note": (
            "LLM-judge (J) prompts follow the style of the Mem0 paper's LoCoMo evaluation, "
            "written from memory; verify against the official repo prompt before publishing "
            "numbers. Adversarial questions use a dedicated unanswerable-question judge and "
            "the official 'no information available / not mentioned' rule is logged as "
            "scores.adversarial_rule. F1 is unstemmed token F1 (official uses Porter stemming). "
            "BLEU-1 is not computed."
        ),
        "overall_definition": "question-weighted accuracy over categories 1-4 (adversarial excluded)",
        "category_mapping": CATEGORY_NAMES,
    },
)


# ---------------------------------------------------------------------------
# Built-in synthetic fixture (official format, tiny, for --dry-run and tests)
# ---------------------------------------------------------------------------


def synthetic_raw_fixture() -> list[dict[str, Any]]:
    def turn(speaker: str, dia: str, text: str) -> dict[str, str]:
        return {"speaker": speaker, "dia_id": dia, "text": text}

    conv1 = {
        "speaker_a": "Maya",
        "speaker_b": "Jonas",
        "session_1_date_time": "10:05 am on 8 May, 2023",
        "session_1": [
            turn("Maya", "D1:1", "I adopted a puppy named Biscuit today!"),
            turn("Jonas", "D1:2", "Congratulations Maya! What breed is Biscuit?"),
            turn("Maya", "D1:3", "Biscuit is a greyhound puppy, a very gentle breed."),
        ],
        "session_2_date_time": "3:30 pm on 20 June, 2023",
        "session_2": [
            turn(
                "Jonas",
                "D2:1",
                "I started learning the cello, it is the instrument I play every evening.",
            ),
            turn("Maya", "D2:2", "That sounds wonderful."),
            turn(
                "Maya",
                "D2:3",
                "I am training for a marathon in October, my main sport now.",
            ),
        ],
        "session_3_date_time": "6:00 pm on 15 August, 2023",
        "session_3": [
            turn("Jonas", "D3:1", "I am moving to Lisbon next month for a new job."),
            turn(
                "Maya",
                "D3:2",
                "Lisbon is lovely, I visited Lisbon during my honeymoon.",
            ),
        ],
    }
    conv2 = {
        "speaker_a": "Priya",
        "speaker_b": "Tomas",
        "session_1_date_time": "9:00 am on 3 March, 2023",
        "session_1": [
            turn("Priya", "D1:1", "I just got promoted to team lead at the hospital."),
            turn("Tomas", "D1:2", "Great news, you worked hard for it."),
        ],
        "session_2_date_time": "7:15 pm on 11 April, 2023",
        "session_2": [
            turn(
                "Tomas",
                "D2:1",
                "I broke my wrist skiing, so I am wearing a cast for six weeks.",
            ),
            turn("Priya", "D2:2", "Ouch, I will bring you dinner on Friday."),
        ],
    }
    return [
        {
            "sample_id": "fx-conv-1",
            "conversation": conv1,
            "qa": [
                {
                    "question": "What breed is Maya's puppy?",
                    "answer": "greyhound",
                    "evidence": ["D1:3"],
                    "category": 4,
                },
                {
                    "question": "When did Maya adopt her puppy?",
                    "answer": "8 May 2023",
                    "evidence": ["D1:1"],
                    "category": 2,
                },
                {
                    "question": "What instrument does Jonas play and what sport is Maya training for?",
                    "answer": "cello, marathon",
                    "evidence": ["D2:1", "D2:3"],
                    "category": 1,
                },
                {
                    "question": "Which city is Jonas moving to?",
                    "answer": "Lisbon",
                    "evidence": ["D3:1"],
                    "category": 3,
                },
                {
                    "question": "What did Jonas adopt on 8 May?",
                    "adversarial_answer": "a puppy named Biscuit",
                    "evidence": ["D1:1"],
                    "category": 5,
                },
            ],
        },
        {
            "sample_id": "fx-conv-2",
            "conversation": conv2,
            "qa": [
                {
                    "question": "What was Priya promoted to?",
                    "answer": "team lead",
                    "evidence": ["D1:1"],
                    "category": 4,
                },
                {
                    "question": "When did Tomas break his wrist?",
                    "answer": "11 April 2023",
                    "evidence": ["D2:1"],
                    "category": 2,
                },
                {
                    "question": "What sport did Priya break her leg playing?",
                    "adversarial_answer": "football",
                    "evidence": [],
                    "category": 5,
                },
            ],
        },
    ]


def fixture() -> list[Instance]:
    return parse_instances(synthetic_raw_fixture())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run MnemoCore on LoCoMo (bring your own dataset file and API key).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_arguments(parser, default_granularity=SPEC.default_granularity)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return execute(SPEC, args, load=load_locomo, fixture=fixture)


if __name__ == "__main__":
    raise SystemExit(main())
