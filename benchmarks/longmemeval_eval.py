"""LongMemEval harness for MnemoCore (LongMemEval, Wu et al., ICLR 2025).

Expected dataset (obtain it yourself from the official LongMemEval release; this
repository neither ships nor downloads it): one of the official JSON files, for
example ``longmemeval_s_cleaned.json`` (about 115k-token haystacks),
``longmemeval_m_cleaned.json`` or ``longmemeval_oracle.json``. Each file is a JSON
list; every element is one question instance with these keys:

* ``question_id`` (str; an ``_abs`` suffix marks an abstention question)
* ``question_type`` one of ``single-session-user``, ``single-session-assistant``,
  ``single-session-preference``, ``temporal-reasoning``, ``knowledge-update``,
  ``multi-session``
* ``question``, ``answer`` (for abstention questions: an explanation; for
  preference questions: the rubric), ``question_date``
* ``haystack_session_ids``, ``haystack_dates``, ``haystack_sessions``: parallel
  lists; each session is a list of ``{"role", "content"[, "has_answer"]}`` turns
* ``answer_session_ids``

Dates look like ``2023/05/20 (Sat) 02:21``.

Usage::

    PYTHONPATH=src python benchmarks/longmemeval_eval.py --dry-run
    PYTHONPATH=src python benchmarks/longmemeval_eval.py --data PATH/longmemeval_s_cleaned.json \\
        --mode hybrid_fts5 --answer-model MODEL --answer-price-in X --answer-price-out Y \\
        --max-usd 5 --limit 50 --cache-dir benchmark_results/llm_cache

No numbers from this harness are published until a real (non ``--dry-run``) run exists.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks._llm_eval import MeteredLLM  # noqa: E402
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

QUESTION_TYPES: tuple[str, ...] = (
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "multi-session",
    "temporal-reasoning",
    "knowledge-update",
)
_REQUIRED_KEYS = (
    "question_id",
    "question_type",
    "question",
    "answer",
    "question_date",
    "haystack_session_ids",
    "haystack_dates",
    "haystack_sessions",
)
_DATE_RE = re.compile(
    r"^\s*(\d{4})/(\d{1,2})/(\d{1,2})(?:\s*\([A-Za-z]{3}\))?\s*(?:(\d{1,2}):(\d{2}))?\s*$"
)


def parse_date(value: Any, where: str) -> datetime:
    """Parse ``2023/05/20 (Sat) 02:21`` (or ISO-8601) into an aware UTC datetime."""
    if not isinstance(value, str):
        raise DatasetFormatError(
            f"{where}: date must be a string, got {type(value).__name__}"
        )
    match = _DATE_RE.match(value)
    try:
        if match:
            year, month, day, hour, minute = match.groups()
            return datetime(
                int(year),
                int(month),
                int(day),
                int(hour or 0),
                int(minute or 0),
                tzinfo=timezone.utc,
            )
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise DatasetFormatError(
            f"{where}: unrecognised date {value!r} (expected like '2023/05/20 (Sat) 02:21')"
        ) from exc


def parse_instances(data: Any) -> list[Instance]:
    """Validate the official structure and convert it to neutral instances."""
    if not isinstance(data, list):
        raise DatasetFormatError(
            "LongMemEval file must be a JSON list of question instances "
            f"(got {type(data).__name__}); use an official longmemeval_*.json file"
        )
    instances: list[Instance] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise DatasetFormatError(
                f"item {index}: expected an object, got {type(item).__name__}"
            )
        missing = [key for key in _REQUIRED_KEYS if key not in item]
        if missing:
            raise DatasetFormatError(
                f"item {index} ({item.get('question_id', '?')}): missing keys {missing}; "
                "this does not look like an official LongMemEval file"
            )
        qid = str(item["question_id"])
        where = f"item {index} ({qid})"
        qtype = item["question_type"]
        if qtype not in QUESTION_TYPES:
            raise DatasetFormatError(
                f"{where}: unknown question_type {qtype!r}; expected one of {QUESTION_TYPES}"
            )
        ids, dates, sessions = (
            item["haystack_session_ids"],
            item["haystack_dates"],
            item["haystack_sessions"],
        )
        if not (
            isinstance(ids, list)
            and isinstance(dates, list)
            and isinstance(sessions, list)
        ):
            raise DatasetFormatError(f"{where}: haystack_* fields must be lists")
        if not (len(ids) == len(dates) == len(sessions)):
            raise DatasetFormatError(
                f"{where}: haystack lists differ in length ({len(ids)}, {len(dates)}, {len(sessions)})"
            )
        parsed_sessions: list[Session] = []
        for s_index, (sid, date, turns) in enumerate(zip(ids, dates, sessions)):
            if not isinstance(turns, list):
                raise DatasetFormatError(
                    f"{where}: session {s_index} must be a list of turns"
                )
            parsed_turns: list[Turn] = []
            for t_index, turn in enumerate(turns):
                if (
                    not isinstance(turn, dict)
                    or "role" not in turn
                    or "content" not in turn
                ):
                    raise DatasetFormatError(
                        f"{where}: session {s_index} turn {t_index} needs 'role' and 'content'"
                    )
                parsed_turns.append(
                    Turn(
                        speaker=str(turn["role"]),
                        text=str(turn["content"]),
                        turn_id=f"{sid}:{t_index}",
                        has_answer=bool(turn.get("has_answer", False)),
                    )
                )
            parsed_sessions.append(
                Session(
                    session_id=str(sid),
                    started_at=parse_date(date, f"{where} session {s_index}"),
                    date_label=str(date),
                    turns=tuple(parsed_turns),
                )
            )
        question_date = item["question_date"]
        question = Question(
            question_id=qid,
            qtype=str(qtype),
            question=str(item["question"]),
            gold=str(item["answer"]),
            reference_time=parse_date(question_date, f"{where} question_date"),
            date_label=str(question_date),
            evidence_session_ids=tuple(
                str(s) for s in item.get("answer_session_ids", []) or []
            ),
            abstention=qid.endswith("_abs"),
        )
        instances.append(
            Instance(
                instance_id=qid, sessions=tuple(parsed_sessions), questions=(question,)
            )
        )
    return instances


def load_longmemeval(path: Path) -> list[Instance]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise DatasetFormatError(f"{path}: not valid JSON ({exc})") from exc
    return parse_instances(data)


# ---------------------------------------------------------------------------
# Prompts. verify against the official repo prompt before publishing numbers.
# ---------------------------------------------------------------------------

# verify against the official repo prompt before publishing numbers
ANSWER_TEMPLATE = (
    "I will give you several history chats between you and a user. "
    "Please answer the question based on the relevant chat history.\n\n"
    "History Chats:\n\n{context}\n\n"
    "Current Date: {date}\nQuestion: {question}\nAnswer:"
)

_BASE = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
    "If the response is equivalent to the correct answer or contains all the intermediate "
    "steps to get the correct answer, you should also answer yes. If the response only "
    "contains a subset of the information required by the answer, answer no."
)
_TAIL = "\n\nQuestion: {question}\n\nCorrect Answer: {gold}\n\nModel Response: {response}\n\nIs the model response correct? Answer yes or no only."

# verify against the official repo prompt before publishing numbers
JUDGE_TEMPLATES: dict[str, str] = {
    "single-session-user": _BASE + _TAIL,
    "single-session-assistant": _BASE + _TAIL,
    "multi-session": _BASE + _TAIL,
    "temporal-reasoning": _BASE
    + " In addition, do not penalize off-by-one errors for the number of days. If the "
    "question asks for the number of days/weeks/months, etc., and the model makes "
    "off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's "
    "response is still correct." + _TAIL,
    "knowledge-update": (
        "I will give you a question, a correct answer, and a response from a model. "
        "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
        "If the response contains some previous information along with an updated answer, "
        "the response should be considered as correct as long as the updated answer is the "
        "required answer." + _TAIL
    ),
    "single-session-preference": (
        "I will give you a question, a rubric for desired personalized response, and a "
        "response from a model. Please answer yes if the response satisfies the desired "
        "response. Otherwise, answer no. The model does not need to reflect all the points "
        "in the rubric. The response is correct as long as it recalls and utilizes the "
        "user's personal information correctly.\n\nQuestion: {question}\n\n"
        "Rubric: {gold}\n\nModel Response: {response}\n\n"
        "Is the model response correct? Answer yes or no only."
    ),
}
# verify against the official repo prompt before publishing numbers
ABSTENTION_JUDGE_TEMPLATE = (
    "I will give you an unanswerable question, an explanation, and a response from a model. "
    "Please answer yes if the model correctly identifies the question as unanswerable. The "
    "model could say that the information is incomplete, or some other information is given "
    "but the asked information is not.\n\nQuestion: {question}\n\nExplanation: {gold}\n\n"
    "Model Response: {response}\n\nDoes the model correctly identify the question as "
    "unanswerable? Answer yes or no only."
)


def answer_prompt(question: Question, context: str) -> tuple[str, str]:
    body = context if context else "(no relevant chat history was retrieved)"
    return "", ANSWER_TEMPLATE.format(
        context=body, date=question.date_label or "unknown", question=question.question
    )


def build_judge_prompt(question: Question, response: str) -> str:
    template = (
        ABSTENTION_JUDGE_TEMPLATE
        if question.abstention
        else JUDGE_TEMPLATES[question.qtype]
    )
    return template.format(
        question=question.question, gold=question.gold, response=response
    )


def judge(question: Question, response: str, judge_llm: MeteredLLM) -> JudgeResult:
    """LongMemEval protocol: one yes/no judgement per question, prompt chosen by type."""
    result = judge_llm.complete(
        "",
        build_judge_prompt(question, response),
        meta={
            "gold": question.gold,
            "response": response,
            "abstention": question.abstention,
            "format": "yesno",
        },
    )
    return JudgeResult(
        correct="yes" in result.text.strip().lower(),
        raw=result.text,
        extra={
            "judge_latency_ms": result.latency_s * 1000.0,
            "judge_cached": result.cached,
        },
    )


SPEC = BenchmarkSpec(
    name="longmemeval",
    type_order=QUESTION_TYPES,
    default_granularity="turn",
    headline_excluded_types=frozenset(),
    markdown_columns=(
        ("Single-session user", "single-session-user"),
        ("Single-session assistant", "single-session-assistant"),
        ("Single-session preference", "single-session-preference"),
        ("Multi-session", "multi-session"),
        ("Temporal reasoning", "temporal-reasoning"),
        ("Knowledge update", "knowledge-update"),
        ("Abstention", "abstention"),
    ),
    answer_prompt=answer_prompt,
    judge=judge,
    protocol={
        "judge_prompts_verified_against_official_repo": False,
        "note": (
            "Judge and answer prompts reproduce the published LongMemEval protocol from "
            "memory of the official evaluate_qa.py; verify against the official repo prompt "
            "before publishing numbers. Abstention (_abs) questions are scored with the "
            "unanswerable-question prompt and are counted inside their original question "
            "type, and additionally reported on their own."
        ),
        "overall_definition": "question-weighted accuracy over all questions; task_averaged_accuracy is the mean of per-type accuracies",
        "retrieval_notes": "packed items are rendered in chronological order with their session date label",
    },
)


# ---------------------------------------------------------------------------
# Built-in synthetic fixture (official format, tiny, for --dry-run and tests)
# ---------------------------------------------------------------------------


def _item(
    qid: str,
    qtype: str,
    question: str,
    answer: str,
    qdate: str,
    sessions: list[tuple[str, str, list[tuple[str, str, bool]]]],
    answer_sessions: list[str],
) -> dict[str, Any]:
    return {
        "question_id": qid,
        "question_type": qtype,
        "question": question,
        "answer": answer,
        "question_date": qdate,
        "haystack_session_ids": [s[0] for s in sessions],
        "haystack_dates": [s[1] for s in sessions],
        "haystack_sessions": [
            [
                {"role": role, "content": text, "has_answer": flag}
                for role, text, flag in s[2]
            ]
            for s in sessions
        ],
        "answer_session_ids": answer_sessions,
    }


def synthetic_raw_fixture() -> list[dict[str, Any]]:
    """Six tiny instances in the official layout: one per behaviour the harness must handle."""
    filler = (
        "filler_s",
        "2023/01/02 (Mon) 08:00",
        [
            ("user", "Can you suggest a quick weeknight pasta recipe?", False),
            (
                "assistant",
                "Try garlic and olive oil spaghetti with chili flakes.",
                False,
            ),
        ],
    )
    return [
        _item(
            "fx_user",
            "single-session-user",
            "What is the name of the greyhound I adopted?",
            "Biscuit",
            "2023/03/20 (Mon) 10:00",
            [
                filler,
                (
                    "ss_user",
                    "2023/03/01 (Wed) 18:30",
                    [
                        (
                            "user",
                            "I just adopted a rescue greyhound named Biscuit from the shelter.",
                            True,
                        ),
                        (
                            "assistant",
                            "Congratulations! Greyhounds are gentle dogs.",
                            False,
                        ),
                    ],
                ),
            ],
            ["ss_user"],
        ),
        _item(
            "fx_assistant",
            "single-session-assistant",
            "Which restaurant did you recommend for my anniversary dinner?",
            "Trattoria Roma",
            "2023/04/20 (Thu) 10:00",
            [
                filler,
                (
                    "ss_assist",
                    "2023/04/02 (Sun) 12:00",
                    [
                        (
                            "user",
                            "Where should we go for our anniversary dinner?",
                            False,
                        ),
                        (
                            "assistant",
                            "For your anniversary dinner I recommend Trattoria Roma, it has a quiet terrace.",
                            True,
                        ),
                    ],
                ),
            ],
            ["ss_assist"],
        ),
        _item(
            "fx_multi",
            "multi-session",
            "What new hobby did I start?",
            "pottery and climbing",
            "2023/06/01 (Thu) 09:00",
            [
                (
                    "ms_a",
                    "2023/02/10 (Fri) 17:00",
                    [
                        (
                            "user",
                            "My new hobby is pottery, I started a pottery class on Tuesdays.",
                            True,
                        )
                    ],
                ),
                filler,
                (
                    "ms_b",
                    "2023/04/22 (Sat) 11:00",
                    [
                        (
                            "user",
                            "My new hobby is climbing, I joined a climbing gym last week.",
                            True,
                        )
                    ],
                ),
            ],
            ["ms_a", "ms_b"],
        ),
        _item(
            "fx_temporal",
            "temporal-reasoning",
            "On what date did I run my first half marathon?",
            "2023/05/14",
            "2023/07/01 (Sat) 09:00",
            [
                (
                    "tr_a",
                    "2023/05/14 (Sun) 09:30",
                    [
                        (
                            "user",
                            "I ran my first half marathon today, finishing in two hours.",
                            True,
                        )
                    ],
                ),
                (
                    "tr_b",
                    "2023/06/02 (Fri) 19:00",
                    [
                        (
                            "user",
                            "I signed up for a ten kilometre race in autumn.",
                            False,
                        )
                    ],
                ),
            ],
            ["tr_a"],
        ),
        _item(
            "fx_update",
            "knowledge-update",
            "Where do I live and work now?",
            "Berlin",
            "2023/09/01 (Fri) 09:00",
            [
                (
                    "ku_a",
                    "2023/01/05 (Thu) 20:00",
                    [("user", "I live in Paris and work as a nurse.", False)],
                ),
                filler,
                (
                    "ku_b",
                    "2023/08/20 (Sun) 20:00",
                    [
                        (
                            "user",
                            "I relocated to Berlin, so I live in Berlin now and still work as a nurse.",
                            True,
                        )
                    ],
                ),
            ],
            ["ku_b"],
        ),
        _item(
            "fx_sister_abs",
            "single-session-user",
            "What is the name of my sister's cat?",
            "The user never mentioned a cat belonging to their sister.",
            "2023/05/01 (Mon) 09:00",
            [
                (
                    "ab_a",
                    "2023/04/10 (Mon) 15:00",
                    [
                        (
                            "user",
                            "My sister visited last weekend and we baked bread together.",
                            False,
                        ),
                        ("assistant", "Baking together sounds lovely.", False),
                    ],
                ),
                filler,
            ],
            [],
        ),
    ]


def fixture() -> list[Instance]:
    return parse_instances(synthetic_raw_fixture())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run MnemoCore on LongMemEval (bring your own dataset file and API key).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_arguments(parser, default_granularity=SPEC.default_granularity)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return execute(SPEC, args, load=load_longmemeval, fixture=fixture)


if __name__ == "__main__":
    raise SystemExit(main())
