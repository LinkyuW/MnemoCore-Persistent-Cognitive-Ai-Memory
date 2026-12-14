"""Smoke test for the 4-competency long-horizon evaluation benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.long_horizon_eval import main  # noqa: E402


def test_long_horizon_eval_smoke_json(capsys) -> None:
    exit_code = main(["--scale", "300", "--json"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["scale"] == 300
    assert (
        payload["ar_semantic_2stage_recall_at_5"]
        >= payload["ar_lexical_hdv_recall_at_5"]
    )
    assert payload["multihop_ppr_recall_at_5"] == 100.0
    assert payload["conflict_detection_precision"] == 100.0
    assert payload["conflict_detection_recall"] == 100.0
    assert payload["cr_current_accuracy"] == 100.0
    assert payload["cr_historical_accuracy"] == 100.0
    assert payload["abstention_collision_accuracy"] == 100.0
    assert payload["erasure_main_bytes_clean"] is True
    assert payload["erasure_sidecar_bytes_clean"] is True
