"""Rehearse the hosted and review paths without network access or a model."""

import argparse
import ast
from pathlib import Path
from unittest.mock import patch

import pytest

import graded_review as grades
import hosted_review as demo

CASES = demo.read(demo.EVALUATION / "questions.json")
PASSAGES = demo.read(demo.CORPUS)
EXTENSION = [q for q in CASES if q["group"] == "extension"]
OBSERVATIONS = demo.read(demo.EVALUATION / "observations.json")


def _args(**overrides: Path) -> argparse.Namespace:
    options = {"judgments": None, "packet": None, "billing": None}
    return argparse.Namespace(**(options | overrides))


def _health() -> tuple[dict, dict]:
    return {"status": 200, "ms": 80}, {
        "status": "ok",
        "configured": True,
        "model": demo.MODEL,
        "ready": False,
        "sentences": 0,
        "encoding_protocol": demo.PROTOCOL,
    }


def test_archive_scores_and_question_identity() -> None:
    """Tie old target IDs and the scores in the report to committed evidence."""
    source = ast.parse((demo.ROOT / "retrieval_review.py").read_text(encoding="utf-8"))
    original = next(
        ast.literal_eval(node.value)
        for node in source.body
        if isinstance(node, ast.Assign) and node.targets[0].id == "CASES"
    )
    assert [(q["query"], q["target"]) for q in CASES[:12]] == original
    assert len(PASSAGES) == 847
    assert len(EXTENSION) == 6
    for run in OBSERVATIONS:
        report = demo.summarize(run, CASES, PASSAGES, _args())
        assert report["attempted"] == 1
        assert report["failed"][0]["status"] == 502
        assert report["successful_latency"] == {
            "n": 0,
            "median_ms": None,
            "p95_ms": None,
        }
        assert report["hosted_targets"]["original"]["hits_at_5"] is None
        assert report["provider"] is None
        assert report["pooled_extension"] == {
            "tfidf": {
                "returned": 6,
                "direct_answer_hits_at_5": 4,
                "precision_at_5": 0.3,
                "ndcg_at_5": 0.5261,
            },
            "minilm": {
                "returned": 6,
                "direct_answer_hits_at_5": 5,
                "precision_at_5": 0.3333,
                "ndcg_at_5": 0.6795,
            },
            "hosted": {"returned": 0, "reason": "incomplete run"},
        }


@pytest.mark.parametrize("provider", ["aws", "home", None, "unrecognized"])
def test_provider_capture(provider: str | None) -> None:
    """Capture only known provider values and discard unrelated headers."""
    with patch.object(demo, "urlopen") as request:
        response = request.return_value.__enter__.return_value
        response.status = 200
        response.headers = {"X-Processing-Provider": provider, "Other": "private"}
        response.read.return_value = b"{}"
        meta, _ = demo.fetch()
    if provider in {"aws", "home"}:
        assert meta["processing_provider"] == provider
    else:
        assert "processing_provider" not in meta
    assert "private" not in str(meta)


def test_recovered_run() -> None:
    """Keep the successful run separate from failures and provider probes."""
    run = demo.read(demo.EVALUATION / "hosted.json")
    report = demo.summarize(
        run, CASES, PASSAGES, _args(judgments=demo.EVALUATION / "hosted-judgments.json")
    )
    assert report["successful_latency"] == {
        "n": 18,
        "median_ms": 563.32,
        "p95_ms": 847.39,
    }
    assert report["successful_followup_latency"] == {
        "n": 17,
        "median_ms": 560.10,
        "p95_ms": 608.97,
    }
    assert report["failed"] == []
    assert report["processing_providers"]["unknown"] == 18
    check = report["separate_provider_checks"]["rank_after_run"]
    assert check["processing_provider"] == "home"
    assert check["top"] == run["rank"][0]["top"]
    assert report["hosted_targets"]["original"]["hits_at_5"] == 11
    assert report["hosted_targets"]["extension"]["hits_at_5"] == 6
    assert report["pooled_extension"] == {
        "tfidf": {
            "returned": 6,
            "direct_answer_hits_at_5": 4,
            "precision_at_5": 0.3,
            "ndcg_at_5": 0.5162,
        },
        "minilm": {
            "returned": 6,
            "direct_answer_hits_at_5": 5,
            "precision_at_5": 0.3667,
            "ndcg_at_5": 0.6524,
        },
        "hosted": {
            "returned": 6,
            "direct_answer_hits_at_5": 6,
            "precision_at_5": 0.4333,
            "ndcg_at_5": 0.9003,
        },
    }


def test_lazy_load_can_succeed_then_stop_at_first_failure() -> None:
    """Unloaded health can be followed by a valid search."""
    top = [
        {"rank": i + 1, "sentence": PASSAGES[i], "score": 1 / (i + 1)} for i in range(5)
    ]
    valid = {"model": demo.MODEL, "query": CASES[0]["query"], "top": top}
    replies = [
        _health(),
        ({"status": 200, "ms": 42}, valid),
        ({"status": 502, "ms": 999, "error": "http"}, {}),
        _health(),
    ]
    with (
        patch.object(demo, "fetch", side_effect=replies) as fetch,
        patch.object(demo.time, "sleep"),
    ):
        run = demo.collect(CASES, PASSAGES)
    assert fetch.call_count == 4
    assert run["rank"][0]["top"] == list(range(5))
    result = demo.summarize(run, CASES, PASSAGES, _args())
    assert result["successful_latency"] == {"n": 1, "median_ms": 42, "p95_ms": 42}
    assert result["attempted"] == 2


def test_drift_and_limits() -> None:
    """Do not silently continue after model or corpus drift."""
    meta, health = _health()
    health["model"] = "different"
    with patch.object(demo, "fetch", return_value=(meta, health)) as fetch:
        assert demo.collect(CASES, PASSAGES)["rank"] == []
        with pytest.raises(ValueError):
            demo.collect(CASES * 2, PASSAGES)
        assert fetch.call_count == 1
    with pytest.raises(ValueError, match="corpus"):
        demo.summarize(OBSERVATIONS[0], CASES, PASSAGES[:-1], _args())


def test_new_candidates_require_new_judgments(tmp_path: Path) -> None:
    """Never score an unreviewed hosted result as irrelevant."""
    run = {
        **OBSERVATIONS[0],
        "rank": [
            {"id": c["id"], "ms": 13, "status": 200, "top": [0, 1, 2, 3, c["target"]]}
            for c in CASES
        ],
    }
    path = tmp_path / "blind.json"
    result = demo.summarize(run, CASES, PASSAGES, _args(packet=path))
    assert result["hosted_targets"]["original"]["hits_at_5"] == 12
    assert result["pooled_extension"]["hosted"]["unjudged"] > 0
    packet = demo.read(path)
    assert len(packet) == 6
    assert set(packet[0]) == {"query", "id", "candidates"}
    assert set(packet[0]["candidates"][0]) == {"code", "text"}
    with pytest.raises(ValueError, match="different packet"):
        demo.summarize(
            run, CASES, PASSAGES, _args(judgments=demo.EVALUATION / "judgments.json")
        )
    grades = {
        str(item["id"]): {candidate["code"]: 1 for candidate in item["candidates"]}
        for item in packet
    }
    rated = tmp_path / "rated.json"
    demo.write(rated, {"packet_sha256": demo.digest(packet), "grades": grades})
    reviewed = demo.summarize(run, CASES, PASSAGES, _args(judgments=rated))
    assert reviewed["pooled_extension"]["hosted"]["ndcg_at_5"] == 1


def test_grades_and_duplicates() -> None:
    """Invalid grades fail and a duplicate hit gets no second credit."""
    with pytest.raises(ValueError, match="grade"):
        grades.decode({"1": {"A": True}}, {"1": {"A": 12}})
    labels = {"1": {1: 2, 2: 0, 3: 0, 4: 0}}
    ranks = {"1": {"demo": [1, 1, 2, 3, 4]}}
    assert grades.evaluate([{"id": 1}], ranks, labels, "demo")["precision_at_5"] == 0.2


def test_billing_and_state_require_matched_records() -> None:
    """Verify normalized costs, including a billed failure and excluding it from latency."""
    assert demo.latency(list(range(20, 0, -1))) == {
        "n": 20,
        "median_ms": 10.5,
        "p95_ms": 19,
    }
    run = {
        "start_utc": "run",
        "rank": [
            {"id": 1, "ms": 75, "client_request_id": "a", "top": [1, 2, 3, 4, 5]},
            {"id": 2, "ms": 1000, "client_request_id": "b", "error": "http"},
        ],
    }
    billing = {
        "start_utc": "run",
        "usd_per_million_requests": 0.2,
        "usd_per_gb_second": 0.0000166667,
        "records": {
            "1": {
                "client_request_id": "a",
                "state": "warm",
                "memory_mb": 2048,
                "billed_ms": 500,
            },
            "2": {
                "client_request_id": "b",
                "state": "cold",
                "memory_mb": 2048,
                "billed_ms": 500,
            },
        },
    }
    provider = demo.provider(run, billing)
    assert provider["successful_latency"]["warm"]["median_ms"] == 75
    assert provider["successful_latency"]["cold"]["n"] == 0
    assert provider["gross_lambda_usd_per_1000_attempts"] == 0.016867
    assert provider["gross_lambda_usd_per_1000_successes"] == 0.033733
    run["rank"][0]["processing_provider"] = "home"
    with pytest.raises(ValueError, match="home processing"):
        demo.provider(run, billing)
    del run["rank"][0]["processing_provider"]
    billing["records"]["2"]["client_request_id"] = "wrong"
    with pytest.raises(ValueError, match="request ID"):
        demo.provider(run, billing)
    del billing["records"]["2"]
    with pytest.raises(ValueError, match="verified record"):
        demo.provider(run, billing)
