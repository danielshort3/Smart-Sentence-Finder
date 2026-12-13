"""Replay the public Alice ranker or make one bounded, sequential demo run."""

import argparse
import hashlib
import json
import math
import statistics
import time
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

from graded_review import K, Row, decode, evaluate, local_ranks, packet, pool

ROOT = Path(__file__).resolve().parent
EVALUATION = ROOT / "evaluation"
CORPUS = ROOT / "artifacts/snowflake_arctic_v2/sentences.json"
URL = "https://www.danielshort.me/api/demos/smart-sentence/"
MODEL = "Snowflake/snowflake-arctic-embed-l-v2.0"
PROTOCOL = "snowflake-arctic-v2-cls-query-prefix-v1"


def read(path: Path) -> Any:
    """Read a frozen UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def digest(data: Any) -> str:
    """Hash parsed values so checkout line endings do not affect identity."""
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def write(path: Path, value: Any) -> None:
    """Never replace an earlier run."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def fetch(question: str | None = None) -> tuple[Row, Row]:
    """Measure an anonymous API call including setup, transfer and JSON parsing."""
    payload = (
        None if question is None else json.dumps({"query": question, "top": K}).encode()
    )
    request = Request(
        URL + ("health" if question is None else "rank"),
        data=payload,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "Alice-retrieval-evaluation/1.0",
        },
    )
    meta: Row = {}
    if question is not None:
        meta["client_request_id"] = str(uuid4())
        request.add_header("X-Request-Id", meta["client_request_id"])
    body = {}
    start = time.perf_counter()
    try:
        with urlopen(request, timeout=30 if question is None else 130) as response:
            meta["status"] = response.status
            provider_name = response.headers.get("X-Processing-Provider")
            if provider_name in {"aws", "home"}:
                meta["processing_provider"] = provider_name
            if response.status != 200:
                meta["error"] = "unexpected status"
            body = json.load(response)
            if not isinstance(body, dict):
                raise TypeError("Expected object")
    except HTTPError as error:
        meta.update(status=error.code, error="http")
        provider_name = (
            error.headers.get("X-Processing-Provider") if error.headers else None
        )
        if provider_name in {"aws", "home"}:
            meta["processing_provider"] = provider_name
        error.close()
    except (HTTPException, OSError, TypeError, ValueError) as error:
        meta["error"] = type(error).__name__
    meta["ms"] = round(1000 * (time.perf_counter() - start), 2)
    return meta, body


def check_response(
    body: Row, model: str, question: str, passages: list[str]
) -> list[int]:
    """Reject model drift and map exact response text to the first matching index."""
    items = body["top"]
    if body["model"] != model or body["query"] != question or len(items) != K:
        raise ValueError("Unexpected rank response")
    for pos, item in enumerate(items, start=1):
        if item["rank"] != pos or not math.isfinite(item["score"]):
            raise ValueError("Invalid ranking")
    return [passages.index(item["sentence"]) for item in items]


def health(size: int) -> Row:
    """Retain the public model state and accept a lazy first load."""
    meta, data = fetch()
    if not meta.get("error"):
        meta.update(
            {
                key: data.get(key)
                for key in ("ready", "model", "sentences", "encoding_protocol")
            }
        )
        if (
            data.get("status") != "ok"
            or data.get("configured") is not True
            or meta["model"] != MODEL
            or meta["encoding_protocol"] != PROTOCOL
            or type(meta["ready"]) is not bool
            or meta["sentences"] not in ([size] if meta["ready"] else [0, size])
        ):
            meta["error"] = "metadata mismatch"
    return meta


def collect(cases: list[Row], passages: list[str]) -> Row:
    """Run the same readiness check and rank requests as the public demo."""
    if not 1 <= len(cases) <= 18:
        raise ValueError("The probe only supports up to 18 questions")
    run: Row = {
        "start_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": URL,
        "questions_sha256": digest(cases),
        "corpus_sha256": digest(passages),
        "rank": [],
    }
    run["health"] = health(len(passages))
    if run["health"].get("error"):
        return run
    for case in cases:
        time.sleep(1.0)
        start = datetime.now(timezone.utc).isoformat()
        meta, body = fetch(case["query"])
        meta["start_utc"] = start
        meta["id"] = case["id"]
        if not meta.get("error"):
            try:
                meta["top"] = check_response(body, MODEL, case["query"], passages)
            except (KeyError, TypeError, ValueError):
                meta["error"] = "response mismatch"
        run["rank"].append(meta)
        if meta.get("error"):
            break
    run["after"] = health(len(passages))
    return run


def latency(samples: list[float]) -> Row:
    """Use an ordinary median and the nearest-rank 95th percentile."""
    return {
        "n": len(samples),
        "median_ms": round(statistics.median(samples), 2) if samples else None,
        "p95_ms": sorted(samples)[math.ceil(0.95 * len(samples)) - 1]
        if samples
        else None,
    }


def _positive(value: float) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("Expected a finite positive amount")
    return value


def provider(run: Row, billing: Row) -> Row:
    """Join externally verified invocation records. Never infer cost from HTTP time."""
    if not run.get("start_utc") or run["start_utc"] != billing["start_utc"]:
        raise ValueError("Billing records belong to a different run")
    rows = run["rank"]
    records = billing["records"]
    if not rows or set(records) != {str(r["id"]) for r in rows}:
        raise ValueError("Supply one verified record for every attempted question")
    samples: dict[str, list[float]] = {"cold": [], "warm": [], "unknown": []}
    gb_seconds = 0.0
    for row in rows:
        if row.get("processing_provider") == "home":
            raise ValueError("Lambda billing does not describe home processing")
        record = records[str(row["id"])]
        if (
            not row.get("client_request_id")
            or record["client_request_id"] != row["client_request_id"]
        ):
            raise ValueError("Mismatched client request ID")
        state = record["state"]
        if state not in samples:
            raise ValueError("Unknown invocation state")
        if "top" in row:
            samples[state].append(row["ms"])
        gb_seconds += (_positive(record["memory_mb"]) / 1024) * (
            _positive(record["billed_ms"]) / 1000
        )
    total = gb_seconds * _positive(billing["usd_per_gb_second"])
    total += len(rows) * _positive(billing["usd_per_million_requests"]) / 1_000_000
    successes = sum(map(len, samples.values()))
    return {
        "successful_latency": {
            state: latency(times) for state, times in samples.items()
        },
        "gross_lambda_usd_per_1000_attempts": round(total * 1000 / len(rows), 6),
        "gross_lambda_usd_per_1000_successes": round(total * 1000 / successes, 6)
        if successes
        else None,
    }


def summarize(
    run: Row, cases: list[Row], passages: list[str], args: argparse.Namespace
) -> Row:
    """Replay an archived run. Suppress incomparable or incompletely judged scores."""
    if (
        run["questions_sha256"] != digest(cases)
        or run["corpus_sha256"] != digest(passages)
        or run["endpoint"] != URL
    ):
        raise ValueError("Different corpus, questions or endpoint")
    rows = run["rank"]
    if [row["id"] for row in rows] != [case["id"] for case in cases][: len(rows)]:
        raise ValueError("Unexpected question order")
    good = {row["id"]: row for row in rows if "top" in row}
    for row in good.values():
        if (
            row.get("status") != 200
            or row.get("error")
            or len(row["top"]) != K
            or any(
                type(index) is not int or not 0 <= index < len(passages)
                for index in row["top"]
            )
        ):
            raise ValueError("Invalid captured ranking")
    if good and (
        run["health"]["model"] != MODEL
        or run["health"]["encoding_protocol"] != PROTOCOL
    ):
        raise ValueError("Different hosted model or protocol")
    extension = [case for case in cases if case["group"] == "extension"]
    ranks = read(EVALUATION / "baselines.json")
    # Archived letter grades refer to the original offline pool. New packets
    # must include any additional hosted candidates and get their own grades.
    offline = pool(extension, ranks)
    for case in extension:
        if case["id"] in good:
            ranks[str(case["id"])]["hosted"] = good[case["id"]]["top"]
    if args.packet:
        review = packet(extension, passages, pool(extension, ranks))
        write(args.packet, review)
        print("Packet SHA-256", digest(review))
    mapping = pool(extension, ranks) if args.judgments else offline
    blind = packet(extension, passages, mapping)
    reviewed = read(args.judgments or EVALUATION / "judgments.json")
    if reviewed["packet_sha256"] != digest(blind):
        raise ValueError("Judgments refer to a different packet")
    labels = decode(reviewed["grades"], mapping)
    targets = {}
    for group in ("original", "extension"):
        subset = [c for c in cases if c["group"] == group]
        n = sum(c["id"] in good for c in subset)
        hits = sum(
            c["target"] in good[c["id"]]["top"] for c in subset if c["id"] in good
        )
        targets[group] = {
            "returned": n,
            "planned": len(subset),
            "hits_at_5": hits if n == len(subset) else None,
        }
    return {
        "date_utc": run.get("start_utc", run.get("date_utc")),
        "health": run["health"],
        "after": run.get("after"),
        "attempted": len(rows),
        "failed": [r for r in rows if "top" not in r],
        "successful_latency": latency([r["ms"] for r in good.values()]),
        "successful_followup_latency": latency(
            [r["ms"] for r in rows[1:] if "top" in r]
        ),
        "separate_provider_checks": run.get("provider_checks"),
        "processing_providers": {
            name: sum(r.get("processing_provider", "unknown") == name for r in rows)
            for name in ("aws", "home", "unknown")
        },
        "provider": provider(run, read(args.billing)) if args.billing else None,
        "hosted_targets": targets,
        "pooled_extension": {
            name: evaluate(extension, ranks, labels, name)
            for name in ("tfidf", "minilm", "hosted")
        },
    }


def main() -> None:
    """Replay by default. Only --collect performs hosted inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--collect", type=Path, help="Live run. Supply an unused output path."
    )
    mode.add_argument("--replay", type=Path, help="Replay a single captured run.")
    mode.add_argument(
        "--local", type=Path, help="Rebuild the offline top fives to a new file."
    )
    grading = parser.add_mutually_exclusive_group()
    grading.add_argument("--packet", type=Path, help="Write a new blind review packet.")
    grading.add_argument(
        "--judgments", type=Path, help="Score grades for this run's packet."
    )
    parser.add_argument(
        "--billing", type=Path, help="Verified Lambda records for this run."
    )
    args = parser.parse_args()
    if (args.judgments or args.billing) and not args.replay:
        parser.error("Use --replay to select the matching run.")
    cases = read(EVALUATION / "questions.json")
    passages = read(CORPUS)
    extension = [c for c in cases if c["group"] == "extension"]
    if args.packet and not args.replay:
        if args.collect or args.local:
            parser.error("Export a packet separately, after collecting results.")
        mapping = pool(extension, read(EVALUATION / "baselines.json"))
        review = packet(extension, passages, mapping)
        write(args.packet, review)
        print("Packet SHA-256", digest(review))
        return
    if args.local:
        ranks = local_ranks(extension, passages)
        write(args.local, ranks)
        if ranks != read(EVALUATION / "baselines.json"):
            raise SystemExit(
                "Ranks differ from the reviewed version. Review a fresh packet."
            )
        print("Offline ranks match.")
        return
    if args.collect:
        if args.collect.exists() or not args.collect.parent.is_dir():
            parser.error("Choose an unused output path in an existing directory.")
        run = collect(cases, passages)
        write(args.collect, run)
        runs = [run]
    elif args.replay:
        runs = [read(args.replay)]
    else:
        runs = read(EVALUATION / "observations.json")
    reports = [summarize(run, cases, passages, args) for run in runs]
    if not args.collect and not args.replay:
        args.judgments = EVALUATION / "hosted-judgments.json"
        reports.append(
            summarize(read(EVALUATION / "hosted.json"), cases, passages, args)
        )
    print(json.dumps(reports, indent=2))
    if args.collect and (
        len(run["rank"]) != len(cases)
        or run["rank"][-1].get("error")
        or run["after"].get("error")
    ):
        raise SystemExit("Incomplete run. Inspect the recorded status.")


if __name__ == "__main__":
    main()
