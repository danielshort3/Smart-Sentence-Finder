# Can readers find the answer in the first five results?

**Keep Snowflake in the evaluation, with a lexical baseline and a recovery check.**
In one run of 18 searches through the [public demo](https://www.danielshort.me/sentence-demo)
the hosted model returned 17 designated passages in the top five and 16
in first place. Two earlier attempts failed after about two minutes each.
A health check alone would have missed those failures.

## Hosted service, December 12, 2026 in Denver

The [successful run](hosted.json) used Snowflake Arctic Embed L v2 against
847 Alice passages. The service reported ready before and after the run.
All 18 requests returned five valid results.

| Sample | Count | Client median | Client p95 |
| --- | ---: | ---: | ---: |
| All successful searches in this run | 18 | 563.32 ms | 847.39 ms |
| Follow-ups after the first search | 17 | 560.10 ms | 608.97 ms |

The second row is a subset. The first request took 847.39 ms. The p95 in
both rows equals the slowest sample. Timings include network setup, basic
header logging and JSON parsing. The client cannot establish worker reuse
or initialization. A verified cold versus warm comparison remains open.

The `X-Processing-Provider` header reported `home` on a concurrent health
check and a separate repeat of question 1 just after the run. That repeat
returned the same five passages in 592.96 ms. Both checks are recorded
separately and excluded from the table. The collector initially retained
only the presence of this header for the 18 searches. The updated collector
records the provider per response. Actual cost per 1,000 searches remains
unknown without matched resource and billing data. A Lambda price estimate
would be inappropriate for a home-served request.

**Earlier failures.** At about 03:40 UTC on December 13, two attempts to
find what was missing from Alice's jar returned HTTP 502 in
[120.34 and 120.35 seconds](observations.json). The health endpoint responded
HTTP 200 with `ready=false` and zero loaded passages before and after each
attempt. The first was a manual call through the same HTTP helper, the
second used the collector after it learned to accept an unloaded preflight.
Both probes stopped on failure. The successful run began at 04:22 UTC.
The public responses cannot establish the cause, whether a provider changed
or the failure rate for general traffic.

## Relevance

For the [original twelve target lookups](questions.json) the hosted model
found 11/12, compared with [10/12 for MiniLM and 9/12 for TF-IDF](../retrieval_results.json).
Snowflake missed the passage about the rabbit blowing a trumpet before reading
the charge. It found all six additional targets. A second test below gives
credit for other passages that answer the same question.

| Retriever | Direct answer in top five | Precision@5 including partial evidence | Mean graded nDCG@5 |
| --- | ---: | ---: | ---: |
| Hosted Snowflake | 6/6 | 13/30 (43.3%) | 0.9003 |
| Offline MiniLM L6 v2 | 5/6 | 11/30 (36.7%) | 0.6524 |
| Offline TF-IDF | 4/6 | 9/30 (30.0%) | 0.5162 |

The first direct answer's rank shows why both offline methods deserve testing.

| New question topic | Snowflake | MiniLM | TF-IDF |
| --- | ---: | ---: | ---: |
| Invader who brought the mouse | 1 | 3 | Miss |
| Dinah's other prey | 1 | 2 | 5 |
| Who describes Time as a person | 1 | 1 | 1 |
| The Queen during play | 1 | 1 | 1 |
| What Alice ate before asking again | 1 | 1 | Miss |
| Object on the table | 2 | Miss | 1 |

**How the questions and grades were chosen.** A separate AI agent selected
six passages and wrote one question per passage before ranking.
[Questions 13–18](questions.json) use zero-based IDs into the
[847 archived passages](../artifacts/snowflake_arctic_v2/sentences.json).
For each question, the pool combined the target, [two offline top fives](baselines.json)
and [hosted top five](hosted.json), removing duplicate IDs. The scorer
sorted the IDs, then shuffled with seed 20261212. A blinded AI reviewer
received only questions and shuffled, letter-coded candidates. The
display replaced damaged Unicode markers with apostrophes. Ranking used the
raw text. The reviewer assessed each passage on its own, without model
names, retrieval order or target IDs.

The [58 judgments](hosted-judgments.json) use 2 for a direct answer, 1 for
relevant but incomplete evidence and 0 for wrong or unrelated text. A hit
requires at least one 2. Precision counts grades 1 or 2 among five.
nDCG@5 uses `(2^grade − 1) / log2(rank + 1)`, divided by the ideal first
five grades in that question's pool. Scores are averaged across questions.
A repeated passage ID earns credit once.

An [earlier 48-pair review](judgments.json) covered only the offline models.
Its mean nDCG@5 was 0.6795 for MiniLM and 0.5261 for TF-IDF. The larger
comparison uses fresh grades on the whole union, so all three models share
a single reference. One AI reviewer per pool, six handpicked questions and
a small candidate set leave substantial uncertainty. Collect independent
human ratings and more varied queries before choosing a deployment.

## Replay without network access

Run from the repository root using Python 3.10 or newer. The default command
recomputes the report from the committed observations, ranks and grades
with the standard library. Export the original packet to compare the
letter-coded judgments to the text. Use the ignored `output` directory
for local files. The tests use pytest and stub the HTTP calls.

```sh
python hosted_review.py
mkdir output
python hosted_review.py --packet output/original.json
python hosted_review.py --replay evaluation/hosted.json --packet output/union.json
python hosted_review.py --replay evaluation/hosted.json --judgments evaluation/hosted-judgments.json
python -m pytest -q
```

To regenerate the local top fives, use the [original environment](../README.md#can-a-reader-find-a-specific-passage)
and pinned MiniLM revision in [retrieval_review.py](../retrieval_review.py).
Set `MINILM_DIR` to the local revision for offline execution. Otherwise
Transformers may download the model. Supply an unused output path.

```sh
python hosted_review.py --local output/rebuilt.json
```

## Repeat a live run

Only `--collect` sends inference requests. It uses the public site proxy and
only the [18 fixed Alice questions](questions.json), in order, one at a
time with a one-second pause. It checks the model and encoding protocol,
requires five finite ranked scores and maps exact passage text to the first
matching corpus ID. One text occurs twice in the archive. A transport,
HTTP or response error stops the run and leaves a diagnostic file. There
are no automatic retries or forced cold starts.

```sh
python hosted_review.py --collect output/run.json
python hosted_review.py --replay output/run.json
python hosted_review.py --replay output/run.json --packet output/blind.json
```

[Scoring](../graded_review.py) withholds incomplete results and flags any
unjudged hosted candidates. For a new pool, give only `blind.json` and the
rubric to an independent reviewer. Save a separate `rated.json` in the
[archived format](judgments.json), using the printed packet SHA-256 and a
grade for every letter. The replay checks this hash and rescores all three
retrievers against the same pool.

```sh
python hosted_review.py --replay output/run.json --judgments output/rated.json
```

## Measure latency and gross cost

[The collector](../hosted_review.py) times each client request through JSON
parsing, including connection setup. Successful searches get a sample count,
median and nearest-rank p95. For fewer than 20 samples the p95 is the maximum.
Use a larger natural traffic sample for a dependable tail estimate. Failed
request times and health checks stay separate.

For home processing, estimate cost from a measured energy and hardware budget
for a known interval, plus any metered service charges. Allocate only the
share attributable to search and multiply by 1,000 divided by completed
searches over that same interval. The public headers provide no such data.

For a future **AWS-only** run, a provider operator can match the collector's client request IDs through
proxy traces to [Lambda invocation reports](https://docs.aws.amazon.com/lambda/latest/dg/python-logging.html).
Use `cold` for verified initialization, `warm` for verified runtime reuse and
`unknown` when the state cannot be established. First request order or
`ready=false` alone cannot identify a cold Lambda invocation. Use the optional
billing input only when there is one confirmed billable invocation for each
attempt, including failures. Keep new run files, correlation IDs and provider
records private.

The following hypothetical AWS single-attempt input illustrates the format.
Replace the identifiers, state, billed duration, memory and region-specific
[rates](https://aws.amazon.com/lambda/pricing/). The records use question IDs.

```json
{
  "start_utc": "copy from run.json",
  "usd_per_gb_second": 0.0000166667,
  "usd_per_million_requests": 0.20,
  "records": {
    "1": {
      "client_request_id": "copy from rank entry after matching traces",
      "state": "warm",
      "memory_mb": 2048,
      "billed_ms": 500
    }
  }
}
```

```sh
python hosted_review.py --replay output/run.json --billing output/billing.json
```

The example would cost **$0.016867 per 1,000 attempts** at those illustrative
rates. Multiply billed seconds by configured MB / 1024 and the GB-second
price, add request charges, then scale the total to 1,000 attempts. The
second estimate divides the same total by successful requests and scales
to 1,000, including the cost of failures. It remains undefined with no
successes. Both exclude health checks, free allowances, discounts, proxy,
storage, logging and network costs. HTTP elapsed time cannot substitute for
billed duration.
