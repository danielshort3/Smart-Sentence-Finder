# Can readers find the answer in the first five results?

**Keep the lexical baseline and restore hosted search before comparing deployments.**
On six fresh questions MiniLM found one more direct answer than TF-IDF. Each
model missed something the other found. The live service returned no ranked
passages in two attempts, so these offline results cannot establish its quality.

## What happened on the hosted demo

On December 12, 2026 in Denver (December 13 UTC), two ordinary searches asked
what was missing from the jar Alice took from a shelf. The [public demo](https://www.danielshort.me/sentence-demo)
uses the Snowflake Arctic Embed L v2 service. Its health endpoint responded
HTTP 200 before and after each request, with `ready=false` and zero loaded
passages. [Recorded observations](observations.json) include both failures.

| Attempt | Search response | Client time to failure | Ranked passages |
| --- | --- | ---: | ---: |
| First search | HTTP 502 | 120.34 s | 0 |
| One later retry | HTTP 502 | 120.35 s | 0 |

These two attempts cover the same question. They cannot establish a failure
rate for general traffic or identify the cause. A health response confirmed
connectivity only. The probe stopped after the first failure on each run.
The first was a manual request through the same HTTP helper, the second used
the collector after it learned to accept an unloaded preflight.

| Hosted result | Observed value |
| --- | --- |
| Graded relevance | Unavailable. No successful searches. |
| Successful cold and warm median / p95 | Unavailable. No samples or verified invocation states. |
| Gross Lambda cost per 1,000 searches | Unavailable. No matched provider billing records. |

The first recovery check should return five valid passages through the public
route. Correlate failures with service logs before changing any timeouts.
Keep the offline comparison available during outages.

## Offline comparison

| Retriever | Direct answer in top five | Precision@5 including partial evidence | Mean graded nDCG@5 |
| --- | ---: | ---: | ---: |
| TF-IDF | 4/6 | 9/30 (30.0%) | 0.5261 |
| MiniLM L6 v2 | 5/6 | 10/30 (33.3%) | 0.6795 |

The first direct answer's rank shows why both methods deserve testing.

| New question topic | TF-IDF | MiniLM |
| --- | ---: | ---: |
| Invader who brought the mouse | Miss | 3 |
| Dinah's other prey | 5 | 2 |
| Who describes Time as a person | 1 | 1 |
| The Queen during play | 1 | 1 |
| What Alice ate before asking again | Miss | 1 |
| Object on the table | 1 | Miss |

**How the questions and grades were chosen.** A separate AI agent selected
six passages and wrote one question per passage before either baseline
ranked them. [Questions 13–18](questions.json) use zero-based IDs into the
[847 archived passages](../artifacts/snowflake_arctic_v2/sentences.json).
For each question, the pool combined the target and the two
[offline top fives](baselines.json), removing duplicate IDs. The scorer
sorted the IDs, then shuffled with seed 20261212. One other AI reviewer
received only the questions and shuffled, letter-coded candidates. The
display replaced damaged Unicode markers with apostrophes. Ranking used the
raw text. The reviewer assessed each passage on its own, without model
names, retrieval order or target IDs.

The [48 judgments](judgments.json) use 2 for a direct answer, 1 for relevant
but incomplete evidence and 0 for wrong or unrelated text. A hit requires
at least one 2. Precision counts grades 1 or 2 among five. nDCG@5 uses
`(2^grade − 1) / log2(rank + 1)`, divided by the ideal first five grades in
that question's pool. The report averages across questions. A repeated
passage ID earns credit once.

One AI reviewer, six handpicked questions and a small pool leave substantial
uncertainty. Independent human ratings and more varied queries are still
needed before choosing a model. Keep the [original twelve single-target
questions](../retrieval_results.json) separate. Their 10/12 vs 9/12 result
counts one preselected passage per question and uses a different scoring rule.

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
python -m pytest -q
```

To regenerate the local top fives, use the [original environment](../README.md#can-a-reader-find-a-specific-passage)
and pinned MiniLM revision in [retrieval_review.py](../retrieval_review.py).
Set `MINILM_DIR` to the local revision for offline execution. Otherwise
Transformers may download the model. Supply an unused output path.

```sh
python hosted_review.py --local output/rebuilt.json
```

## Repeat after the service recovers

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

A provider operator can match the collector's client request IDs through
proxy traces to [Lambda invocation reports](https://docs.aws.amazon.com/lambda/latest/dg/python-logging.html).
Use `cold` for verified initialization, `warm` for verified runtime reuse and
`unknown` when the state cannot be established. First request order or
`ready=false` alone cannot identify a cold Lambda invocation. Use the optional
billing input only when there is one confirmed billable invocation for each
attempt, including failures. Keep new run files, correlation IDs and provider
records private.

The following hypothetical single-attempt input illustrates the format.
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
