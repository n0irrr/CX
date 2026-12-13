# Cloud-Native Commissioning Data Pipeline (AWS)

Event-driven AWS pipeline that validates, classifies and reports on data centre commissioning (Cx) issue logs: the equipment, contractor and manufacturer issues raised while bringing new capacity online. It runs on synthetic issue logs modelled on real Cx workflows (see [Data](#data)).

Upload a CSV of issues and the pipeline validates every row, quarantines bad records with a reason, classifies each issue's root cause (cheap rules first, then a choice of Amazon Bedrock, an in-Lambda machine learning model, or both), and makes everything queryable in Athena behind a Streamlit dashboard. Both Lambdas ship through CodeDeploy canary releases with alarm-based automatic rollback.

```mermaid
flowchart LR
    U[CSV upload] --> R[(S3 raw/)]
    R -->|ObjectCreated| V[Validator Lambda]
    V --> C[(S3 clean/)]
    V --> Q[(S3 quarantine/)]
    C -->|ObjectCreated| K[Classifier Lambda]
    K -->|rule misses: llm mode, or low-confidence in hybrid| B[Bedrock]
    K -.->|ml and hybrid modes| M[TF-IDF + logistic regression, in-process]
    K --> E[(S3 enriched/)]
    E --> A[Athena]
    Q --> A
    A --> D[Streamlit dashboard]
```

![Streamlit dashboard: KPIs, issues by root cause, open issues by equipment and severity](docs/img/dashboard-top.png)

<details><summary>Dashboard tables: days to close by contractor, quarantine reasons, classification method</summary>

![Dashboard tables](docs/img/dashboard-tables.png)

</details>

## Design

| Concern | Approach |
|---|---|
| Validation | Schema, required fields, ID format, allowed values, date parsing and ordering, status/closure consistency, notes length, duplicate IDs. Bad rows go to `quarantine/` with machine-readable reasons; a file missing columns is quarantined whole rather than crashing. |
| Error handling | Lambda retries a failed run twice, then sends the event to an SQS dead-letter queue (one per function); Bedrock calls use adaptive client retries on throttling; malformed LLM output falls back to the ML model's guess (hybrid mode) or `unclassified` instead of failing the batch. |
| Cost | Keyword rules classify about 73% of generated issues for free (29% of the hand-written evaluation set, see below); only ambiguous notes reach Bedrock, batched 20 per call (up to 4 calls in flight per file) with short structured JSON output. Hybrid mode cuts Bedrock traffic by about two thirds by letting a local model label the notes it is confident about; ML mode removes Bedrock entirely. Athena uses partition projection and a 1 GB per-query scan cutoff. Optional AWS Budgets alert. |
| Release safety | Each Lambda has a `live` alias. CodeDeploy shifts 10% of traffic to a new version for 5 minutes, then 100%; a CloudWatch errors alarm on the alias triggers automatic rollback. Before any classifier traffic shifts, a quality gate Lambda scores the new version on 20 labelled notes and fails the deployment below 80% accuracy, catching releases that run cleanly but classify badly. |
| Observability | Both functions emit CloudWatch Embedded Metric Format counts (valid, quarantined, classified by rules / ML / LLM / fallback, tagged with model and mode). An SNS topic emails alerts when a release trips its errors alarm, when events land in a dead-letter queue, or when more than 5% of uploaded rows are quarantined in a 5-minute window. |
| Infrastructure | AWS CDK (Python); S3 is private, encrypted, SSL-only. GitHub Actions runs lint, 97 tests (including a fault-injected stream soak test and a ground-truth stress run of the batch path) and `cdk synth` on every push; an optional deploy job (after tests and synth pass) uses OIDC and is off by default. |

Root-cause categories: `equipment_defect`, `installation_workmanship`, `design_issue`, `controls_integration`, `documentation`.

## Evaluation

`eval/labelled_notes.csv` holds 70 labelled notes (14 per category), written independently of the generator templates so the rules are not graded on the text they were written from.

```bash
PYTHONPATH=src/classifier python scripts/evaluate.py          # rules only, no AWS needed
PYTHONPATH=src/classifier python scripts/evaluate.py --llm    # rule misses go to Bedrock; reports tokens and cost per 1,000 issues
PYTHONPATH=src/classifier python scripts/evaluate.py --mode ml                # rule misses go to the local ML model, no AWS needed
PYTHONPATH=src/classifier python scripts/evaluate.py --mode hybrid --llm      # ML model, Bedrock only below 60% confidence
```

| Mode | Accuracy | Rules coverage | Rules precision | Cost per 1,000 issues |
|---|---|---|---|---|
| Rules only | 27% | 29% | 95% | $0 |
| Rules + Nova Micro | 79% | 29% | 95% | ~$0.005 |
| Rules + Nova Lite | 93% | 29% | 95% | ~$0.007 |
| **Rules + Nova 2 Lite** (default) | **93-94%** | 29% | 95% | ~$0.056 |
| Rules + ML model | 86% | 29% | 95% | $0 (Lambda compute only) |
| Rules + ML + Nova 2 Lite (hybrid) | pending live run (ceiling 97%) | 29% | 95% | ~$0.02 (estimated: 32% of LLM-mode Bedrock traffic) |

Costs use ap-southeast-1 on-demand token prices; model accuracy varies by about one note between runs, and with 70 notes each figure carries roughly ±6 points of uncertainty. The rules are precise but narrow: on realistic phrasing most issues fall through to the model, so the free share is far lower than on synthetic data. Nova Lite matches Nova 2 Lite within one note at an eighth of the cost; switch with `-c model_id=apac.amazon.nova-lite-v1:0`.

### ML classifier

A classic text classifier, selectable with `-c classifier=ml` or `-c classifier=hybrid`, that labels the notes the rules miss without calling Bedrock.

| Step | Approach |
|---|---|
| Training data | `scripts/build_training_set.py` composes 4,000 labelled notes (800 per category) from per-category templates and shared vocabulary: 20 equipment types, varied site tags, shorthand, context clauses and typos. It never reads the evaluation set, and `train_ml.py` drops any exact duplicate of an evaluation note, so the 70 hand-written notes stay a held-out test. |
| Model | scikit-learn: word 1-2 gram and character 3-5 gram TF-IDF (sublinear term frequency), multinomial logistic regression. Trains in seconds on a laptop. |
| Packaging | `train_ml.py` exports vocabulary, IDF weights and coefficients to a 0.9 MB `model.json`; `ml_model.py` reimplements the analysers and softmax in plain Python, so the Lambda ships with no numpy, scipy or scikit-learn (no layer or container image) and loads the model in about 20 ms. A test checks its probabilities match scikit-learn's to 1e-6. |
| Inference | About 0.1 ms per note in-process, versus a network round trip and per-token charge for Bedrock. |
| Hybrid routing | The ML label is kept when the model's probability is at least 0.6 (`-c ml_min_confidence`); below that the note goes to Bedrock, and if Bedrock returns nothing usable the ML label is used instead of `unclassified`. |
| Release safety | ML and hybrid releases go through the same pre-traffic quality gate (rules + ML scores 95% on its 20 samples). |

On the evaluation set the ML model alone scores 83%, and 86% behind the rules. Its errors are mostly design and controls issues read as equipment defects, the classes whose real-world phrasing differs most from templated text. In hybrid mode 16 of the 70 notes (23%) fall below the confidence threshold and go to Bedrock, against 50 (71%) in LLM mode; the 54 the rules and model keep are 96% correct (52 of 54). The threshold was picked on this same evaluation set, so treat the hybrid figure as optimistic until it is checked on fresh notes.

Retrain after changing the templates, or on real labelled notes when available:

```bash
PYTHONPATH=scripts python scripts/train_ml.py                       # synthetic set, writes src/classifier/model.json
PYTHONPATH=scripts python scripts/train_ml.py --train labelled.csv  # your own notes,category CSV
```

The training data is the limiting factor: with no real issue logs, the model only knows the phrasing in the templates. The next step would be distillation: have Nova label a few thousand real or paraphrased notes and train on those, so the cheap model learns the expensive one's judgement. SageMaker was considered and rejected for serving: a real-time endpoint bills around the clock (roughly $40 a month for the smallest instance) for a model that runs in under a millisecond inside the existing Lambda.

## Stress testing the batch path

`scripts/stress_data.py` generates large, deliberately messy issue logs together with a manifest of what a correct pipeline should do with every line: the exact quarantine reasons for a bad row, and the true root cause for a clean one. `scripts/stress_test.py` runs the real validator and classifier against those files and checks every decision against the manifest.

| Mess | Examples |
|---|---|
| Row level (20% of volume rows by default) | Padded values, enum case (`OPEN`, `ups`), unknown statuses, malformed IDs, five date formats, `NULL`/`N/A`/`TBC` close dates, closure conflicts, blank required fields, rows cut short, unquoted commas spilling into an extra column, exact duplicates and ID collisions, notes at and over the 2,000-character limit, quotes, embedded newlines, emoji and CJK text, NUL bytes, spreadsheet formulas and a prompt injection |
| File level | UTF-8 BOM with CRLF, reordered columns, header only, empty file, title-case headers, semicolon delimiter, a missing column, and an Excel-style cp1252 export |

```bash
PYTHONPATH=scripts python scripts/stress_data.py --rows 50000 --chunks 5    # writes data/stress/
python scripts/stress_test.py local                                          # in memory, ML mode, no AWS
AWS_PROFILE=cx python scripts/stress_test.py live --only volume_01 excel_cp1252 # deployed stack
```

Local mode also reports peak memory and an estimate of each run against the Lambda limits (256 MB, which buys about a seventh of a vCPU, so roughly 7x local time), and projects Bedrock calls, cost and duration for LLM and hybrid modes. Live mode uploads the files to `raw/`, waits for `clean/`, `quarantine/` and `enriched/`, compares counts and reasons with the manifest, reports end-to-end latency, checks the dead-letter queues, and deletes what it uploaded unless given `--keep`. It reads the deployed classifier mode from the stack and refuses to run when the projected Bedrock spend is above `--max-cost` (default $0.50).

What the first runs found (10 December 2026):

- **Excel exports crashed the validator.** A cp1252-encoded CSV (Excel's default "CSV" on Windows) raised `UnicodeDecodeError`, so Lambda would retry twice and dead-letter the file. The validator now falls back to cp1252, then latin-1.
- **Unquoted commas silently truncated notes.** A comma in unquoted notes split them into an extra column that `csv.DictReader` set aside, so the row passed with half its notes. Rows with surplus cells are now quarantined as `schema:extra_fields`.
- **File size limits.** With both fixes, 300,000 rows (54 MB) were processed with every quarantine decision matching the manifest, but the validator peaked at about 980 MB of Python heap, far over its 256 MB. Memory grows about 3.3 KB per row, so keep files under roughly 50,000 rows at the current setting. In LLM mode the classifier is the tighter limit: about 23% of generated rows miss the rules, and at an assumed 3 s per 20-note Bedrock call with 4 in flight, a file over roughly 30,000 rows would pass its 5-minute timeout, and each retry re-sends the whole file to Bedrock. The fix would be for the validator to split `clean/` output into fixed-size parts so classifier runs stay short and run in parallel.

Live run on the deployed stack (ap-southeast-1, LLM mode with Nova 2 Lite, 13 December 2026): 9 files, 5,900 rows. Every file matched its manifest: 4,256 of 5,000 volume rows clean and 744 quarantined with the expected reasons, all five malformed files quarantined whole, and the BOM/CRLF, reordered-column and cp1252 files fully processed. The 5,000-row file took 144 s from upload to enriched output (3,145 rows classified by rules, 1,110 by Nova, 1 left `unclassified` where Nova returned no usable label); the 200-row files took about 8 s. No dead letters; projected Bedrock cost $0.16.

## Streaming telemetry (optional)

Issue logs arrive in batches, but commissioning also produces a continuous stream: BMS trend data from CRAHs and chillers during functional and integrated systems testing. With `-c streaming=true` the stack adds a second, always-on path that ingests simulated sensor readings and turns sustained out-of-spec readings into Cx issues, which then flow through the batch pipeline above like any uploaded issue.

```mermaid
flowchart LR
    P[Sensor simulator] -->|PutRecords, key = equipment tag| K[Kinesis stream]
    K -->|batches of 100, 1 s window| T[Telemetry Lambda]
    T <--> S[(DynamoDB sensor state)]
    T --> TS[(S3 telemetry/)]
    T --> TQ[(S3 telemetry-quarantine/)]
    T -->|5 consecutive out-of-spec readings| R[(S3 raw/ issue CSV)]
    R --> V[Validator and classifier]
    K -. retries exhausted .-> D[SQS dead-letter queue]
```

| Concern | Approach |
|---|---|
| Ordering | Partition key is the equipment tag, so each sensor's readings stay in order on one shard. |
| Bad records | Malformed JSON, missing fields, non-numeric or physically impossible values go to `telemetry-quarantine/` with reasons and never fail the batch, so one poison record cannot block a shard. |
| Partial failures | The consumer reports the lowest sequence number it could not commit (`ReportBatchItemFailures`), writes only the records before it, and Lambda retries from there. Up to 10 retries with batch bisection, then batch metadata goes to an SQS dead-letter queue (records stay replayable from the stream for 24 hours). |
| Idempotency | Output keys are derived from shard and first sequence number, so a retried batch overwrites rather than duplicates. Per-sensor state carries a timestamp watermark and is written with a conditional update, so replays and producer duplicates never double count; an issue's ID and key are derived from the excursion's start, so it is raised once even if the state write after it fails. |
| Producer | Batches up to 500 records per `PutRecords` and resends only the entries Kinesis rejected, with jittered backoff. |
| Observability | Per-batch metrics for readings, quarantined, duplicates, issues raised, retried records and end-to-end latency (event time to processing, as a distribution for p50/p99). Alarms on iterator age above 60 s for 3 minutes and on dead letters, both to the alerts topic. Athena tables `telemetry` and `telemetry_quarantine`. |

### Testing the stream

The load test runs the real consumer against either an in-memory Kinesis that mimics an event source mapping (shard routing, checkpoints, retry from the reported failure, dead-lettering) or the deployed stack. It injects bad records, producer duplicates, throttled puts and failing consumer writes, then checks the output against the simulator's ground truth: every valid reading stored (or accounted for in the dead-letter queue), every bad record quarantined, and exactly one issue per sustained excursion.

```bash
export PYTHONPATH=src/telemetry:scripts
python scripts/stream_loadtest.py local --duration 600 --sensors 50 --fail-rate 0.2 --throttle-rate 0.05 --shards 2
python scripts/stream_loadtest.py live --duration 300 --sensors 20 --hz 2           # after deploying with streaming
python scripts/stream_loadtest.py live --duration 300 --fail-rate 0.2               # same, with 20% of consumer writes failing
```

Local run, 10 simulated minutes of 50 sensors (30,265 records) with 5% of puts throttled and 20% of consumer writes failing: 1,630 throttled puts resent with none dropped, 478 of 948 batches partially failed and were retried, none dead-lettered, all 29,386 valid readings stored with no retry duplicates, all 614 bad records quarantined, and 84 issues raised for 84 excursions. Live mode additionally reports throughput, latency percentiles and maximum iterator age from CloudWatch. A smaller version of the local run is part of the test suite.

Live run on the deployed stack (ap-southeast-1, 7 December 2026, one shard, 20 sensors): 5 minutes at 2 Hz put 11,247 records with no throttling; end-to-end latency p50/p90/p99 was 1.2/2.0/2.4 s (the 1 s batching window is most of it) and maximum iterator age 2.6 s. All 10,888 valid readings stored, all 252 bad records quarantined, 27 issues for 27 qualifying excursions. With 20% of consumer writes failing, 2,670 records were retried and still none were lost, all 142 bad records were quarantined and 13 of 13 issues raised, with iterator age peaking at 3.2 s. Deduplication is per batch: a producer duplicate that lands in a later batch is stored twice in `telemetry/` (1 of 107 and 2 of 68 in these runs) but never double counted toward an excursion, so dedupe on `reading_id` in Athena where exact counts matter.

### Streaming cost

Streaming is off by default because a provisioned shard bills by the hour whether or not data flows: about $0.02 per shard-hour (roughly $13 a month left running), plus a small per-million PUT charge. Deploy it for a test session and remove it afterwards with a normal `cdk deploy` (without the flag). Lambda's polling of the stream is free; DynamoDB is on-demand and only written when a sensor's excursion state changes. SQS was considered and rejected: it has no replay and no per-key ordering, both of which the excursion logic relies on.

## Layout

```
app.py, cdk.json          CDK entry point and config
infra/stack.py            All infrastructure
src/validator/            Validator Lambda
src/classifier/           Classifier Lambda: rules, then Bedrock, the ML model, or both
src/quality_gate/         Pre-traffic accuracy check for classifier releases
src/telemetry/            Kinesis consumer for streamed BMS telemetry (optional)
scripts/generate_data.py  Synthetic issue log generator
scripts/evaluate.py       Accuracy and cost against eval/labelled_notes.csv
scripts/build_training_set.py  Synthetic labelled notes for the ML model
scripts/train_ml.py       Train the ML model and export it to src/classifier/model.json
scripts/stream_producer.py  Synthetic BMS sensor stream into Kinesis
scripts/stream_loadtest.py  Load and fault test for the stream, in memory or against AWS
scripts/stress_data.py    Messy, high-volume issue logs with a ground-truth manifest
scripts/stress_test.py    Stress test of the batch path, in memory or against AWS
eval/labelled_notes.csv   Labelled evaluation notes
dashboard/app.py          Streamlit dashboard on Athena
tests/                    Unit tests and CDK template assertions
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
python scripts/generate_data.py --rows 500 --bad-rate 0.05
```

Tests need Node.js installed (the CDK library uses it under the hood).

## Deploy

Prerequisites: an AWS account, AWS CLI configured, Node.js, and `npm install -g aws-cdk`.

1. **Check Bedrock model access** for your account and region (new accounts may need AWS to approve Bedrock first). The default model is Amazon Nova 2 Lite through its global inference profile (`global.amazon.nova-2-lite-v1:0`); any Bedrock Converse model works via `-c model_id=<id>` (Claude 5 models are called at low effort). To skip Bedrock entirely and run at zero model cost, deploy with `-c llm_enabled=false`: ambiguous issues are then marked `unclassified` and the classifier gets no Bedrock permissions. Better still at zero model cost, `-c classifier=ml` labels them with the bundled ML model; `-c classifier=hybrid` uses the ML model and sends only low-confidence notes to Bedrock.
2. Bootstrap once: `cdk bootstrap`
3. Deploy, with a budget alert and pipeline alerts: `cdk deploy -c budget_email=you@example.com -c budget_usd=10 -c alert_email=you@example.com` (confirm the SNS subscription email AWS sends)
4. Note the `BucketName` output, then upload data:
   ```bash
   aws s3 cp data/issues_YYYYMMDD.csv s3://<BucketName>/raw/
   ```
5. Run the dashboard:
   ```bash
   pip install -r dashboard/requirements.txt
   streamlit run dashboard/app.py
   ```

Tear down with `cdk destroy` (the bucket and its contents are deleted).

### Seeing a canary rollback

Change anything in `src/validator/validator.py` and redeploy: CodeDeploy runs the canary, visible under CodeDeploy > Deployments. To watch a rollback, make the handler raise an exception, deploy, then upload a CSV during the 5-minute window. The errors alarm fires and traffic returns to the previous version.

Measured on the live stack: a deliberately failing classifier received 10% of traffic, 4 of 40 invocations hit it and failed, the errors alarm fired about a minute after the first error, and CodeDeploy moved the `live` alias back to the previous version 10 seconds later: about 70 seconds from first error to full rollback, with no manual action. CloudFormation then reverted the stack. The errors alarm only catches crashing releases; the quality gate (added after this run) covers releases that run cleanly but label issues wrongly. Its 20 samples come from the evaluation set, so it is a regression check rather than an independent accuracy measure.

![CodeDeploy history: canary succeeded, broken release stopped, automatic rollback succeeded](docs/img/codedeploy-history.png)

Bottom to top: the successful canary, the broken release stopped by the alarm, and the rollback deployment CodeDeploy triggered automatically, which put `live` back on the previous version in 2 seconds.

| Canary stopped by the alarm | Errors alarm | Stack reverted |
|---|---|---|
| ![CodeDeploy deployment stopped by alarm, traffic back at 100% original](docs/img/codedeploy-rollback.png) | ![Classifier errors alarm spike](docs/img/errors-alarm.png) | ![CloudFormation UPDATE_ROLLBACK_COMPLETE](docs/img/stack-rollback.png) |

### CI deploys

The `deploy` job runs on pushes to `main` only when the repository variable `DEPLOY_ENABLED` is `true`. It assumes an IAM role via GitHub OIDC; store the role ARN in the `AWS_DEPLOY_ROLE_ARN` secret and create a `production` environment for manual approval.

## Live results

Deployed with `cdk deploy` to ap-southeast-1 (Singapore) on 18 October 2026, with Nova 2 Lite as the model. A 500-row synthetic file at a 5% bad rate went from upload to enriched output in about 17 seconds: 481 rows classified (73% by rules, the rest by Nova, none left unclassified) and 19 quarantined (3.8%), most often for duplicate IDs, invalid IDs and open issues with a close date. Dashboard queries scanned about 227 KB each.

## Cost

At demo scale (a few thousand issues a month) the running cost is cents: Lambda and S3 sit within the free tier, Athena scans kilobytes, and only the ambiguous minority of issues reach Bedrock (fewer still in hybrid mode, none in ML mode). Set the budget alert anyway.

## Data

All data is synthetic: pipeline input is generated by `scripts/generate_data.py`, the ML training notes by `scripts/build_training_set.py`, and the evaluation notes in `eval/` were written for this project. Sites, manufacturers and contractors are fictional. The generator deliberately injects malformed rows (bad enums, invalid dates, closed-before-opened, duplicates) to exercise validation.
