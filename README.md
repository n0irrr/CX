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
| Infrastructure | AWS CDK (Python); S3 is private, encrypted, SSL-only. GitHub Actions runs lint, 94 tests and `cdk synth` on every push; an optional deploy job (after tests and synth pass) uses OIDC and is off by default. |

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

## Layout

```
app.py, cdk.json          CDK entry point and config
infra/stack.py            All infrastructure
src/validator/            Validator Lambda
src/classifier/           Classifier Lambda: rules, then Bedrock, the ML model, or both
src/quality_gate/         Pre-traffic accuracy check for classifier releases
scripts/generate_data.py  Synthetic issue log generator
scripts/evaluate.py       Accuracy and cost against eval/labelled_notes.csv
scripts/build_training_set.py  Synthetic labelled notes for the ML model
scripts/train_ml.py       Train the ML model and export it to src/classifier/model.json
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
