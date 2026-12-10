"""Stress test the batch path with files from stress_data.py, in memory or against the deployed stack.

local: runs the real validator and classifier (ML mode, no Bedrock) against an in-memory S3 and checks
every quarantine decision against the manifest. live: uploads the files to raw/, waits for the
pipeline's output and checks counts, reasons, latency and the dead-letter queues.
"""

import argparse
import json
import math
import os
import sys
import time
import tracemalloc
import uuid
from collections import Counter
from contextlib import redirect_stdout
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

os.environ.setdefault("CLASSIFIER_MODE", "ml")
os.environ.setdefault("LLM_ENABLED", "false")
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src/validator"), str(ROOT / "src/classifier")]

import classifier  # noqa: E402
import ml_model  # noqa: E402
import validator  # noqa: E402

LAMBDA_MB, VCPU_MB = 256, 1769  # Lambda gives one full vCPU at 1,769 MB, proportionally less below
VALIDATOR_TIMEOUT_S, CLASSIFIER_TIMEOUT_S = 60, 300
COST_PER_1K_BEDROCK_NOTES = 0.08  # Nova 2 Lite, measured on the eval set (60-character notes)


class MemS3:
    def __init__(self, objects: dict[str, bytes]):
        self.objects = objects

    def get_object(self, Bucket, Key):  # noqa: N803 (boto3 signature)
        body = self.objects[Key]
        return {"Body": type("B", (), {"read": lambda _: body})()}

    def put_object(self, Bucket, Key, Body, ContentType):  # noqa: N803
        self.objects[Key] = Body


def jsonl(body: bytes) -> list[dict]:
    return [json.loads(line) for line in body.decode().splitlines() if line.strip()]


def measure(fn, *args, memory: bool = True):
    """Time a run, then repeat it under tracemalloc for peak memory (tracing slows Python too much to time)."""

    def call():
        with redirect_stdout(StringIO()):
            return fn(*args)

    t0 = time.perf_counter()
    try:
        result, error = call(), None
    except Exception as e:  # noqa: BLE001 (a crash is a result here)
        return None, f"{type(e).__name__}: {e}", 0.0, 0.0
    elapsed, peak = time.perf_counter() - t0, 0.0
    if memory:
        tracemalloc.start()
        call()
        peak = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
    return result, error, elapsed, peak


def limits(secs: float, peak: float, timeout: int) -> str:
    est = secs * VCPU_MB / LAMBDA_MB
    flags = [f"est. {est:.1f} s of {timeout} s" + (" OVER" if est > timeout else "")]
    if peak:
        flags.append(f"{peak:.0f} of {LAMBDA_MB} MB" + (" OVER" if peak > LAMBDA_MB * 0.9 else ""))
    return f"Lambda {', '.join(flags)}"


def check_validator(m: dict, bad: list[dict]) -> list[str]:
    if m["expect_whole_file"]:
        whole = len(bad) == 1 and all(e.startswith("schema:") for e in bad[0]["errors"])
        return [] if whole else [f"expected the whole file quarantined, got {len(bad)} quarantine records"]
    want = {ln["line_no"]: ln for ln in m["lines"] if ln["errors"]}
    got = {b["line_no"]: sorted(b["errors"]) for b in bad}
    problems = Counter()
    for line_no, ln in want.items():
        if line_no not in got:
            problems[f"accepted but should be quarantined ({ln['kind']}: {', '.join(ln['errors'])})"] += 1
        elif got[line_no] != ln["errors"]:
            problems[f"wrong reasons for {ln['kind']}: got {got[line_no]}, want {ln['errors']}"] += 1
    for line_no in got.keys() - want.keys():
        problems[f"quarantined a clean row: {got[line_no]}"] += 1
    return [f"{n} x {p}" for p, n in problems.most_common()]


def bedrock_projection(records: list[dict]) -> dict:
    model = ml_model.load()
    misses = [r["notes"] for r in records if not classifier.rule_classify(r["notes"])]
    unsure = [n for n in misses if model.predict(n)[1] < float(os.environ.get("ML_MIN_CONFIDENCE", "0.6"))]
    out = {}
    for mode, notes in (("llm", misses), ("hybrid", unsure)):
        scale = max(1.0, sum(map(len, notes)) / max(1, len(notes)) / 60)
        out[mode] = {
            "notes": len(notes),
            "calls": math.ceil(len(notes) / classifier.BATCH_SIZE),
            "cost_usd": round(len(notes) / 1000 * COST_PER_1K_BEDROCK_NOTES * scale, 4),
        }
    return out


def classifier_seconds(calls: int, latency: float) -> float:
    return math.ceil(calls / classifier.LLM_CONCURRENCY) * latency


def run_local(args) -> int:
    classifier.MODE, classifier.LLM_ENABLED = "ml", False  # never call Bedrock locally
    manifests = json.loads((args.dir / "manifest.json").read_text())
    slowdown = VCPU_MB / LAMBDA_MB
    failures = 0
    print(
        f"Lambda estimates assume {LAMBDA_MB} MB (about {1 / slowdown:.2f} vCPU, so ~{slowdown:.0f}x local time) "
        f"and {args.bedrock_latency:.0f} s per Bedrock call, {classifier.LLM_CONCURRENCY} in flight\n"
    )
    for m in manifests:
        key = f"raw/{m['name']}.csv"
        s3 = MemS3({key: (args.dir / f"{m['name']}.csv").read_bytes()})
        validator._s3 = classifier._s3 = lambda s3=s3: s3
        res, err, secs, peak = measure(validator.process, "bucket", key, memory=not args.no_memory)
        size_mb = len(s3.objects[key]) / 2**20
        print(f"== {m['name']}: {m['rows']:,} rows, {size_mb:.1f} MB")
        if err:
            failures += 1
            print(f"   validator CRASHED: {err}")
            print("   (Lambda retries twice, then the event goes to the dead-letter queue)")
            continue
        clean_key = next((k for k in s3.objects if k.startswith("clean/")), None)
        bad_key = next((k for k in s3.objects if k.startswith("quarantine/")), None)
        clean = jsonl(s3.objects[clean_key]) if clean_key else []
        bad = jsonl(s3.objects[bad_key]) if bad_key else []
        problems = check_validator(m, bad)
        failures += bool(problems)
        print(
            f"   validator: {len(clean):,} clean, {len(bad):,} quarantined (want {m['expect_clean']:,} / "
            f"{m['expect_quarantined']:,}) in {secs:.2f} s ({limits(secs, peak, VALIDATOR_TIMEOUT_S)})"
        )
        for p in problems[:8]:
            print(f"   MISMATCH {p}")
        if not clean:
            continue

        res, err, secs, peak = measure(classifier.process, "bucket", clean_key, memory=not args.no_memory)
        if err:
            failures += 1
            print(f"   classifier CRASHED: {err}")
            continue
        enriched = jsonl(s3.objects[res["key"]])
        lost = len(clean) - len(enriched)
        unlabelled = sum(r["category"] not in classifier.CATEGORIES for r in enriched)
        failures += bool(lost or unlabelled)
        by = dict(Counter(r["classified_by"] for r in enriched))
        print(
            f"   classifier (ml mode): {len(enriched):,} rows, by {by}"
            f" in {secs:.2f} s ({limits(secs, peak, CLASSIFIER_TIMEOUT_S)})"
            + (f"; LOST {lost} rows" if lost else "")
            + (f"; {unlabelled} without a valid category" if unlabelled else "")
        )
        for mode, p in bedrock_projection(clean).items():
            est = classifier_seconds(p["calls"], args.bedrock_latency)
            flag = "  TIMEOUT RISK" if est > CLASSIFIER_TIMEOUT_S else ""
            print(
                f"   if {mode}: {p['notes']:,} notes to Bedrock in {p['calls']:,} calls, ~${p['cost_usd']:.2f}, "
                f"~{est:.0f} s of {CLASSIFIER_TIMEOUT_S} s{flag}"
            )
    print(f"\n{'FAIL' if failures else 'PASS'}: {failures} file(s) with crashes, mismatches or lost rows")
    return 1 if failures else 0


def stack_info(session, stack: str) -> dict:
    cfn = session.client("cloudformation")
    outputs = {o["OutputKey"]: o["OutputValue"] for o in cfn.describe_stacks(StackName=stack)["Stacks"][0]["Outputs"]}
    resources = cfn.describe_stack_resources(StackName=stack)["StackResources"]
    fn = next(
        r["PhysicalResourceId"]
        for r in resources
        if r["ResourceType"] == "AWS::Lambda::Function" and r["LogicalResourceId"].startswith("Classifier")
    )
    env = session.client("lambda").get_function_configuration(FunctionName=fn)["Environment"]["Variables"]
    queues = [r["PhysicalResourceId"] for r in resources if r["ResourceType"] == "AWS::SQS::Queue"]
    mode = env.get("CLASSIFIER_MODE", "llm") if env.get("LLM_ENABLED", "true") == "true" else "ml"
    return {"bucket": outputs["BucketName"], "mode": mode, "queues": queues}


def dlq_depth(session, queues: list[str]) -> int:
    sqs = session.client("sqs")
    return sum(
        int(
            sqs.get_queue_attributes(QueueUrl=q, AttributeNames=["ApproximateNumberOfMessages"])["Attributes"][
                "ApproximateNumberOfMessages"
            ]
        )
        for q in queues
    )


def run_live(args) -> int:
    session = boto3.Session(profile_name=args.profile) if args.profile else boto3.Session()
    info = stack_info(session, args.stack)
    s3 = session.client("s3")
    manifests = [
        m for m in json.loads((args.dir / "manifest.json").read_text()) if not args.only or m["name"] in args.only
    ]

    projected_cost, worst = 0.0, 0.0
    for m in manifests:
        records = [{"notes": ln["notes"]} for ln in m["lines"] if not ln["errors"] and ln.get("notes")]
        if info["mode"] != "ml" and records:
            p = bedrock_projection(records)[info["mode"]]
            projected_cost += p["cost_usd"]
            worst = max(worst, classifier_seconds(p["calls"], args.bedrock_latency))
    print(f"Stack {args.stack}: bucket {info['bucket']}, classifier mode {info['mode']}")
    print(
        f"Projected Bedrock cost ~${projected_cost:.2f}; slowest classifier run ~{worst:.0f} s "
        f"of {CLASSIFIER_TIMEOUT_S} s"
    )
    if worst > CLASSIFIER_TIMEOUT_S:
        print(
            "WARNING: a classifier run is projected to time out. Lambda then retries the whole file twice, "
            "so Bedrock is billed up to 3x and the event ends in the dead-letter queue."
        )
    if projected_cost > args.max_cost and not args.yes:
        print(f"Refusing: projected cost is above --max-cost {args.max_cost:.2f}. Re-run with --yes to accept.")
        return 2

    run_id = f"stress-{datetime.now(UTC):%H%M%S}-{uuid.uuid4().hex[:4]}"
    dlq_before = dlq_depth(session, info["queues"])
    started, keys = {}, []
    for m in manifests:
        key = f"raw/{run_id}/{run_id}-{m['name']}.csv"
        s3.upload_file(str(args.dir / f"{m['name']}.csv"), info["bucket"], key)
        started[m["name"]] = time.time()
        keys.append(key)
    print(f"Uploaded {len(keys)} files under raw/{run_id}/, waiting up to {args.wait} s")

    day = f"ingest_date={datetime.now(UTC):%Y-%m-%d}"
    pending = {m["name"]: m for m in manifests}
    results, deadline = {}, time.time() + args.wait
    while pending and time.time() < deadline:
        time.sleep(5)
        for name, m in list(pending.items()):
            stem = f"{run_id}-{name}"
            out = {p: f"{p}/{day}/{stem}.jsonl" for p in ("clean", "quarantine", "enriched")}
            need = [
                p
                for p, n in (
                    ("clean", m["expect_clean"]),
                    ("quarantine", m["expect_quarantined"]),
                    ("enriched", m["expect_clean"]),
                )
                if n
            ]
            heads = {}
            for p in need:
                try:
                    heads[p] = s3.head_object(Bucket=info["bucket"], Key=out[p])
                except ClientError:
                    break
            else:
                read = {p: jsonl(s3.get_object(Bucket=info["bucket"], Key=out[p])["Body"].read()) for p in need}
                done = max((h["LastModified"].timestamp() for h in heads.values()), default=time.time())
                results[name] = (m, read, done - started[name])
                keys += [out[p] for p in need]
                del pending[name]

    failures = len(pending)
    for name, (m, read, latency) in results.items():
        clean, bad, enriched = read.get("clean", []), read.get("quarantine", []), read.get("enriched", [])
        problems = check_validator(m, bad)
        if len(enriched) != len(clean):
            problems.append(f"{len(clean) - len(enriched)} rows lost between clean/ and enriched/")
        failures += bool(problems)
        by = dict(Counter(r["classified_by"] for r in enriched))
        print(
            f"== {name}: {len(clean):,} clean, {len(bad):,} quarantined (want {m['expect_clean']:,} / "
            f"{m['expect_quarantined']:,}), end to end {latency:.0f} s, classified by {by}"
        )
        for p in problems[:8]:
            print(f"   MISMATCH {p}")
    for name in pending:
        print(
            f"== {name}: no complete output after {args.wait} s (crash, timeout or still running: check "
            f"CloudWatch logs for the validator and classifier)"
        )
    dlq_new = dlq_depth(session, info["queues"]) - dlq_before
    if dlq_new:
        failures += 1
        print(f"{dlq_new} new message(s) in the dead-letter queues")

    if not args.keep:
        s3.delete_objects(Bucket=info["bucket"], Delete={"Objects": [{"Key": k} for k in keys]})
        print(f"Deleted {len(keys)} stress objects (use --keep to leave them for Athena and the dashboard)")
    print(f"\n{'FAIL' if failures else 'PASS'}: {failures} file(s) failed or timed out")
    return 1 if failures else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="target", required=True)
    for name in ("local", "live"):
        p = sub.add_parser(name)
        p.add_argument("--dir", type=Path, default=Path("data/stress"), help="output of stress_data.py")
        p.add_argument("--bedrock-latency", type=float, default=3.0, help="seconds per 20-note Bedrock call")
    sub.choices["local"].add_argument("--no-memory", action="store_true", help="skip the peak-memory pass")
    live = sub.choices["live"]
    live.add_argument("--stack", default="CxPipeline")
    live.add_argument("--profile", default=os.environ.get("AWS_PROFILE"))
    live.add_argument("--only", nargs="*", help="upload only these files (names from the manifest)")
    live.add_argument("--max-cost", type=float, default=0.50, help="refuse above this projected Bedrock spend")
    live.add_argument("--yes", action="store_true", help="accept a projected cost above --max-cost")
    live.add_argument("--wait", type=int, default=900)
    live.add_argument("--keep", action="store_true", help="leave the stress files and outputs in the bucket")
    args = parser.parse_args()
    sys.exit(run_local(args) if args.target == "local" else run_live(args))


if __name__ == "__main__":
    main()
