import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from urllib.parse import unquote_plus

import boto3
from botocore.config import Config

import ml_model

CATEGORIES = (
    "equipment_defect",
    "installation_workmanship",
    "design_issue",
    "controls_integration",
    "documentation",
)
RULES = {
    "equipment_defect": r"\b(faulty|failed|failure|defective|doa|burnt|leak(ing)?|bearing noise)\b",
    "installation_workmanship": (
        r"\b(loose|termination|mislabell?ed|cable routing|workmanship|incorrectly installed|unsealed)\b"
    ),
    "design_issue": r"\b(undersized|oversized|clearance|design|spec(ification)? mismatch|rating)\b",
    "controls_integration": (r"\b(bms|plc|scada|setpoint|sequence of operation|point mapping|modbus|bacnet)\b"),
    "documentation": r"\b(o&m|submittal|as-built|datasheet|test certificate|drawing)\b",
}
COMPILED = {k: re.compile(v, re.IGNORECASE) for k, v in RULES.items()}

SYSTEM_PROMPT = (
    "You classify data centre commissioning issues by root cause. "
    f"Allowed categories: {', '.join(CATEGORIES)}. "
    "Input is a JSON array of {id, notes}. Return only a JSON array of "
    '{"id": <id>, "category": <category>} with exactly one category per issue.'
)

MODEL_ID = os.environ.get("MODEL_ID", "global.amazon.nova-2-lite-v1:0")
LLM_ENABLED = os.environ.get("LLM_ENABLED", "true").lower() == "true"
# llm: rules then Bedrock. ml: rules then the local model. hybrid: rules, local model, Bedrock for low-confidence notes.
MODE = os.environ.get("CLASSIFIER_MODE", "llm")
ML_MIN_CONFIDENCE = float(os.environ.get("ML_MIN_CONFIDENCE", "0.6"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "20"))
LLM_CONCURRENCY = int(os.environ.get("LLM_CONCURRENCY", "4"))
CLEAN_PREFIX = os.environ.get("CLEAN_PREFIX", "clean/")
ENRICHED_PREFIX = os.environ.get("ENRICHED_PREFIX", "enriched/")


@cache
def _s3():
    return boto3.client("s3")


@cache
def _bedrock():
    config = Config(retries={"max_attempts": 6, "mode": "adaptive"}, max_pool_connections=max(10, LLM_CONCURRENCY))
    return boto3.client("bedrock-runtime", config=config)


def rule_classify(notes: str) -> str | None:
    hits = [c for c, pattern in COMPILED.items() if pattern.search(notes)]
    return hits[0] if len(hits) == 1 else None


def _parse_labels(text: str) -> dict[str, str]:
    start, end = text.find("["), text.rfind("]")
    try:
        items = json.loads(text[start : end + 1])
    except (ValueError, TypeError):
        return {}
    return {
        str(i["id"]): i["category"]
        for i in items
        if isinstance(i, dict) and "id" in i and i.get("category") in CATEGORIES
    }


def _model_fields(model_id: str) -> dict:
    # Effort is a Claude 5 setting; other models reject it.
    if re.search(r"claude-[a-z]+-5", model_id):
        return {"additionalModelRequestFields": {"output_config": {"effort": "low"}}}
    return {}


def _classify_batch(batch: list[dict], client) -> dict[str, str]:
    payload = json.dumps([{"id": r["issue_id"], "notes": r["notes"]} for r in batch])
    resp = client.converse(
        modelId=MODEL_ID,
        system=[{"text": SYSTEM_PROMPT}],
        messages=[{"role": "user", "content": [{"text": payload}]}],
        inferenceConfig={"maxTokens": 4096},
        **_model_fields(MODEL_ID),
    )
    return _parse_labels("".join(block.get("text", "") for block in resp["output"]["message"]["content"]))


def llm_classify(records: list[dict], client=None) -> dict[str, str]:
    # Batches are independent, so overlap their Bedrock round trips; adaptive retries absorb throttling.
    client = client or _bedrock()
    batches = [records[i : i + BATCH_SIZE] for i in range(0, len(records), BATCH_SIZE)]
    labels = {}
    with ThreadPoolExecutor(max_workers=max(1, min(LLM_CONCURRENCY, len(batches)))) as pool:
        for batch_labels in pool.map(lambda b: _classify_batch(b, client), batches):
            labels |= batch_labels
    return labels


def classify(records: list[dict], client=None) -> list[dict]:
    pending = []
    for r in records:
        if category := rule_classify(r["notes"]):
            r |= {"category": category, "classified_by": "rules"}
        else:
            pending.append(r)

    ml_guess = {}
    if MODE in ("ml", "hybrid") and pending:
        model, unsure = ml_model.load(), []
        for r in pending:
            label, confidence = model.predict(r["notes"])
            if MODE == "ml" or not LLM_ENABLED or confidence >= ML_MIN_CONFIDENCE:
                r |= {"category": label, "classified_by": "ml"}
            else:
                ml_guess[r["issue_id"]] = label
                unsure.append(r)
        pending = unsure

    if pending:
        labels = llm_classify(pending, client) if LLM_ENABLED else {}
        for r in pending:
            if category := labels.get(r["issue_id"]):
                r |= {"category": category, "classified_by": "llm"}
            elif guess := ml_guess.get(r["issue_id"]):
                r |= {"category": guess, "classified_by": "ml"}
            else:
                r |= {"category": "unclassified", "classified_by": "fallback"}
    return records


def process(bucket: str, key: str) -> dict:
    body = _s3().get_object(Bucket=bucket, Key=key)["Body"].read().decode()
    records = classify([json.loads(line) for line in body.splitlines() if line.strip()])

    out_key = ENRICHED_PREFIX + key.removeprefix(CLEAN_PREFIX)
    _s3().put_object(
        Bucket=bucket,
        Key=out_key,
        Body="\n".join(json.dumps(r) for r in records).encode(),
        ContentType="application/x-ndjson",
    )

    counts = {m: sum(r["classified_by"] == m for r in records) for m in ("rules", "ml", "llm", "fallback")}
    _emit_metrics(counts)
    return {"key": out_key, **counts}


def handler(event, _context):
    if "records" in event:
        return classify(event["records"])
    return [process(r["s3"]["bucket"]["name"], unquote_plus(r["s3"]["object"]["key"])) for r in event["Records"]]


def _emit_metrics(counts: dict[str, int]) -> None:
    names = {f"ClassifiedBy_{k}": v for k, v in counts.items()}
    print(
        json.dumps(
            {
                "_aws": {
                    "Timestamp": int(time.time() * 1000),
                    "CloudWatchMetrics": [
                        {
                            "Namespace": "CxPipeline",
                            "Dimensions": [["Stage"]],
                            "Metrics": [{"Name": k, "Unit": "Count"} for k in names],
                        }
                    ],
                },
                "Stage": "classifier",
                "ModelId": MODEL_ID,
                "Mode": MODE,
                **names,
            }
        )
    )
