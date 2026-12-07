"""Train the TF-IDF + logistic regression classifier and export it as JSON for the Lambda.

Needs scikit-learn (requirements-dev.txt); the exported model runs without it (src/classifier/ml_model.py).
"""

import argparse
import csv
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

import build_training_set

ROOT = Path(__file__).resolve().parent.parent
TOKEN_PATTERN = r"(?u)\b\w\w+\b"


def make_pipeline(c: float = 4.0) -> Pipeline:
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=TOKEN_PATTERN)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
        ]
    )
    return Pipeline([("features", features), ("clf", LogisticRegression(C=c, max_iter=2000))])


def export(pipeline: Pipeline, min_weight: float = 0.02, digits: int = 4) -> dict:
    clf = pipeline.named_steps["clf"]
    blocks, offset = [], 0
    for name, vec in pipeline.named_steps["features"].transformer_list:
        vocab = vec.vocabulary_
        size = len(vocab)
        coef, idf = {}, {}
        for gram, j in vocab.items():
            idf[gram] = round(float(vec.idf_[j]), digits)
            weights = clf.coef_[:, offset + j]
            if abs(weights).max() >= min_weight:
                coef[gram] = [round(float(w), digits) for w in weights]
        blocks.append(
            {
                "name": name,
                "analyzer": vec.analyzer,
                "ngram_range": list(vec.ngram_range),
                "token_pattern": vec.token_pattern,
                "idf": idf,
                "coef": coef,
            }
        )
        offset += size
    return {
        "classes": [str(c) for c in clf.classes_],
        "intercept": [round(float(b), digits) for b in clf.intercept_],
        "blocks": blocks,
    }


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export the ML classifier")
    parser.add_argument("--train", type=Path, help="labelled CSV (notes,category); default: build synthetic set")
    parser.add_argument("--per-category", type=int, default=800)
    parser.add_argument("--c", type=float, default=4.0, help="inverse regularisation strength")
    parser.add_argument("--out", type=Path, default=ROOT / "src" / "classifier" / "model.json")
    args = parser.parse_args()

    rows = load_csv(args.train) if args.train else build_training_set.build(args.per_category)
    eval_notes = {r["notes"].strip().lower() for r in load_csv(ROOT / "eval" / "labelled_notes.csv")}
    leaked = sum(r["notes"].strip().lower() in eval_notes for r in rows)
    rows = [r for r in rows if r["notes"].strip().lower() not in eval_notes]

    pipeline = make_pipeline(args.c).fit([r["notes"] for r in rows], [r["category"] for r in rows])
    spec = export(pipeline)
    args.out.write_text(json.dumps(spec, separators=(",", ":")))
    print(
        json.dumps(
            {
                "train_rows": len(rows),
                "dropped_eval_duplicates": leaked,
                "features": {b["name"]: len(b["idf"]) for b in spec["blocks"]},
                "kept_weights": {b["name"]: len(b["coef"]) for b in spec["blocks"]},
                "model_bytes": args.out.stat().st_size,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
