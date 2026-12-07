"""Dependency-free inference for the TF-IDF + logistic regression model exported by scripts/train_ml.py.

Reproduces scikit-learn's word and char_wb analysers, sublinear TF-IDF with per-block L2 normalisation and a
multinomial softmax, so the Lambda package needs no numpy, scipy or scikit-learn.
"""

import json
import math
import re
from functools import cache
from pathlib import Path

MODEL_PATH = Path(__file__).parent / "model.json"
_WHITESPACE = re.compile(r"\s\s+")


def word_ngrams(text: str, token_pattern: str, ngram_range: tuple[int, int]) -> list[str]:
    tokens = re.findall(token_pattern, text.lower())
    lo, hi = ngram_range
    grams = []
    for n in range(lo, min(hi, len(tokens)) + 1):
        grams += [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return grams


def char_wb_ngrams(text: str, ngram_range: tuple[int, int]) -> list[str]:
    text = _WHITESPACE.sub(" ", text.lower())
    lo, hi = ngram_range
    grams = []
    for word in text.split():
        word = f" {word} "
        for n in range(lo, hi + 1):
            offset = 0
            grams.append(word[offset : offset + n])
            while offset + n < len(word):
                offset += 1
                grams.append(word[offset : offset + n])
            if offset == 0:
                break
    return grams


class Model:
    def __init__(self, spec: dict):
        self.classes = spec["classes"]
        self.intercept = spec["intercept"]
        self.blocks = spec["blocks"]

    def _block_vector(self, block: dict, text: str) -> dict[str, float]:
        if block["analyzer"] == "word":
            grams = word_ngrams(text, block["token_pattern"], tuple(block["ngram_range"]))
        else:
            grams = char_wb_ngrams(text, tuple(block["ngram_range"]))
        counts = {}
        for g in grams:
            if g in block["idf"]:
                counts[g] = counts.get(g, 0) + 1
        vec = {g: (1 + math.log(c)) * block["idf"][g] for g, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {g: v / norm for g, v in vec.items()}

    def predict_proba(self, text: str) -> dict[str, float]:
        scores = list(self.intercept)
        for block in self.blocks:
            coef = block["coef"]
            for gram, value in self._block_vector(block, text).items():
                for k, w in enumerate(coef.get(gram, ())):
                    scores[k] += w * value
        top = max(scores)
        exps = [math.exp(s - top) for s in scores]
        total = sum(exps)
        return {c: e / total for c, e in zip(self.classes, exps, strict=True)}

    def predict(self, text: str) -> tuple[str, float]:
        proba = self.predict_proba(text)
        label = max(proba, key=proba.get)
        return label, proba[label]


@cache
def load(path: Path = MODEL_PATH) -> Model:
    return Model(json.loads(path.read_text()))
