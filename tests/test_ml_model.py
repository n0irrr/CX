import json

import pytest

import build_training_set
import ml_model

sklearn = pytest.importorskip("sklearn")
import train_ml  # noqa: E402


def test_char_wb_matches_sklearn():
    from sklearn.feature_extraction.text import CountVectorizer

    text = "UPS-SIN1 a  inverter   failed"
    analyse = CountVectorizer(analyzer="char_wb", ngram_range=(3, 5)).build_analyzer()
    assert ml_model.char_wb_ngrams(text, (3, 5)) == analyse(text)


def test_word_ngrams_match_sklearn():
    from sklearn.feature_extraction.text import CountVectorizer

    text = "BMS point mapping for CHL-SIN2-B-02 wrong"
    analyse = CountVectorizer(ngram_range=(1, 2), token_pattern=train_ml.TOKEN_PATTERN).build_analyzer()
    assert ml_model.word_ngrams(text, train_ml.TOKEN_PATTERN, (1, 2)) == analyse(text)


def test_exported_model_matches_sklearn_probabilities():
    rows = build_training_set.build(per_category=120, seed=1)
    pipeline = train_ml.make_pipeline().fit([r["notes"] for r in rows], [r["category"] for r in rows])
    model = ml_model.Model(json.loads(json.dumps(train_ml.export(pipeline, min_weight=0, digits=10))))
    texts = ["Faulty PSU on PDU-JKT1-A-07", "As-built drawings outstanding", "unseen words entirely"]
    for text, expected in zip(texts, pipeline.predict_proba(texts), strict=True):
        got = model.predict_proba(text)
        assert [got[c] for c in model.classes] == pytest.approx(list(expected), abs=1e-6)


def test_shipped_model_loads_and_predicts():
    label, confidence = ml_model.load().predict("O&M manual for UPS-SIN1-A-03 not submitted")
    assert label == "documentation"
    assert 0 < confidence <= 1


def test_training_set_is_balanced_and_unique():
    rows = build_training_set.build(per_category=50, seed=3)
    notes = [r["notes"].lower() for r in rows]
    assert len(set(notes)) == len(notes) == 250
