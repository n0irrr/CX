import json
from argparse import Namespace

import stress_data
import stress_test

import classifier
import validator


def test_stress_run_matches_ground_truth(tmp_path, monkeypatch, capsys):
    for module in (validator, classifier):
        monkeypatch.setattr(module, "_s3", module._s3)
    monkeypatch.setattr(classifier, "MODE", classifier.MODE)
    monkeypatch.setattr(classifier, "LLM_ENABLED", classifier.LLM_ENABLED)
    manifests = stress_data.build(tmp_path, rows=3000, mess_rate=0.5, seed=1, chunks=2)

    kinds = {ln["kind"] for m in manifests for ln in m["lines"]}
    assert set(stress_data.MESS) <= kinds
    code = stress_test.run_local(Namespace(dir=tmp_path, bedrock_latency=3.0, no_memory=True))
    assert code == 0, capsys.readouterr().out
    assert json.loads((tmp_path / "manifest.json").read_text())[0]["rows"] == 1500
