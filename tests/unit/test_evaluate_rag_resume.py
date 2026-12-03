"""--resume: progress is kept per run settings and reloaded."""

from __future__ import annotations

import importlib.util

from eip.config import PROJECT_ROOT

spec = importlib.util.spec_from_file_location(
    "evaluate_rag", PROJECT_ROOT / "scripts" / "evaluate_rag.py"
)
evaluate_rag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate_rag)


def test_progress_round_trip_and_settings_mismatch(tmp_path):
    path = tmp_path / "progress.jsonl"
    key = {"model": "qwen3.5:2b", "prompt": "rag-v1"}
    evaluate_rag.save_progress(path, key, {"id": "A01", "correct": True})
    evaluate_rag.save_progress(path, key, {"id": "A02", "correct": False})
    evaluate_rag.save_progress(path, {"model": "other"}, {"id": "A03", "correct": True})
    done = evaluate_rag.load_progress(path, key)
    assert set(done) == {"A01", "A02"} and done["A02"]["correct"] is False
    assert evaluate_rag.load_progress(tmp_path / "missing.jsonl", key) == {}
