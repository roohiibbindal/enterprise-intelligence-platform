"""Tests for the NER labelling session (scripted input, no keyboard needed)."""

from __future__ import annotations

from eip.nlp.labeling import apply_command, read_labels, run_session, write_labels


def records():
    return [
        {
            "complaint_id": i,
            "narrative": f"text {i}",
            "mode": "pre-annotated",
            "status": "todo",
            "entities": [{"label": "ORG", "text": "Bank"}, {"label": "MONEY", "text": "{$5.00}"}],
        }
        for i in (1, 2, 3)
    ]


def test_apply_command_delete_and_add():
    ents = records()[0]["entities"]
    ents, err = apply_command(ents, "d 1")
    assert err is None and ents == [{"label": "MONEY", "text": "{$5.00}"}]
    ents, err = apply_command(ents, "a r Fair Credit Reporting Act")
    assert err is None and ents[-1] == {"label": "REGULATION", "text": "Fair Credit Reporting Act"}
    _, err = apply_command(ents, "d 9")
    assert err is not None
    _, err = apply_command(ents, "a x something")
    assert err is not None


def test_session_saves_progress_and_resumes(tmp_path):
    path = tmp_path / "ner_labels.jsonl"
    write_labels(path, records())
    answers = iter(["d 1", "", "s", "q"])  # edit+accept #1, skip #2, quit on #3
    counts = run_session(path, ask=lambda _: next(answers), show=lambda _: None)
    assert counts == {"todo": 1, "done": 1, "skipped": 1}
    saved = read_labels(path)
    assert saved[0]["entities"] == [{"label": "MONEY", "text": "{$5.00}"}]

    answers = iter(["a o Wells Fargo", ""])  # resume: only #3 is left
    counts = run_session(path, ask=lambda _: next(answers), show=lambda _: None)
    assert counts == {"todo": 0, "done": 2, "skipped": 1}
    assert read_labels(path)[2]["entities"][-1] == {"label": "ORG", "text": "Wells Fargo"}
