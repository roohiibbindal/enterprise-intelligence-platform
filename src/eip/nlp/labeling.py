"""Hand-labelling of entities for the NER evaluation (task C).

A fixed sample of TEST narratives is written to ``data/labels/ner_labels.jsonl``. Each
line is one narrative with its labelled entities and a status (todo / done / skipped).
The interactive session shows one narrative at a time, and progress is saved after
every narrative, so it can be stopped and resumed.

Two modes:
* pre-annotated (default): the model's entities are shown and you correct them. Faster,
  but anchoring bias tends to inflate the scores; the report says which mode was used.
* blind (``--blind``): you start from an empty list and type every entity yourself.
"""

from __future__ import annotations

import json
import textwrap
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from eip.nlp.ner import ENTITY_LABELS, EntityExtractor
from eip.nlp.preprocess import normalize_text

LABEL_SHORTCUTS = {"m": "MONEY", "r": "REGULATION", "t": "ACCOUNT_TYPE", "o": "ORG"}
HELP = (
    "Enter = accept and save | d 2 3 = delete entities 2 and 3 | "
    "a r FCRA = add (m=MONEY r=REGULATION t=ACCOUNT_TYPE o=ORG) | s = skip | q = save and quit"
)


def labels_path(labels_dir: Path) -> Path:
    return labels_dir / "ner_labels.jsonl"


def read_labels(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_labels(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    tmp.replace(path)  # atomic: a crash never leaves a half-written file


def create_sample(
    test: pd.DataFrame, n: int, seed: int, extractor: EntityExtractor, blind: bool
) -> list[dict]:
    """Pick ``n`` test narratives and pre-fill them (or not, in blind mode)."""
    sample = test.sample(min(n, len(test)), random_state=seed)
    narratives = [normalize_text(t) for t in sample["narrative"]]
    predicted = extractor.extract_many(narratives)
    return [
        {
            "complaint_id": int(cid),
            "narrative": text,
            "mode": "blind" if blind else "pre-annotated",
            "status": "todo",
            "entities": [] if blind else [{"label": e.label, "text": e.text} for e in ents],
        }
        for cid, text, ents in zip(sample["complaint_id"], narratives, predicted, strict=True)
    ]


def apply_command(entities: list[dict], command: str) -> tuple[list[dict], str | None]:
    """Apply one edit command. Returns (entities, error message or None)."""
    parts = command.split(maxsplit=2)
    if parts[0] == "d":
        try:
            drop = {int(x) for x in command.split()[1:]}
        except ValueError:
            return entities, "Use: d 2 3"
        if not drop or not drop <= set(range(1, len(entities) + 1)):
            return entities, f"Numbers must be between 1 and {len(entities)}"
        return [e for i, e in enumerate(entities, 1) if i not in drop], None
    if parts[0] == "a":
        if len(parts) < 3:
            return entities, "Use: a r FCRA"
        label = LABEL_SHORTCUTS.get(parts[1].lower(), parts[1].upper())
        if label not in ENTITY_LABELS:
            return entities, f"Label must be one of {list(LABEL_SHORTCUTS)} or {ENTITY_LABELS}"
        return [*entities, {"label": label, "text": parts[2].strip()}], None
    return entities, f"Unknown command. {HELP}"


def run_session(
    path: Path,
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
) -> dict[str, int]:
    """Label every 'todo' record in ``path``; returns status counts."""
    records = read_labels(path)
    todo = [i for i, r in enumerate(records) if r["status"] == "todo"]
    show(f"{len(todo)} narratives to label ({len(records) - len(todo)} already done). {HELP}")
    for n, i in enumerate(todo, 1):
        record = records[i]
        entities = list(record["entities"])
        show("\n" + "=" * 100)
        show(f"[{n}/{len(todo)}] complaint {record['complaint_id']} ({record['mode']})")
        show(textwrap.fill(record["narrative"], width=100))
        while True:
            show("Entities:" if entities else "Entities: (none)")
            for k, e in enumerate(entities, 1):
                show(f"  {k}. {e['label']:<12} {e['text']}")
            command = ask("> ").strip()
            if command == "":
                record["entities"], record["status"] = entities, "done"
                break
            if command == "s":
                record["status"] = "skipped"
                break
            if command == "q":
                write_labels(path, records)
                return status_counts(records)
            entities, error = apply_command(entities, command)
            if error:
                show(error)
        write_labels(path, records)  # save after every narrative
    return status_counts(records)


def status_counts(records: list[dict]) -> dict[str, int]:
    counts = {"todo": 0, "done": 0, "skipped": 0}
    for r in records:
        counts[r["status"]] += 1
    return counts
