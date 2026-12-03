"""NER statistics on a test sample, plus the evaluation against hand labels if present."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from eip.config import AppConfig
from eip.data.pipeline import load_split
from eip.nlp.labeling import labels_path, read_labels
from eip.nlp.ner import ENTITY_LABELS, EntityExtractor, evaluate_entities


def run_ner_report(cfg: AppConfig, sample_rows: int = 1000) -> dict[str, Any]:
    extractor = EntityExtractor(cfg.nlp.spacy_model)
    test = load_split(cfg, "test", columns=["complaint_id", "product", "narrative"])
    sample = test.sample(min(sample_rows, len(test)), random_state=cfg.data.random_seed)

    start = time.perf_counter()
    extracted = extractor.extract_many(sample["narrative"].tolist())
    seconds = time.perf_counter() - start

    has = {lab: [any(e.label == lab for e in ents) for ents in extracted] for lab in ENTITY_LABELS}
    regulations = Counter(
        e.canonical for ents in extracted for e in ents if e.label == "REGULATION"
    )
    by_product = (
        pd.DataFrame({"product": sample["product"].to_numpy(), "has": has["REGULATION"]})
        .groupby("product")["has"]
        .mean()
        .sort_values(ascending=False)
    )
    report: dict[str, Any] = {
        "sample_rows": len(sample),
        "narratives_per_second": round(len(sample) / seconds, 1),
        "share_with_entity": {lab: round(sum(v) / len(v), 4) for lab, v in has.items()},
        "entities_per_narrative": {
            lab: round(
                sum(1 for ents in extracted for e in ents if e.label == lab) / len(sample), 3
            )
            for lab in ENTITY_LABELS
        },
        "top_regulations": regulations.most_common(10),
        "regulation_share_by_product": by_product.round(4).to_dict(),
        "example": {
            "complaint_id": int(sample["complaint_id"].iloc[0]),
            "entities": [e.as_dict() for e in extracted[0]],
        },
        "evaluation": None,
    }

    labelled = [r for r in read_labels(labels_path(cfg.paths.labels_dir)) if r["status"] == "done"]
    if labelled:
        predicted = extractor.extract_many([r["narrative"] for r in labelled])
        evaluation = evaluate_entities(
            [r["entities"] for r in labelled],
            [[{"label": e.label, "text": e.text} for e in ents] for ents in predicted],
        )
        evaluation["modes"] = dict(Counter(r["mode"] for r in labelled))
        report["evaluation"] = evaluation
    write_ner_report(report, cfg.paths.reports_dir / "nlp")
    return report


def write_ner_report(report: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ner_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# Entity extraction (task C)",
        "",
        f"Extractor run on {report['sample_rows']:,} test narratives "
        f"({report['narratives_per_second']} narratives/s on this machine).",
        "",
        "| Entity type | Narratives with at least one | Mentions per narrative |",
        "| --- | ---: | ---: |",
        *[
            f"| {lab} | {report['share_with_entity'][lab]:.1%} | "
            f"{report['entities_per_narrative'][lab]:.2f} |"
            for lab in ENTITY_LABELS
        ],
        "",
        "## Most cited regulations",
        "",
        "| Regulation | Mentions |",
        "| --- | ---: |",
        *[f"| {name} | {count} |" for name, count in report["top_regulations"]],
        "",
        "## Share of narratives citing any regulation, by product",
        "",
        "| Product | Share |",
        "| --- | ---: |",
        *[f"| {p} | {s:.1%} |" for p, s in report["regulation_share_by_product"].items()],
        "",
        "## Evaluation against hand labels",
        "",
    ]
    ev = report["evaluation"]
    if ev is None:
        lines += [
            "Not available yet: no labelled narratives in `data/labels/ner_labels.jsonl`. "
            "Run `python scripts\\label_ner.py`, then `python scripts\\train_nlp.py --ner-only`.",
            "",
        ]
    else:
        lines += [
            f"{ev['documents']} hand-labelled narratives (labelling mode: {ev['modes']}). "
            "Entity-level match on (type, normalized text). Pre-annotated labels tend to "
            "inflate scores (anchoring); blind labels do not.",
            "",
            "| Entity type | Precision | Recall | F1 | Gold | Predicted |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            *[
                f"| {lab} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
                f"{m['gold']} | {m['predicted']} |"
                for lab, m in ev["per_label"].items()
            ],
            f"| **All** | {ev['overall']['precision']:.3f} | {ev['overall']['recall']:.3f} | "
            f"{ev['overall']['f1']:.3f} | {ev['overall']['gold']} | "
            f"{ev['overall']['predicted']} |",
            "",
        ]
    path = out_dir / "ner_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
