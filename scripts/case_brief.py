"""Write an analyst case brief for one complaint (routing, entities, risk, rules, LLM).

Usage (one line each):
    python scripts\\case_brief.py --from-test 0
    python scripts\\case_brief.py --text "I disputed a $450 charge on my credit card ..."
    python scripts\\case_brief.py --evaluate 10      # 10 test complaints -> reports\\genai\\
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import textwrap

from eip.config import get_config, get_settings
from eip.data.pipeline import load_split
from eip.exceptions import EIPError
from eip.genai.case_brief import BRIEF_PROMPT_VERSION, CaseBrief, CaseBriefWriter
from eip.logging_setup import setup_logging

logger = logging.getLogger("case_brief")


def show(brief: CaseBrief) -> None:
    risk = brief.risk
    print("\n=== Model outputs ===")
    print(f"Product: {brief.product} ({brief.product_source})")
    if brief.routing:
        print(
            "Routing: "
            + "; ".join(f"{r['product']} {100 * r['score']:.0f}%" for r in brief.routing)
        )
    print("Entities: " + ("; ".join(f"{e['label']} {e['text']}" for e in brief.entities) or "none"))
    if risk:
        print(
            f"Relief risk: {100 * risk['probability']:.0f}% "
            f"({'FLAG' if risk['flagged'] else 'standard'}; {risk['model_name']})"
        )
    print("\n=== Brief ===")
    for line in brief.brief.splitlines():
        print(textwrap.fill(line, width=100) if line.strip() else "")
    if brief.passages:
        print(
            "\nPassages: "
            + "; ".join(
                f"[{i}] {h.filename}, {h.page_label}" for i, h in enumerate(brief.passages, 1)
            )
        )
    if brief.unverified_numbers:
        print(f"\nCheck: numbers not found in the inputs: {brief.unverified_numbers}")
    for weak in brief.weak_citations:
        print(
            f"Check: sentence citing {weak['cites']} shares only {100 * weak['overlap']:.0f}% "
            f"of its words with that passage: {weak['sentence'][:120]}"
        )
    if brief.rules_uncited:
        print("Check: 'Relevant rules' cites no passage, so its rules cannot be verified.")
    if brief.invalid_citations:
        print(f"Check: cites passages that do not exist: {brief.invalid_citations}")
    print(f"\nTimings (s): {brief.seconds}")


def evaluate(writer: CaseBriefWriter, n: int) -> int:
    cfg = get_config()
    test = load_split(cfg, "test").sample(n, random_state=cfg.data.random_seed)
    rows, out = [], ["# Case briefs on test complaints (for reading)", ""]
    for i, (_, row) in enumerate(test.iterrows(), 1):
        record = {k: (None if str(v) == "<NA>" else v) for k, v in row.to_dict().items()}
        brief = writer.write(
            record["narrative"], issue=record.get("issue"), company=record.get("company")
        )
        sections = sum(
            label in brief.brief
            for label in ("Summary:", "Key facts:", "Relevant rules:", "Next steps:")
        )
        rows.append(
            {
                "complaint_id": int(record["complaint_id"]),
                "routed_correctly": brief.product == record["product"],
                "sections_present": sections,
                "citations": len(brief.citations),
                "invalid_citations": len(brief.invalid_citations),
                "unverified_numbers": brief.unverified_numbers,
                "weak_citations": len(brief.weak_citations),
                "rules_uncited": brief.rules_uncited,
                "seconds": round(sum(brief.seconds.values()), 1),
                "actual_response": record.get("company_response"),
            }
        )
        logger.info(
            "[%d/%d] %s: sections %d/4, citations %d, weak citations %d, unverified numbers %s, "
            "%.0f s",
            i,
            n,
            record["complaint_id"],
            sections,
            len(brief.citations),
            len(brief.weak_citations),
            brief.unverified_numbers,
            rows[-1]["seconds"],
        )
        out += [
            f"## Complaint {record['complaint_id']} (actual product: {record['product']}; "
            f"actual response: {record.get('company_response')})",
            "",
            f"Routed to **{brief.product}**; relief risk "
            + (f"{100 * brief.risk['probability']:.0f}%" if brief.risk else "n/a"),
            "",
            brief.brief,
            "",
            "Passages: "
            + "; ".join(
                f"[{j}] {h.filename}, {h.page_label}" for j, h in enumerate(brief.passages, 1)
            ),
            "",
        ]
        checks = (
            (["rules section cites no passage"] if brief.rules_uncited else [])
            + [f"number not in the inputs: {n}" for n in brief.unverified_numbers]
            + [
                f"weak citation {w['cites']} ({100 * w['overlap']:.0f}% word overlap): "
                f"{w['sentence']}"
                for w in brief.weak_citations
            ]
        )
        if checks:
            out += ["**Automatic checks:**", "", *[f"- {c}" for c in checks], ""]
    summary = {
        "briefs": len(rows),
        "prompt_version": BRIEF_PROMPT_VERSION,
        "model": get_settings().llm_model,
        "all_four_sections": sum(r["sections_present"] == 4 for r in rows),
        "with_citation": sum(r["citations"] > 0 for r in rows),
        "with_invalid_citation": sum(r["invalid_citations"] > 0 for r in rows),
        "with_unverified_number": sum(bool(r["unverified_numbers"]) for r in rows),
        "with_weak_citation": sum(r["weak_citations"] > 0 for r in rows),
        "rules_without_citation": sum(r["rules_uncited"] for r in rows),
        "routed_correctly": sum(r["routed_correctly"] for r in rows),
        "median_seconds": statistics.median(r["seconds"] for r in rows),
    }
    out_dir = cfg.paths.reports_dir / "genai"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "case_briefs.md").write_text("\n".join(out), encoding="utf-8")
    (out_dir / "case_briefs.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8"
    )
    logger.info("Summary: %s", summary)
    logger.info("Briefs: %s", out_dir / "case_briefs.md")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--from-test", type=int, metavar="ROW")
    group.add_argument("--text")
    group.add_argument("--evaluate", type=int, metavar="N")
    parser.add_argument("--product", help="known product (otherwise the router decides)")
    parser.add_argument("--issue")
    parser.add_argument("--company")
    args = parser.parse_args()

    setup_logging("case_brief")
    cfg = get_config()
    writer = CaseBriefWriter.from_config(cfg, get_settings())
    try:
        if writer.llm is not None:
            writer.llm.check()
        if args.evaluate:
            return evaluate(writer, args.evaluate)
        if args.from_test is not None:
            row = load_split(cfg, "test").iloc[args.from_test]
            record = {k: (None if str(v) == "<NA>" else v) for k, v in row.to_dict().items()}
            brief = writer.write(
                record["narrative"], issue=record.get("issue"), company=record.get("company")
            )
            logger.info(
                "Actual product: %s | actual response: %s",
                record["product"],
                record.get("company_response"),
            )
        else:
            brief = writer.write(args.text, args.product, args.issue, args.company)
    except EIPError as exc:
        logger.error("%s", exc)
        return 1
    show(brief)
    return 0


if __name__ == "__main__":
    sys.exit(main())
