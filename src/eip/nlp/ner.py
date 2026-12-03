"""Entity extraction for complaint narratives (task C).

Entity types (chosen for what survives CFPB redaction and matters to a complaint team):

* ``MONEY``: dollar amounts in CFPB's ``{$1,200.00}`` format, by an exact regex. spaCy alone
  sees only ``1200.00`` there.
* ``REGULATION``: consumer-finance laws and regulations (FCRA, FDCPA, Reg E, TILA, ...),
  by spaCy ``EntityRuler`` patterns. Each match carries a canonical name, so "Fair Credit
  Reporting Act" and "FCRA" count as the same law.
* ``ACCOUNT_TYPE``: checking account, credit card, mortgage, ... (EntityRuler).
* ``ORG``: organizations from the pretrained spaCy model (``en_core_web_sm``), after
  removing redaction-only matches (spaCy often tags ``XXXX`` as an organization).

The ruler runs before spaCy's statistical NER, so rule matches take priority. PERSON,
GPE and DATE are not kept: in CFPB text they are almost always redacted.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from eip.features.text import AMOUNT_PATTERN
from eip.nlp.preprocess import normalize_text

ENTITY_LABELS = ("MONEY", "REGULATION", "ACCOUNT_TYPE", "ORG")

# Canonical name -> surface forms (matched case-insensitively on whole tokens).
REGULATIONS: dict[str, list[str]] = {
    "FCRA": ["FCRA", "Fair Credit Reporting Act", "Fair Credit Reporting"],
    "FDCPA": ["FDCPA", "Fair Debt Collection Practices Act", "Fair Debt Collection Practices"],
    "Regulation E (EFTA)": [
        "Reg E",
        "Reg. E",
        "Regulation E",
        "EFTA",
        "Electronic Fund Transfer Act",
        "Electronic Funds Transfer Act",
    ],
    "TILA / Regulation Z": [
        "TILA",
        "Truth in Lending Act",
        "Truth in Lending",
        "Reg Z",
        "Reg. Z",
        "Regulation Z",
    ],
    "RESPA": ["RESPA", "Real Estate Settlement Procedures Act"],
    "FCBA": ["FCBA", "Fair Credit Billing Act"],
    "ECOA": ["ECOA", "Equal Credit Opportunity Act"],
    "UDAAP": ["UDAAP", "UDAP"],
    "Regulation F": ["Reg F", "Reg. F", "Regulation F"],
    "GLBA": ["GLBA", "Gramm-Leach-Bliley Act", "Gramm Leach Bliley Act"],
    "SCRA": ["SCRA", "Servicemembers Civil Relief Act"],
}
ACCOUNT_TYPES: dict[str, list[str]] = {
    "checking account": ["checking account", "checking acct"],
    "savings account": ["savings account"],
    "credit card": ["credit card"],
    "debit card": ["debit card"],
    "prepaid card": ["prepaid card", "prepaid debit card"],
    "mortgage": ["mortgage", "mortgage loan", "home loan"],
    "home equity line of credit": ["HELOC", "home equity line of credit", "home equity loan"],
    "auto loan": ["auto loan", "car loan", "vehicle loan", "car note"],
    "lease": ["car lease", "auto lease", "vehicle lease"],
    "student loan": ["student loan", "student loans"],
    "personal loan": ["personal loan"],
    "payday loan": ["payday loan"],
    "line of credit": ["line of credit"],
}
# FCRA sections people cite (e.g. "section 609" dispute letters).
FCRA_SECTIONS = ("604", "609", "611", "623")

_REDACTION_ONLY = re.compile(r"^[X/\s.,'\-]*$")
_EDGE_REDACTION = re.compile(r"^(?:X{2,}[/\s]*)+|(?:[/\s]*X{2,})+$")


@dataclass(frozen=True)
class Entity:
    label: str
    text: str  # as written in the narrative
    canonical: str  # normalized value used for counting and evaluation
    start: int  # character offsets in the normalized narrative
    end: int

    def as_dict(self) -> dict:
        return asdict(self)


def _ruler_patterns() -> list[dict]:
    patterns = []
    for label, table in (("REGULATION", REGULATIONS), ("ACCOUNT_TYPE", ACCOUNT_TYPES)):
        for canonical, forms in table.items():
            for form in forms:
                patterns.append({"label": label, "pattern": form, "id": canonical})
                # At the end of a sentence spaCy reads "E." as one token (like an initial),
                # so "Regulation E." would not match "Regulation" + "E". Add that form too.
                if re.search(r"\b[A-Z]$", form):
                    patterns.append({"label": label, "pattern": f"{form}.", "id": canonical})
    for section in FCRA_SECTIONS:
        patterns.append(
            {
                "label": "REGULATION",
                "pattern": [{"LOWER": {"IN": ["section", "sec", "sec."]}}, {"TEXT": section}],
                "id": f"FCRA section {section}",
            }
        )
    return patterns


def canonical_amount(text: str) -> str:
    """'{$1,200.00}' -> '1200.00' (two decimals), so formats compare equal."""
    digits = re.sub(r"[^0-9.]", "", text)
    return f"{float(digits):.2f}" if digits else text


def canonical_entity(label: str, text: str) -> str:
    """Normalize an entity's text the same way for predictions and hand labels."""
    clean = " ".join(text.split())
    if label == "MONEY":
        return canonical_amount(clean)
    table = (
        REGULATIONS if label == "REGULATION" else ACCOUNT_TYPES if label == "ACCOUNT_TYPE" else {}
    )
    lowered = clean.lower().rstrip(".")
    for canonical, forms in table.items():
        if lowered == canonical.lower() or lowered in {f.lower() for f in forms}:
            return canonical
    if label == "REGULATION":
        match = re.fullmatch(r"(?:section|sec\.?)\s*(\d{3})", lowered)
        if match:
            return f"FCRA section {match.group(1)}"
    return lowered.strip(" .,;:'\"")


class EntityExtractor:
    """spaCy pipeline + rules. Loading takes a few seconds; reuse one instance."""

    def __init__(self, spacy_model: str = "en_core_web_sm") -> None:
        import spacy

        # The parser and lemmatizer are not needed for NER; excluding them is faster.
        self.nlp = spacy.load(spacy_model, exclude=["parser", "lemmatizer"])
        ruler = self.nlp.add_pipe(
            "entity_ruler", before="ner", config={"phrase_matcher_attr": "LOWER"}
        )
        ruler.add_patterns(_ruler_patterns())

    def _from_doc(self, doc) -> list[Entity]:
        text = doc.text
        found: list[Entity] = [
            Entity("MONEY", m.group(0), canonical_amount(m.group(0)), m.start(), m.end())
            for m in AMOUNT_PATTERN.finditer(text)
        ]
        for ent in doc.ents:
            if ent.label_ in ("REGULATION", "ACCOUNT_TYPE"):
                found.append(
                    Entity(
                        ent.label_, ent.text, ent.ent_id_ or ent.text, ent.start_char, ent.end_char
                    )
                )
            elif ent.label_ == "ORG":
                # Trim leading/trailing redactions ("Carrington Mortgage XX/XX/XXXX").
                trimmed = _EDGE_REDACTION.sub("", ent.text).strip(" ,.;:'\"")
                if trimmed and not _REDACTION_ONLY.match(trimmed) and len(trimmed) > 1:
                    offset = ent.text.find(trimmed)
                    start = ent.start_char + max(offset, 0)
                    found.append(
                        Entity(
                            "ORG",
                            trimmed,
                            canonical_entity("ORG", trimmed),
                            start,
                            start + len(trimmed),
                        )
                    )
        return sorted(found, key=lambda e: (e.start, e.label))

    def extract(self, narrative: str) -> list[Entity]:
        return self._from_doc(self.nlp(normalize_text(narrative)))

    def extract_many(self, narratives: list[str], batch_size: int = 64) -> list[list[Entity]]:
        texts = [normalize_text(t) for t in narratives]
        return [self._from_doc(doc) for doc in self.nlp.pipe(texts, batch_size=batch_size)]


# --------------------------------------------------------------------------- evaluation
def entity_keys(entities: list[dict]) -> list[tuple[str, str]]:
    """(label, canonical text) pairs: the unit counted in the evaluation."""
    return [(e["label"], canonical_entity(e["label"], e["text"])) for e in entities]


def evaluate_entities(gold_docs: list[list[dict]], pred_docs: list[list[dict]]) -> dict:
    """Entity-level precision, recall and F1, per label and overall (micro-averaged).

    A predicted entity is correct if the same (label, canonical text) appears in the
    hand labels for that narrative; repeated mentions count separately.
    """
    from collections import Counter

    tp: Counter = Counter()
    fp: Counter = Counter()
    fn: Counter = Counter()
    for gold, pred in zip(gold_docs, pred_docs, strict=True):
        g, p = Counter(entity_keys(gold)), Counter(entity_keys(pred))
        for key in g | p:
            label = key[0]
            hit = min(g[key], p[key])
            tp[label] += hit
            fp[label] += p[key] - hit
            fn[label] += g[key] - hit

    def prf(t: int, f_p: int, f_n: int) -> dict:
        precision = t / (t + f_p) if t + f_p else 0.0
        recall = t / (t + f_n) if t + f_n else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "gold": t + f_n,
            "predicted": t + f_p,
        }

    per_label = {lab: prf(tp[lab], fp[lab], fn[lab]) for lab in ENTITY_LABELS}
    overall = prf(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    return {"per_label": per_label, "overall": overall, "documents": len(gold_docs)}
