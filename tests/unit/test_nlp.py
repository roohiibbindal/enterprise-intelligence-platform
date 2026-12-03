"""Tests for eip.nlp: normalization, router evaluation, entity extraction, NER metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eip.nlp.classify import class_scores, evaluate_router, softmax
from eip.nlp.ner import canonical_amount, canonical_entity, evaluate_entities
from eip.nlp.preprocess import model_text, normalize_text


def test_normalize_text_keeps_meaning():
    raw = "b'They said “no refund” – twice\\n{$5.00} XXXX'"
    out = normalize_text(raw)
    assert out == 'They said "no refund" - twice {$5.00} XXXX'


def test_model_text_placeholders():
    assert model_text("Paid {$5.00} to XXXX Bank") == "paid  moneyamount  to  redacted  bank"


def test_softmax_rows_sum_to_one():
    out = softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
    np.testing.assert_allclose(out.sum(axis=1), 1.0)
    assert out[0].argmax() == 2


def test_evaluate_router_metrics():
    classes = np.array(["A", "B", "C"])
    y = pd.Series(["A", "B", "C", "A"])
    scores = np.array([[0.8, 0.1, 0.1], [0.6, 0.3, 0.1], [0.1, 0.2, 0.7], [0.9, 0.05, 0.05]])
    m = evaluate_router(y, scores, classes)
    assert m["accuracy"] == 0.75
    assert m["top2_accuracy"] == 1.0  # B was the second choice
    b = next(c for c in m["per_class"] if c["product"] == "B")
    assert b["recall"] == 0.0 and b["support"] == 1


def test_class_scores_uses_softmax_without_predict_proba():
    class Margins:
        def decision_function(self, X):  # noqa: N803
            return np.array([[2.0, 0.0]])

    assert class_scores(Margins(), None)[0, 0] > 0.8


@pytest.mark.parametrize(
    ("label", "text", "canonical"),
    [
        ("MONEY", "{$1,200.00}", "1200.00"),
        ("MONEY", "$1200", "1200.00"),
        ("REGULATION", "Fair Credit Reporting Act", "FCRA"),
        ("REGULATION", "reg. e", "Regulation E (EFTA)"),
        ("REGULATION", "Section 609", "FCRA section 609"),
        ("ACCOUNT_TYPE", "car loan", "auto loan"),
        ("ORG", "  Wells  Fargo. ", "wells fargo"),
    ],
)
def test_canonical_entity(label, text, canonical):
    assert canonical_entity(label, text) == canonical


def test_canonical_amount_variants_match():
    assert canonical_amount("{$40.00}") == canonical_amount("$40") == "40.00"


def test_evaluate_entities_counts():
    gold = [
        [
            {"label": "REGULATION", "text": "FCRA"},
            {"label": "MONEY", "text": "$40"},
            {"label": "ORG", "text": "Wells Fargo"},
        ]
    ]
    pred = [
        [
            {"label": "REGULATION", "text": "Fair Credit Reporting Act"},  # same law
            {"label": "MONEY", "text": "{$40.00}"},  # same amount
            {"label": "ORG", "text": "Midland"},
        ]
    ]  # wrong org
    ev = evaluate_entities(gold, pred)
    assert ev["per_label"]["REGULATION"]["f1"] == 1.0
    assert ev["per_label"]["MONEY"]["precision"] == 1.0
    assert ev["per_label"]["ORG"]["precision"] == 0.0 and ev["per_label"]["ORG"]["recall"] == 0.0
    assert ev["overall"]["precision"] == pytest.approx(2 / 3, abs=1e-4)


@pytest.mark.smoke
def test_extractor_on_cfpb_style_text():
    from eip.nlp.ner import EntityExtractor

    text = (
        "On XX/XX/XXXX Wells Fargo charged me {$1,200.00} on my checking account. "
        "Under the Fair Credit Reporting Act I disputed. XXXX XXXX called me."
    )
    found = {(e.label, e.canonical) for e in EntityExtractor().extract(text)}
    assert ("MONEY", "1200.00") in found
    assert ("REGULATION", "FCRA") in found
    assert ("ACCOUNT_TYPE", "checking account") in found
    assert ("ORG", "wells fargo") in found
    assert not any(label == "ORG" and "xxxx" in canon for label, canon in found)


@pytest.mark.parametrize(
    "text", ["It violates Regulation E.", "See Reg. Z.", "under Regulation F. Then it"]
)
def test_single_letter_regulation_at_sentence_end(text):
    from eip.nlp.ner import EntityExtractor

    found = [e for e in EntityExtractor().extract(text) if e.label == "REGULATION"]
    assert len(found) == 1 and not found[0].canonical.endswith(".")
