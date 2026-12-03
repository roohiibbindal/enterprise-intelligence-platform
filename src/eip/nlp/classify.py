"""Product routing (task B): predict the product team from the narrative alone.

Only the narrative is used. Sub-product, issue and sub-issue are excluded because they
are chosen on the same intake form and would reveal the product.

Candidates, all tuned on VALIDATION macro-F1 (every product team counts equally,
however small):

* ``tfidf_linearsvc``: TF-IDF (1-2 grams) + linear SVM, the classic strong baseline.
* ``tfidf_logreg``: TF-IDF + multinomial logistic regression; gives probabilities,
  which the UI can show as routing confidence.
* ``minilm_logreg`` (optional): frozen MiniLM sentence embeddings + logistic regression.
  It needs the embedding cache from Milestone 5 (``train_dl.py --encoder minilm``).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    top_k_accuracy_score,
)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

from eip.config import AppConfig, Settings  # noqa: E402
from eip.data.pipeline import load_split  # noqa: E402
from eip.exceptions import ModelNotFoundError  # noqa: E402
from eip.ml.predict import models_dir  # noqa: E402
from eip.nlp.preprocess import model_text, normalize_text  # noqa: E402

logger = logging.getLogger(__name__)

ROUTER_FILE = "product_router.joblib"
COLUMNS = ["narrative", "narrative_hash", "product"]
INK, INK_2 = "#191919", "#666666"


@dataclass
class RouterResult:
    name: str
    best_params: dict[str, Any]
    val_macro_f1: float
    test: dict[str, Any]
    trials: list[dict[str, float]]
    fit_seconds: float


def _make(name: str, c: float, class_weight: str | None, seed: int):
    if name.endswith("linearsvc"):
        return LinearSVC(C=c, class_weight=class_weight, random_state=seed)
    return LogisticRegression(C=c, class_weight=class_weight, max_iter=1000, random_state=seed)


def softmax(scores: np.ndarray) -> np.ndarray:
    z = scores - scores.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def class_scores(model, X) -> np.ndarray:  # noqa: N803
    """Per-class probabilities (logistic regression) or softmaxed SVM margins."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    return softmax(model.decision_function(X))


def evaluate_router(y_true: pd.Series, scores: np.ndarray, classes: np.ndarray) -> dict:
    """Macro-F1, accuracy, top-2 accuracy and a per-class table."""
    pred = classes[scores.argmax(axis=1)]
    p, r, f, s = precision_recall_fscore_support(y_true, pred, labels=classes, zero_division=0)
    return {
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted")),
        "accuracy": float(accuracy_score(y_true, pred)),
        "top2_accuracy": float(top_k_accuracy_score(y_true, scores, k=2, labels=classes)),
        "per_class": [
            {
                "product": c,
                "precision": float(pi),
                "recall": float(ri),
                "f1": float(fi),
                "support": int(si),
            }
            for c, pi, ri, fi, si in zip(classes, p, r, f, s, strict=True)
        ],
    }


def plot_confusion(y_true, y_pred, classes, title: str, path: Path) -> Path:
    """Row-normalized confusion matrix: each row shows where one product's complaints went."""
    matrix = confusion_matrix(y_true, y_pred, labels=classes, normalize="true")
    short = [c.split(",")[0].replace(" or ", "/")[:24] for c in classes]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if matrix[i, j] >= 0.01:
                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]:.0%}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if matrix[i, j] > 0.5 else INK,
                )
    ax.set_xticks(range(len(classes)), short, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)), short, fontsize=8)
    ax.set_xlabel("Predicted product", fontsize=9, color=INK_2)
    ax.set_ylabel("Actual product (each row sums to 100%)", fontsize=9, color=INK_2)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=12)
    ax.tick_params(length=0, colors=INK)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def train_router(
    cfg: AppConfig, settings: Settings, include_embeddings: bool = False
) -> dict[str, Any]:
    """Train the routers, pick the champion on validation, save it and write the report."""
    import mlflow

    from eip.tracking.mlflow_utils import setup_mlflow

    seed = cfg.data.random_seed
    data = {s: load_split(cfg, s, columns=COLUMNS) for s in ("train", "validation", "test")}

    start = time.perf_counter()
    vectorizer = TfidfVectorizer(
        preprocessor=model_text,
        ngram_range=(1, cfg.ml.tfidf.ngram_max),
        min_df=cfg.ml.tfidf.min_df,
        max_features=cfg.nlp.router_max_features,
        sublinear_tf=True,
        dtype=np.float32,
    )
    features = {"tfidf": {"train": vectorizer.fit_transform(data["train"]["narrative"])}}
    for split in ("validation", "test"):
        features["tfidf"][split] = vectorizer.transform(data[split]["narrative"])
    logger.info(
        "TF-IDF: %d terms in %.0fs (fitted on train only)",
        len(vectorizer.vocabulary_),
        time.perf_counter() - start,
    )
    specs = ["tfidf_linearsvc", "tfidf_logreg"]
    if include_embeddings:
        from eip.embeddings.encoder import embed_narratives

        features["minilm"] = {s: embed_narratives(cfg, data[s]) for s in data}
        specs.append("minilm_logreg")

    setup_mlflow(cfg, settings, cfg.nlp.router_experiment_name)
    results: list[RouterResult] = []
    fitted: dict[str, Any] = {}
    for name in specs:
        X = features[name.split("_")[0]]  # noqa: N806
        trials, best = [], (None, -1.0, None)
        started = time.perf_counter()
        for c in cfg.nlp.router_c_grid:
            for weight in cfg.nlp.router_class_weights:
                model = _make(name, c, weight, seed).fit(X["train"], data["train"]["product"])
                score = f1_score(
                    data["validation"]["product"], model.predict(X["validation"]), average="macro"
                )
                trials.append({"C": c, "class_weight": weight, "val_macro_f1": round(score, 5)})
                logger.info(
                    "  %s C=%s class_weight=%s: validation macro-F1 %.4f", name, c, weight, score
                )
                if score > best[1]:
                    best = ({"C": c, "class_weight": weight}, float(score), model)
        best_params, best_score, model = best
        test = evaluate_router(
            data["test"]["product"], class_scores(model, X["test"]), model.classes_
        )
        result = RouterResult(
            name, best_params, best_score, test, trials, round(time.perf_counter() - started, 1)
        )
        results.append(result)
        fitted[name] = model
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"task": "product_routing", "milestone": "6"})
            mlflow.log_params(
                {
                    "model": name,
                    "train_rows": len(data["train"]),
                    **{f"best_{k}": str(v) for k, v in best_params.items()},
                }
            )
            mlflow.log_metric("val_macro_f1", best_score)
            mlflow.log_metrics({f"test_{k}": v for k, v in test.items() if k != "per_class"})
            mlflow.log_dict({"trials": trials, "per_class": test["per_class"]}, "router.json")
        logger.info(
            "%s: best %s, val macro-F1 %.4f, test macro-F1 %.4f, accuracy %.4f",
            name,
            best_params,
            best_score,
            test["macro_f1"],
            test["accuracy"],
        )

    champion = max(results, key=lambda r: r.val_macro_f1)
    model = fitted[champion.name]
    if champion.name.startswith("tfidf"):
        router = {"kind": "tfidf", "pipeline": Pipeline([("tfidf", vectorizer), ("clf", model)])}
    else:
        router = {"kind": "minilm", "classifier": model}
    router.update(
        model_name=champion.name,
        classes=list(model.classes_),
        val_macro_f1=champion.val_macro_f1,
        test=champion.test,
        trained_at_utc=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    models_dir(cfg).mkdir(parents=True, exist_ok=True)
    joblib.dump(router, models_dir(cfg) / ROUTER_FILE, compress=3)

    out = cfg.paths.reports_dir / "nlp"
    out.mkdir(parents=True, exist_ok=True)
    X_te = features[champion.name.split("_")[0]]["test"]  # noqa: N806
    plot_confusion(
        data["test"]["product"],
        model.predict(X_te),
        model.classes_,
        f"{champion.name}: where each product's complaints are routed (test)",
        out / "router_confusion_test.png",
    )
    report = {
        "built_at_utc": router["trained_at_utc"],
        "rows": {s: len(d) for s, d in data.items()},
        "champion": champion.name,
        "models": [r.__dict__ for r in results],
    }
    write_router_report(report, out)
    return report


def write_router_report(report: dict[str, Any], out_dir: Path) -> Path:
    (out_dir / "router_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    champ = next(m for m in report["models"] if m["name"] == report["champion"])
    lines = [
        "# Product router (task B)",
        "",
        f"Built {report['built_at_utc']} UTC by `scripts/train_nlp.py`. Input: narrative "
        f"text only. Rows: train {report['rows']['train']:,}, validation "
        f"{report['rows']['validation']:,}, test {report['rows']['test']:,}.",
        "",
        f"**Champion: `{report['champion']}`**, chosen on validation macro-F1.",
        "",
        "| Model | Best parameters | Validation macro-F1 | Test macro-F1 | Test accuracy | "
        "Test top-2 accuracy | Search time (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[
            f"| {m['name']} | `{m['best_params']}` | {m['val_macro_f1']:.4f} | "
            f"{m['test']['macro_f1']:.4f} | {m['test']['accuracy']:.4f} | "
            f"{m['test']['top2_accuracy']:.4f} | {m['fit_seconds']} |"
            for m in report["models"]
        ],
        "",
        "Top-2 accuracy: the right product is the router's first or second suggestion.",
        "",
        "## Champion per product (test)",
        "",
        "| Product | Precision | Recall | F1 | Test complaints |",
        "| --- | ---: | ---: | ---: | ---: |",
        *[
            f"| {c['product']} | {c['precision']:.3f} | {c['recall']:.3f} | {c['f1']:.3f} | "
            f"{c['support']:,} |"
            for c in sorted(champ["test"]["per_class"], key=lambda c: -c["support"])
        ],
        "",
        "![](router_confusion_test.png)",
        "",
    ]
    path = out_dir / "router_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def load_router(path: Path | None = None) -> dict[str, Any]:
    path = path or models_dir() / ROUTER_FILE
    if not path.is_file():
        raise ModelNotFoundError(f"No router at {path}. Run: python scripts\\train_nlp.py")
    return joblib.load(path)


def route(router: dict[str, Any], narrative: str, top_k: int = 3) -> list[dict[str, Any]]:
    """Top-k product suggestions for one narrative, best first, with scores summing to 1."""
    text = normalize_text(narrative)
    if router["kind"] == "tfidf":
        scores = class_scores(
            router["pipeline"].named_steps["clf"],
            router["pipeline"].named_steps["tfidf"].transform([text]),
        )[0]
    else:
        from eip.config import get_config
        from eip.embeddings.encoder import load_encoder

        vec = load_encoder(get_config()).encode([text], normalize_embeddings=True)
        scores = class_scores(router["classifier"], vec)[0]
    order = np.argsort(-scores)[:top_k]
    return [{"product": router["classes"][i], "score": round(float(scores[i]), 4)} for i in order]
