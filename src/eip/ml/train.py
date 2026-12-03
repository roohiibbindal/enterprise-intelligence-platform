"""Train, tune, evaluate and register the relief-risk models (task A).

Protocol (the same for every model, so the comparison is fair):

1. Feature transformers are fitted on the TRAIN split only, then applied to the
   validation and test splits.
2. Random search: each candidate is fitted on train and scored on VALIDATION
   (PR-AUC). The best candidate is kept.
3. The decision threshold is chosen on VALIDATION (``ml.target_recall``).
4. TEST is scored once, at the end, for the comparison table.
5. The champion is the model with the best VALIDATION PR-AUC. Test results never
   influence any choice.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import lightgbm
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline

from eip.config import AppConfig, Settings
from eip.data.pipeline import load_split
from eip.exceptions import DataValidationError
from eip.features.build import INPUT_COLUMNS, build_features
from eip.ml.evaluate import (
    calibration_gap_by_group,
    choose_threshold,
    compute_metrics,
    plot_calibration,
    plot_pr_curves,
)
from eip.ml.explain import global_importance, plot_global_importance
from eip.ml.models import MODEL_SPECS, ModelSpec
from eip.ml.predict import CHAMPION_FILE, models_dir

logger = logging.getLogger(__name__)

BASELINE = "baseline_prior"


@dataclass
class ModelResult:
    name: str
    description: str
    feature_kind: str
    best_params: dict[str, Any]
    threshold: float
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]
    n_features: int
    search_seconds: float
    trials: list[dict[str, Any]] = field(default_factory=list)
    run_id: str | None = None
    model_uri: str | None = None


def load_modelling_data(cfg: AppConfig) -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    """Train/validation/test frames restricted to rows with a resolved outcome."""
    data = {}
    for split in ("train", "validation", "test"):
        frame = load_split(cfg, split)
        frame = frame.loc[frame["target_relief"].notna()].reset_index(drop=True)
        if frame.empty:
            raise DataValidationError(f"No labelled rows in split '{split}'")
        data[split] = (frame, frame["target_relief"].to_numpy(dtype=int))
    return data


def data_fingerprint(frame: pd.DataFrame) -> str:
    """Short hash of the training rows, logged so a run can be tied to its exact data."""
    ids = np.sort(frame["complaint_id"].to_numpy())
    return hashlib.sha1(ids.tobytes()).hexdigest()[:12]


def _clean_params(params: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in params.items():
        if isinstance(value, float | np.floating):
            value = round(float(value), 6)
        out[key] = value
    return out


def _fit(spec: ModelSpec, model, X_tr, y_tr, X_va, y_va):  # noqa: N803
    if spec.early_stopping:
        model.fit(
            X_tr,
            y_tr,
            eval_X=X_va,
            eval_y=y_va,
            callbacks=[lightgbm.early_stopping(100, verbose=False)],
        )
    else:
        model.fit(X_tr, y_tr)
    return model


def search(spec: ModelSpec, X_tr, y_tr, X_va, y_va, n_iter: int, seed: int, n_jobs: int):  # noqa: N803
    """Random search scored on validation. Returns (best_model, best_params, trials)."""
    candidates = (
        list(ParameterSampler(spec.param_space, n_iter=n_iter, random_state=seed))
        if spec.param_space
        else [{}]
    )
    best_model, best_params, best_score, trials = None, {}, -np.inf, []
    for i, params in enumerate(candidates):
        start = time.perf_counter()
        model = _fit(spec, spec.make(seed, n_jobs).set_params(**params), X_tr, y_tr, X_va, y_va)
        score = float(average_precision_score(y_va, model.predict_proba(X_va)[:, 1]))
        trial = {"trial": i, **_clean_params(params), "val_pr_auc": round(score, 5)}
        trial["fit_seconds"] = round(time.perf_counter() - start, 1)
        if spec.early_stopping:
            trial["best_iteration"] = int(model.best_iteration_)
        trials.append(trial)
        logger.info(
            "  %s trial %d/%d: val PR-AUC %.4f (%.0fs) %s",
            spec.name,
            i + 1,
            len(candidates),
            score,
            trial["fit_seconds"],
            _clean_params(params),
        )
        if score > best_score:
            best_model, best_params, best_score = model, _clean_params(params), score
    return best_model, best_params, trials


def train_relief_models(
    cfg: AppConfig,
    settings: Settings,
    model_names: list[str] | None = None,
    register: bool = True,
) -> dict[str, Any]:
    """Train every selected model, save bundles, write reports, register the champion."""
    import mlflow  # imported here so the rest of the package does not pay its import cost

    from eip.tracking.mlflow_utils import SKOPS_TRUSTED_TYPES, setup_mlflow

    ml = cfg.ml
    seed = cfg.data.random_seed
    specs = [s for s in MODEL_SPECS if model_names is None or s.name in model_names]
    if not specs:
        raise DataValidationError(f"No known models in {model_names}")

    data = load_modelling_data(cfg)
    (train_df, y_tr), (val_df, y_va), (test_df, y_te) = (
        data["train"],
        data["validation"],
        data["test"],
    )
    fingerprint = data_fingerprint(train_df)
    logger.info("Labelled rows: train %d, validation %d, test %d", len(y_tr), len(y_va), len(y_te))

    setup_mlflow(cfg, settings, ml.experiment_name)
    out_models = models_dir(cfg)
    out_models.mkdir(parents=True, exist_ok=True)
    reports = cfg.paths.reports_dir / "ml"
    reports.mkdir(parents=True, exist_ok=True)

    features_cache: dict[str, tuple[Any, Any, Any, Any]] = {}
    results: list[ModelResult] = []
    bundles: dict[str, dict[str, Any]] = {}
    test_scores: dict[str, np.ndarray] = {}

    for spec in specs:
        logger.info("=== %s: %s", spec.name, spec.description)
        if spec.feature_kind not in features_cache:
            start = time.perf_counter()
            transformer = build_features(ml, spec.feature_kind)
            X_tr = transformer.fit_transform(train_df)  # noqa: N806 - fitted on TRAIN only
            features_cache[spec.feature_kind] = (
                transformer,
                X_tr,
                transformer.transform(val_df),
                transformer.transform(test_df),
            )
            logger.info(
                "Built '%s' features: %d columns in %.0fs",
                spec.feature_kind,
                X_tr.shape[1],
                time.perf_counter() - start,
            )
        transformer, X_tr, X_va, X_te = features_cache[spec.feature_kind]  # noqa: N806

        start = time.perf_counter()
        n_iter = ml.search_iterations.get(spec.search_key or "", 1)
        model, best_params, trials = search(spec, X_tr, y_tr, X_va, y_va, n_iter, seed, ml.n_jobs)
        search_seconds = time.perf_counter() - start

        s_va = model.predict_proba(X_va)[:, 1]
        s_te = model.predict_proba(X_te)[:, 1]
        threshold = choose_threshold(y_va, s_va, ml.target_recall)
        result = ModelResult(
            name=spec.name,
            description=spec.description,
            feature_kind=spec.feature_kind,
            best_params=best_params,
            threshold=threshold,
            val_metrics=compute_metrics(y_va, s_va, threshold),
            test_metrics=compute_metrics(y_te, s_te, threshold),
            n_features=int(X_tr.shape[1]),
            search_seconds=round(search_seconds, 1),
            trials=trials,
        )
        test_scores[spec.name] = s_te

        pipeline = Pipeline([("features", transformer), ("model", model)])
        bundle = {
            "pipeline": pipeline,
            "threshold": threshold,
            "model_name": spec.name,
            "feature_kind": spec.feature_kind,
            "input_columns": INPUT_COLUMNS,
            "best_params": best_params,
            "val_metrics": result.val_metrics,
            "test_metrics": result.test_metrics,
            "train_data_hash": fingerprint,
            "trained_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            # Training feature means: needed for linear SHAP explanations.
            "feature_means": np.asarray(X_tr.mean(axis=0)).ravel(),
        }

        with mlflow.start_run(run_name=spec.name) as run:
            mlflow.set_tags({"task": "relief_risk", "milestone": "4", "model": spec.name})
            mlflow.log_params(
                {
                    "model": spec.name,
                    "feature_kind": spec.feature_kind,
                    "n_features": result.n_features,
                    "train_rows": len(y_tr),
                    "train_data_hash": fingerprint,
                    "target_recall": ml.target_recall,
                    "search_trials": len(trials),
                    "random_seed": seed,
                    **{f"best_{k}": v for k, v in best_params.items()},
                }
            )
            mlflow.log_metrics({f"val_{k}": v for k, v in result.val_metrics.items()})
            mlflow.log_metrics({f"test_{k}": v for k, v in result.test_metrics.items()})
            for t in trials:
                mlflow.log_metric("trial_val_pr_auc", t["val_pr_auc"], step=t["trial"])
            mlflow.log_dict({"trials": trials}, "search_trials.json")
            model_info = mlflow.sklearn.log_model(
                pipeline, name="model", skops_trusted_types=SKOPS_TRUSTED_TYPES
            )
            result.run_id = run.info.run_id
            result.model_uri = model_info.model_uri
        bundle["mlflow_run_id"] = result.run_id

        joblib.dump(bundle, out_models / f"relief_{spec.name}.joblib", compress=3)
        bundles[spec.name] = bundle
        results.append(result)
        logger.info(
            "%s: val PR-AUC %.4f | test PR-AUC %.4f | threshold %.3f | %.0fs",
            spec.name,
            result.val_metrics["pr_auc"],
            result.test_metrics["pr_auc"],
            threshold,
            search_seconds,
        )

    # Champion: best VALIDATION PR-AUC among real models (never chosen on test).
    contenders = [r for r in results if r.name != BASELINE] or results
    champion = max(contenders, key=lambda r: r.val_metrics["pr_auc"])
    joblib.dump(bundles[champion.name], out_models / CHAMPION_FILE, compress=3)
    version = None
    if register and champion.model_uri:
        from eip.tracking.mlflow_utils import register_champion

        version = register_champion(champion.model_uri, ml.registered_model_name)

    # Reports and charts.
    plot_pr_curves(
        {r.name: (y_te, test_scores[r.name]) for r in results if r.name != BASELINE},
        base_rate=float(y_te.mean()),
        path=reports / "pr_curves_test.png",
    )
    plot_calibration(
        y_te, test_scores[champion.name], champion.name, reports / "calibration_champion.png"
    )
    sample = val_df.sample(min(ml.shap_sample_rows, len(val_df)), random_state=seed)
    importance = global_importance(bundles[champion.name], sample)
    plot_global_importance(importance, champion.name, reports / "shap_top_features.png")

    # Concept-drift diagnostic: where does the champion's calibration break on test?
    company_gaps = calibration_gap_by_group(test_df["company"], y_te, test_scores[champion.name])

    report = {
        "built_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "rows": {"train": len(y_tr), "validation": len(y_va), "test": len(y_te)},
        "train_data_hash": fingerprint,
        "target_recall": ml.target_recall,
        "champion": champion.name,
        "registered_version": version,
        "models": [r.__dict__ for r in results],
        "shap_top_features": importance.round(5).to_dict(orient="records"),
        "test_company_calibration_gaps": company_gaps.head(8)
        .reset_index()
        .to_dict(orient="records"),
    }
    write_ml_report(report, reports)
    return report


def test_winner_note(report: dict[str, Any]) -> list[str]:
    """Say so plainly when another model beats the champion on test."""
    real = [m for m in report["models"] if m["name"] != BASELINE]
    if not real:
        return []
    best = max(real, key=lambda m: m["test_metrics"]["pr_auc"])
    if best["name"] == report["champion"]:
        return []
    champ = next(m for m in real if m["name"] == report["champion"])
    return [
        f"On test, `{best['name']}` scores PR-AUC {best['test_metrics']['pr_auc']:.4f} vs "
        f"{champ['test_metrics']['pr_auc']:.4f} for the champion. The champion is chosen on "
        "validation only, so this is reported, not acted on.",
        "",
    ]


def write_ml_report(report: dict[str, Any], out_dir: Path) -> Path:
    """Model comparison as JSON and Markdown."""
    (out_dir / "model_comparison.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    models = report["models"]

    def row(r: dict, split: str) -> str:
        m = r[f"{split}_metrics"]
        return (
            f"| {r['name']} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['brier']:.4f} | "
            f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
            f"{m['flagged_share']:.1%} | {m['top20_capture']:.1%} |"
        )

    header = (
        "| Model | PR-AUC | ROC-AUC | Brier | Precision | Recall | F1 | Flagged | "
        "Top-20% capture |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    lines = [
        "# Relief-risk model comparison",
        "",
        f"Built {report['built_at_utc']} UTC by `scripts/train_ml.py`. Labelled rows: "
        f"train {report['rows']['train']:,}, validation {report['rows']['validation']:,}, "
        f"test {report['rows']['test']:,}.",
        "",
        f"**Champion: `{report['champion']}`**, chosen on validation PR-AUC. The decision "
        f"threshold of each model is chosen on validation to catch "
        f"{report['target_recall']:.0%} of relief cases; test metrics use that threshold.",
        "",
        *test_winner_note(report),
        "## Test split (May-Jun 2026), scored once",
        "",
        header,
        *[row(r, "test") for r in models],
        "",
        "## Validation split (Mar-Apr 2026), used for every choice",
        "",
        header,
        *[row(r, "val") for r in models],
        "",
        "Top-20% capture: share of all relief cases that fall in the 20% of complaints the "
        "model scores highest (a random ranking captures 20%).",
        "",
        "## Search summary",
        "",
        "| Model | Features | Columns | Trials | Search time (s) | Best parameters |",
        "| --- | --- | ---: | ---: | ---: | --- |",
        *[
            f"| {r['name']} | {r['feature_kind']} | {r['n_features']:,} | {len(r['trials'])} | "
            f"{r['search_seconds']} | `{r['best_params']}` |"
            for r in models
        ],
        "",
        "## Concept-drift check on test: champion calibration by company",
        "",
        "Companies with at least 100 labelled test complaints, largest gap between the "
        "predicted and observed relief rate first. A large gap means the company's "
        "behaviour changed after the training months; Milestone 11 monitors this.",
        "",
        "| Company | Rows | Predicted | Observed | Gap |",
        "| --- | ---: | ---: | ---: | ---: |",
        *[
            f"| {g['group']} | {g['rows']} | {g['predicted']:.1%} | {g['observed']:.1%} | "
            f"{g['gap']:+.1%} |"
            for g in report["test_company_calibration_gaps"]
        ],
        "",
        "## Charts",
        "",
        "![](pr_curves_test.png)",
        "",
        "![](calibration_champion.png)",
        "",
        "![](shap_top_features.png)",
        "",
    ]
    path = out_dir / "model_comparison.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
