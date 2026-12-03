"""MLflow setup shared by every training script.

Tracking data goes to a local SQLite database (needed for the model registry) and
artifacts to ``artifacts/mlflow``. Both paths are anchored to the project root, so it
does not matter which folder a script is started from.
"""

from __future__ import annotations

import logging

import mlflow

from eip.config import AppConfig, Settings

logger = logging.getLogger(__name__)

# MLflow saves scikit-learn models with skops, which refuses to load any type it does not
# know. These are the only extra types our pipelines contain: our own feature code and
# the model classes of pinned libraries. Listing them explicitly (instead of trusting
# everything) keeps the safety check meaningful.
SKOPS_TRUSTED_TYPES = [
    "eip.features.text.NarrativeStats",
    "eip.features.text.fill_missing_categories",
    "eip.features.text.preprocess_for_tfidf",
    "sklearn.tree._tree.Tree",
    "collections.OrderedDict",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
]


def setup_mlflow(cfg: AppConfig, settings: Settings, experiment_name: str) -> str:
    """Point MLflow at the project's tracking store and select (or create) the experiment."""
    uri = settings.resolved_mlflow_uri
    mlflow.set_tracking_uri(uri)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        artifact_root = cfg.paths.artifacts_dir / "mlflow"
        artifact_root.mkdir(parents=True, exist_ok=True)
        experiment_id = mlflow.create_experiment(
            experiment_name, artifact_location=artifact_root.as_uri()
        )
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_name)
    logger.info("MLflow tracking at %s, experiment '%s'", uri, experiment_name)
    return experiment_id


def register_champion(model_uri: str, model_name: str, alias: str = "champion") -> str:
    """Register a logged model and point ``alias`` at the new version. Returns the version.

    ``model_uri`` is the URI MLflow returned when the model was logged
    (``models:/<model_id>`` in MLflow 3).
    """
    version = mlflow.register_model(model_uri, model_name).version
    mlflow.MlflowClient().set_registered_model_alias(model_name, alias, version)
    logger.info("Registered %s version %s as '%s'", model_name, version, alias)
    return str(version)
