"""Enterprise Intelligence Platform: complaint resolution and regulatory research assistant."""

__version__ = "0.1.0"

import os as _os

# MLflow prints an AI-assistant banner when imported; it is noise in our logs. Set here so
# it applies before any module in this package imports MLflow.
_os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
