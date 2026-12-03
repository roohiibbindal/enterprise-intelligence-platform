"""Guards for the Docker and CI files: no secrets or data in the image, valid commands."""

from __future__ import annotations

import yaml

from eip.config import PROJECT_ROOT

COMPOSE = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
IGNORED = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8").split()


def test_image_never_contains_secrets_or_data():
    for entry in (".env", "data/", "artifacts/", "logs/", ".venv/", ".git/"):
        assert entry in IGNORED, entry


def test_compose_commands_point_at_real_scripts():
    for name in ("api", "ui"):
        command = COMPOSE["services"][name]["command"]
        assert (PROJECT_ROOT / command[1]).is_file(), command


def test_compose_publishes_ports_on_localhost_only():
    for name in ("api", "ui"):
        for port in COMPOSE["services"][name]["ports"]:
            assert port.startswith("127.0.0.1:"), port


def test_containers_do_not_reuse_the_host_mlflow_store():
    env = COMPOSE["x-common"]["environment"]
    assert env["MLFLOW_TRACKING_URI"].endswith("mlflow-docker.db")
    assert env["LLM_BASE_URL"].startswith("${EIP_DOCKER_LLM_URL")  # not "localhost"


def test_dockerfile_runs_as_non_root():
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "\nUSER app\n" in dockerfile and "libgomp1" in dockerfile


def test_ci_runs_lint_tests_and_docker_build():
    ci = yaml.safe_load((PROJECT_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    steps = " ".join(str(s.get("run", "")) for s in ci["jobs"]["test"]["steps"])
    assert "ruff check" in steps and "pytest" in steps
    assert any("docker build" in str(s.get("run", "")) for s in ci["jobs"]["docker"]["steps"])
