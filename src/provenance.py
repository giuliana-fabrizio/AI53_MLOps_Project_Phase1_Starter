from __future__ import annotations

import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

import torch


def training_data_identity(
    train_manifest: Path = Path("data/processed/manifests/train.csv"),
    validation_manifest: Path = Path("data/processed/manifests/validation.csv"),
) -> str:
    """Return a deterministic identity for the training + validation manifests.

    This helper is provided because the final evaluator uses the same identity
    to verify that the selected MLflow Run matches the current prepared data.
    Do not hard-code the value.
    """
    paths = (train_manifest, validation_manifest)
    if any(not path.exists() for path in paths):
        return "unavailable"

    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _get_git_info() -> dict[str, str | bool | None]:
    def _run_git(args: list[str]) -> str | None:
        try:
            proc = subprocess.run(
                ["git", *args],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            return proc.stdout.strip()
        except Exception:
            return None

    commit_sha = _run_git(["rev-parse", "HEAD"])
    status_porcelain = _run_git(["status", "--porcelain"])

    return {
        "commit_sha": commit_sha,
        "dirty": bool(status_porcelain) if status_porcelain is not None else None,
    }


def _get_package_version(dist_name: str) -> str | None:
    try:
        return metadata.version(dist_name)
    except metadata.PackageNotFoundError:
        return None


def _get_runtime_info(device: str) -> dict:
    cuda_available = torch.cuda.is_available()
    cuda_info: dict[str, object] = {
        "available": cuda_available,
        "version": torch.version.cuda if cuda_available else None,
        "device_count": torch.cuda.device_count() if cuda_available else 0,
    }
    if cuda_available and torch.cuda.device_count() > 0:
        cuda_info["device_name"] = torch.cuda.get_device_name(0)

    return {
        "device": device,
        "platform": platform.platform(),
        "os": platform.system(),
        "os_release": platform.release(),
        "architecture": platform.machine(),
        "python_version": sys.version.split()[0],
        "versions": {
            "python": platform.python_version(),
            "torch": _get_package_version("torch") or getattr(torch, "__version__", None),
            "torchvision": _get_package_version("torchvision"),
            "dvc": _get_package_version("dvc"),
            "mlflow": _get_package_version("mlflow"),
        },
        "cuda": cuda_info,
    }



def build_run_manifest(params: dict, device: str, mlflow_run_id: str) -> dict:
    """Build experiment provenance metadata."""
    params = params or {}

    data_params = params.get("data", {})
    train_params = params.get("train", {})
    augmentation = params.get("augmentation", {})

    runtime = _get_runtime_info(device)

    return {
        "git": _get_git_info(),

        "data": {
            "training_data_identity": training_data_identity(),
        },

        "execution": {
            "mlflow_run_id": mlflow_run_id,
            "device": device,
            "random_state": train_params.get("random_state"),
        },

        "environment": {
            "platform": runtime["platform"],
            "os": runtime["os"],
            "os_release": runtime["os_release"],
            "architecture": runtime["architecture"],
            "python": runtime["versions"]["python"],
            "torch": runtime["versions"]["torch"],
            "torchvision": runtime["versions"]["torchvision"],
            "dvc": runtime["versions"]["dvc"],
            "mlflow": runtime["versions"]["mlflow"],
            "cuda": runtime["cuda"],
        },

        "configuration": {
            "image_size": data_params.get("image_size"),
            "batch_size": train_params.get("batch_size"),
            "epochs": train_params.get("epochs"),
            "learning_rate": train_params.get("learning_rate"),
            "dropout": train_params.get("dropout"),
            "random_state": train_params.get("random_state"),
            "augmentation_enabled": augmentation.get("enabled", False),
            "horizontal_flip": augmentation.get("horizontal_flip"),
            "rotation_degrees": augmentation.get("rotation_degrees"),
        },
    }



def write_run_manifest(params: dict, device: str, mlflow_run_id: str, path: Path) -> dict:
    manifest = build_run_manifest(params, device, mlflow_run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest