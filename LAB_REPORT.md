# AI53 MLOps Project - Phase 1 Lab Report

## Milestone 0 - Starter audit

| File / setting | Problem identified | Suggested fix |
|---|---|---|
| `src/reproducibility.py` | NumPy, PyTorch CPU and CUDA random generators are not seeded. DataLoader worker seeding and the generator are incomplete. | Seed all random generators and configure deterministic cuDNN behaviour. |
| `src/validate_data.py` | The data validation function is not implemented. Missing or corrupted images and incorrect class counts may go undetected. | Check splits, classes, expected image counts and full image decoding before preparation. |
| `src/provenance.py` | Run provenance collection is not implemented. The experiment cannot yet record its code revision, environment and data identity. | Record Git state, data identity, software versions, hardware/runtime, settings and MLflow Run ID. |
| `src/train.py` | Several MLflow logging steps are incomplete: provenance, parameters, dataset input, metrics, duration, artifacts and model signature. | Complete the MLflow logging workflow for every training run. |
| `dvc.yaml` | The DVC pipeline definition is missing. The validate, prepare, train and evaluate stages are not yet connected. | Define the four stages with their commands, dependencies, parameters and outputs. |
| `params.yaml` | `selection.run_id` is empty, so no trained MLflow Run has been selected for final evaluation. | Select a Run using validation metrics in Milestone 8 and record its ID. |
| `src/data.py` / `src/reproducibility.py` | DataLoader reproducibility depends on `make_generator` and `seed_worker`, which are currently incomplete. | Complete the reproducibility helpers and test deterministic data loading. |

## Engineering checkpoint 1

A working `model.pt` is not sufficient evidence that an experiment is reproducible. The file contains model weights, but does not necessarily identify the exact training data, source code revision, software environment, random seeds, hyperparameters or training procedure. These details must be recorded so that the experiment can be traced and repeated.

## Milestone 1 - Environment files

- `pyproject.toml` declares the project metadata, Python compatibility and dependency requirements.
- `uv.lock` records the resolved dependency versions to make installations consistent.
- `.venv/` is the local virtual environment containing the project's installed Python packages. It should not be committed to Git.


## Milestone 1 — Reproducibility

**Checkpoint:** Does `random_state=42` guarantee bit-for-bit identical results on every CPU/GPU and software stack?

No. A fixed random seed improves reproducibility, but results may still differ across hardware, software versions, CUDA implementations and nondeterministic operations.


## Engineering checkpoint 3 — Git and DVC

- **Git remote:** stores the source code, configuration files and commit history.
- **DVC remote:** stores the actual versioned dataset files and other DVC-managed artifacts.
- **Does git push transfer raw images?** No. `git push` transfers Git-tracked files, including `data/raw.dvc`, but not the actual images stored by DVC. These require `dvc push`.


## Engineering checkpoint 4 — Experiment tracking with MLflow

MLflow records the information needed to compare and reproduce training runs:

- **Parameters:** image size, batch size, epochs, learning rate, dropout, random seed and augmentation settings.
- **Dataset input:** the training manifest is logged as a tracked MLflow dataset.
- **Metrics:** training loss, validation loss, validation accuracy and validation macro-F1 are recorded at each epoch.
- **Artifacts:** training curves, training summary and run manifest are stored with the run.
- **Model:** the trained PyTorch model is logged with an input signature, example inputs and class metadata.
- **Provenance:** the run manifest records the Git revision, dataset identity, environment, configuration and MLflow Run ID.

The provenance tests and full test suite pass (19 tests).