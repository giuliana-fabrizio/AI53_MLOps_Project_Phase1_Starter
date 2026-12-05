# AI53 MLOps Project - Phase 1 Lab Report

## Milestone 0 — Starter audit

| File / setting | Problem identified | Suggested fix |
|---|---|---|
| `src/reproducibility.py` | NumPy, PyTorch CPU and CUDA random generators are not seeded. DataLoader worker seeding and the generator are incomplete. | Seed all random generators and configure deterministic cuDNN behaviour. |
| `src/validate_data.py` | The data validation function is not implemented. Missing or corrupted images and incorrect class counts may go undetected. | Check splits, classes, expected image counts and full image decoding before preparation. |
| `src/provenance.py` | Run provenance collection is not implemented. The experiment cannot yet record its code revision, environment and data identity. | Record Git state, data identity, software versions, hardware/runtime, settings and MLflow Run ID. |
| `src/train.py` | Several MLflow logging steps are incomplete: provenance, parameters, dataset input, metrics, duration, artifacts and model signature. | Complete the MLflow logging workflow for every training run. |
| `dvc.yaml` | The DVC pipeline definition is missing. The validate, prepare, train and evaluate stages are not yet connected. | Define the four stages with their commands, dependencies, parameters and outputs. |
| `params.yaml` | `selection.run_id` is empty, so no trained MLflow Run has been selected for final evaluation. | Select a Run using validation metrics in Milestone 8 and record its ID. |
| `src/data.py` / `src/reproducibility.py` | DataLoader reproducibility depends on `make_generator` and `seed_worker`, which are currently incomplete. | Complete the reproducibility helpers and test deterministic data loading. |

## Engineering checkpoint 1 — Reproducibility

A working `model.pt` is not sufficient evidence that an experiment is reproducible. The file contains model weights, but does not necessarily identify the exact training data, source code revision, software environment, random seeds, hyperparameters or training procedure. These details must be recorded so that the experiment can be traced and repeated.

## Milestone 1 — Environment and reproducibility

- `pyproject.toml` declares the project metadata, Python compatibility and dependency requirements.
- `uv.lock` records the resolved dependency versions to make installations consistent.
- `.venv/` is the local virtual environment containing the project's installed Python packages. It should not be committed to Git.
- `src/reproducibility.py` was completed to seed Python, NumPy and PyTorch random generators.
- CUDA generators are seeded when CUDA is available.
- Deterministic cuDNN settings were configured.
- `seed_worker()` and `make_generator()` were implemented for reproducible DataLoader behaviour.

**Validation:** The reproducibility tests passed (3 tests).

**Checkpoint:** Does `random_state=42` guarantee bit-for-bit identical results on every CPU/GPU and software stack?

No. A fixed random seed improves reproducibility, but results may still differ across hardware, software versions, CUDA implementations and nondeterministic operations.

## Milestone 2 — Dataset acquisition and versioning

The dataset was downloaded and verified using the provided download script.

- SHA-256 checksums were successfully verified for the train, validation and test archives.
- The dataset contains three classes: `angular_leaf_spot`, `bean_rust` and `healthy`.

| Split | Images |
|---|---:|
| Train | 1,034 |
| Validation | 133 |
| Test | 128 |
| **Total** | **1,295** |

The raw dataset was added to DVC using `dvc add data/raw`.

A local DVC remote was configured to store the actual dataset files separately from Git.

**Checkpoint:** Git stores source code, configuration files and commit history. DVC stores the actual versioned dataset files and other DVC-managed artifacts.

Does `git push` transfer raw images? No. `git push` transfers Git-tracked files, including `data/raw.dvc`, but not the actual images stored by DVC. These require `dvc push`.

## Milestone 3 — Data validation

`src/validate_data.py` was implemented to validate the dataset before preparation.

The validation checks include:

- Expected train, validation and test splits.
- Expected class names.
- Expected number of images in each split.
- Supported image extensions.
- Successful image decoding to detect corrupted files.

The validation report is generated at `reports/data_quality.json`.

**Results:**
- Train: 1,034 images validated.
- Validation: 133 images validated.
- Test: 128 images validated.
- Total: 1,295 images validated.

**Validation:** The data validation tests passed (7 tests), and `python -m src.validate_data` returned PASS.

## Milestone 4 — DVC pipeline

A four-stage DVC pipeline was defined in `dvc.yaml`.

| Stage | Purpose | Main outputs |
|---|---|---|
| `validate` | Validate the raw dataset | `reports/data_quality.json` |
| `prepare` | Prepare and resize the dataset | `data/processed`, `reports/data_summary.json` |
| `train` | Train the CNN and record the experiment | `models/model.pt`, training reports and manifest |
| `evaluate` | Evaluate the selected model on the test set | Test metrics and confusion matrix |

The pipeline declares the dependencies, parameters and outputs required by each stage.

The model output is managed by DVC rather than Git.

The pipeline graph was checked using `dvc dag`, and DVC successfully executed the preparation and training stages during the baseline experiment.

## Milestone 5 — Provenance and MLflow experiment tracking

### Provenance

`src/provenance.py` was completed to generate a run manifest containing:

- Git commit information and working-tree status.
- Training dataset identity.
- MLflow Run ID and execution device.
- Random state.
- Python, PyTorch, torchvision, DVC and MLflow versions.
- Runtime and platform information.
- Training configuration and augmentation settings.

The manifest is saved as `reports/run_manifest.json`.

**Validation:** The provenance tests passed.

### MLflow tracking

`src/train.py` was completed to log the training process to MLflow.

Each run records:

- **Parameters:** image size, batch size, epochs, learning rate, dropout, random seed and augmentation settings.
- **Dataset input:** the training manifest is logged as a tracked MLflow dataset.
- **Metrics:** training loss, validation loss, validation accuracy and validation macro-F1 are recorded at each epoch.
- **Duration:** total training time is logged.
- **Artifacts:** training curves, training summary and run manifest.
- **Model:** the trained PyTorch model is logged with an input signature, example inputs and class metadata.

The MLflow experiment is named `bean-image-classification`.

**Validation:** The full test suite passed: 19 tests.

## Milestone 6 — Baseline experiment (Run A)

The first baseline training run was executed using:

`uv run --locked dvc repro train`

DVC successfully executed the required stages, and the training run was recorded in MLflow.

| Parameter / metric | Result |
|---|---|
| MLflow Run ID | `801a0696058c450fbce085d152ef78c3` |
| Device | CPU |
| Epochs | 4 |
| Learning rate | 0.001 |
| Dropout | 0.3 |
| Final training loss | 0.8664 |
| Final validation loss | 0.8314 |
| Final validation accuracy | 65.41% |
| Final validation macro-F1 | 0.6416 |
| Training duration | 8.22 seconds |

The best validation macro-F1 was **0.6515 at epoch 3**.

Macro-F1 is the primary model-selection metric because it gives equal importance to each of the three classes.

This baseline will be used to compare subsequent controlled experiments. The test set will remain reserved for the final evaluation after model selection.


## Milestone 7 — Controlled experiment: Run B

Run B was trained with a learning rate of 0.0003 instead of 0.001.
All other hyperparameters were kept unchanged from Run A.

- **MLflow Run ID:** `23b0e9a0e96c445ca603836adde5dbb1`
- **Final validation accuracy:** 61.65%
- **Final validation macro-F1:** 0.6091
- **Final validation loss:** 0.8927

Compared with Run A, Run B achieved lower validation accuracy and macro-F1 after four epochs.
The lower learning rate resulted in slower convergence during this short training schedule.

## Milestone 7 — Controlled experiment: Run C

Run C was trained with a dropout rate of 0.5 instead of 0.3.
All other hyperparameters were kept unchanged from Run A.

- **MLflow Run ID:** `860e076fa0ba46c7bfc97155f6443995`
- **Final validation accuracy:** 61.65%
- **Final validation macro-F1:** 0.6068
- **Final validation loss:** 0.8395
- **Best validation macro-F1:** 0.6511 (epoch 3)

Compared with Run A, Run C achieved a lower final validation macro-F1.
The higher dropout rate did not improve the final performance in this four-epoch training schedule.


## Milestone 8 — Final test evaluation

The selected model was Run A (`801a0696058c450fbce085d152ef78c3`), chosen based on its validation macro-F1 score.

The model was evaluated on the held-out test set containing 128 images.

- **Test accuracy:** 64.84%
- **Test macro-F1:** 0.6445
- **Selected MLflow Run ID:** `801a0696058c450fbce085d152ef78c3`

The test set was kept separate from training and model selection.
The final evaluation was successfully reproduced through the DVC pipeline.