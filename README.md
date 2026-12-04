# HW4 Speech Evidence Lab — Code

**Georgia Yixin Bai · DS7400 Deep Learning · HW4**

This code extends [HW3](https://github.com/Georg11a/deep-learning-assignment3) with frozen WavLM features, mean pooling, latent slots, DTW evidence supervision, and controlled hard-selection/RL experiments through Round 9.

## Code-only publication

This repository contains application/training code, experiment configurations and source contracts, tests, and execution documentation. At the author's request it does **not** publish the report, slides, audio, model weights, PCA/cache files, dataset manifests, or experiment-result archives. Those artifacts are retained locally. Cloning this repository alone is therefore not sufficient to run the pretrained demo or resume an old experiment.

AI assistance with the code and experimental workflow is disclosed in the separately submitted report. The project was inspired by ReaLVR and discussions about adapting its ideas to speech; this is not a reproduction of the paper or a claim of latent reasoning.

## Environment and core checks

Use Python 3.11 or 3.12 in a fresh environment:

```bash
git clone https://github.com/Georg11a/deep-learning-assignment4.git
cd deep-learning-assignment4
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p 'test_core.py'
```

The original HPC runs used a separate Linux/CUDA environment. Do not copy a Mac virtual environment to HPC. Exact reproduction may depend on the recorded original environment and artifacts, which are not included in this code-only publication.

## Application prerequisites

The application uses the fixed validation-selected M1 mean-pooling checkpoint, seed 23. To run it, first obtain the deployment bundle from the author and place it under `assets/deployment/`, preserving its manifest. Then:

```bash
python scripts/restore_deployment.py
python -m streamlit run app.py
```

The restore script checks hashes and refuses to overwrite differing existing files. The app additionally requires the original HW3 baseline weights under `assets/baselines/`, demonstration assets under `assets/demo/`, and its display summaries under `reports/test_full/`. These are intentionally not uploaded. The first audio analysis downloads the pinned WavLM backbone if it is not already cached. Inference runs on CPU by default.

## Experiments and resuming

- [Original Mac/HPC execution guide](docs/RUN_GUIDE_ZH.md)
- [Experimental protocol](docs/EXPERIMENT_PROTOCOL_ZH.md)
- `experiments/*round*/README_ZH.md` and `scripts/run_round*.sh`: the relevant round's preflight, smoke, run, summarize, and package steps.

Follow rounds in dependency order. Full reproduction needs CREMA-D audio, the original file manifest and baseline feature cache, earlier-round model outputs, and frame/PCA caches. Acquire those prerequisites before executing the scripts. The download script expects the separately retained `data/crema_files.txt`. Later rounds deliberately check source hashes and do not accept arbitrary replacement checkpoints.

Historical guides describe the full research workspace, including result/report paths and release-package checksum manifests. Those artifacts are not part of this code-only repository; references to them do not indicate that they were uploaded. The original supervised training and later resumable diagnostic runners have different restart semantics: follow the specific runner's instructions. Do not disable provenance checks to bypass missing or mismatched inputs.

## Layout

- `app.py`, `speechlab/`: local demo and feature/model/training/evaluation implementations.
- `configs/`: original model configurations and actor split.
- `experiments/`: Rounds 1–9 source, tests, and protocol contracts.
- `scripts/`, `slurm/`: execution, download, restoration, and cluster helpers.
- `tests/`, `verification/`: tests and audit scripts; original data/results are external prerequisites.
- `vendor/hw3/`: reused feature and baseline model definitions.

## Sources and boundaries

- [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D): acted speech and actor-intended labels; no raw recordings are distributed here.
- [WavLM](https://arxiv.org/abs/2110.13900): frozen pretrained speech representations.
- [ReaLVR](https://arxiv.org/abs/2609.34563): inspiration for weak evidence supervision.
- [HW2](https://github.com/georg11a/deep-learning-assignment2) and [HW3](https://github.com/Georg11a/deep-learning-assignment3): reused feature/baseline code.

No new license is asserted for third-party or reused code. Source licensing remains with its original authors. Dataset labels describe intended performances and do not establish a person's actual emotional or mental state.
