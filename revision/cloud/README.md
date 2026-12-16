# Cloud training on a Linux NVIDIA GPU

These files prepare a later RunPod Secure Cloud run. They do not rent a machine, upload data, or start training by themselves.

The local Mac virtual environments stay as they are. `revision/requirements-cloud.txt` is installed only inside the virtual environment created on the Linux instance.

## Required environment

- Linux x86_64
- Python 3.11 (the setup script refuses any other version)
- NVIDIA driver that supports CUDA 12.3 (driver 525.60.13 or newer)
- Persistent disk mounted at `/workspace`, with about 40 GB free
- Repository at `/workspace/Pose-Invariant-Face-Recognition`
- Extracted dataset at `/workspace/pifr_data`

TensorFlow 2.16.2, Keras 3.10.0, NumPy 1.26.4, and Pillow 11.3.0 are pinned in `revision/requirements-cloud.txt`. The TensorFlow pin uses the `and-cuda` extra, which installs the CUDA 12.3 user-space libraries for this release (cuDNN 8.9.7.29 and the matching NVIDIA pip wheels). Those wheels are Linux packages. The host still needs a compatible NVIDIA driver. Check it with `nvidia-smi` before setup.

Install the requirements file in one `pip` command. TensorFlow needs `ml-dtypes` 0.3.x, `protobuf` below 5, and `tensorboard` below 2.17. Keras does not pin `ml-dtypes`, so upgrading those packages separately can break the environment. NumPy must stay on 1.26.4. NumPy 2 is outside the range TensorFlow 2.16.2 accepts on Python 3.11.

Image decoding during training uses TensorFlow. Pillow is pinned so the cloud image library matches the local one.

## Directory structure

```text
/workspace/Pose-Invariant-Face-Recognition/          repository
/workspace/Pose-Invariant-Face-Recognition/revision/.venv-cloud/
/workspace/pifr_data/                                extracted archive
    originals/                                       dataset root
    augmentation/                                    augmentation root
    manifests/augmented_train.csv
    manifests/validation.csv
    manifests/class_mapping.json
    dataset_info.json
    checksums.sha256
/workspace/cache/keras/                              ImageNet weight cache
/workspace/experiments/preflight/
/workspace/experiments/pilot_fusion_mtl/             3-epoch pilot only
/workspace/experiments/recognition_only/
/workspace/experiments/independent_mtl/
/workspace/experiments/fusion_mtl/
/workspace/experiments/fusion_no_landmark_supervision/
```

`/workspace` is the persistent volume. Home directories and the container disk outside `/workspace` are not a safe place for the dataset, weights, or checkpoints. The scripts set `KERAS_HOME=/workspace/cache/keras` so ImageNet weights survive a restart.

The pilot directory is separate from `fusion_mtl`. A finished pilot is not the scientific fusion run.

## Archive transfer

On the local machine the archive and its sidecar are:

```text
revision/outputs/cloud/pifr_training_data.tar.gz
revision/outputs/cloud/pifr_training_data.tar.gz.sha256
```

Copy both files to `/workspace` on the instance. Two practical options are the RunPod file browser and `scp`. Replace the host with the address shown in the RunPod console, and use the SSH key configured there. Keep access tokens and passwords out of this repository and out of these scripts.

```bash
scp revision/outputs/cloud/pifr_training_data.tar.gz \
    revision/outputs/cloud/pifr_training_data.tar.gz.sha256 \
    USER@HOST:/workspace/
```

Place the repository itself at `/workspace/Pose-Invariant-Face-Recognition` by the same copy or by a clone. Leave the archive outside the git checkout.

The archive contains training and validation files only. It has no test split.

## Checksum verification

On the instance:

```bash
cd /workspace
sha256sum -c pifr_training_data.tar.gz.sha256
```

`sha256sum` must report `OK` before extraction. The sidecar hash is the hash of the archive file that was produced locally. A later rebuild can have a different hash because the gzip header carries a timestamp; the sidecar is the hash to check.

## Extraction

Extract beside the repository, not inside it:

```bash
cd /workspace
tar -xzf pifr_training_data.tar.gz
cd /workspace/pifr_data
sha256sum -c checksums.sha256
```

Extraction creates `/workspace/pifr_data`. The internal checksum file lists every archived file except itself, with paths relative to `pifr_data/`. Every line must be `OK`.

The training code then uses:

| Setting | Path |
| --- | --- |
| Dataset root | `/workspace/pifr_data/originals` |
| Augmentation root | `/workspace/pifr_data/augmentation` |
| Training manifest | `/workspace/pifr_data/manifests/augmented_train.csv` |
| Validation manifest | `/workspace/pifr_data/manifests/validation.csv` |
| Class mapping | `/workspace/pifr_data/manifests/class_mapping.json` |

## Environment setup

From the instance:

```bash
bash /workspace/Pose-Invariant-Face-Recognition/revision/cloud/setup_environment.sh
source /workspace/Pose-Invariant-Face-Recognition/revision/.venv-cloud/bin/activate
```

The script creates `revision/.venv-cloud` with Python 3.11 and installs `revision/requirements-cloud.txt` there. It leaves system Python unchanged. The CUDA libraries come from the TensorFlow extra, so a separate CUDA toolkit install is unnecessary when the driver is new enough.

If `python3.11` has another name, pass it explicitly:

```bash
PYTHON_BIN=python3.11 bash revision/cloud/setup_environment.sh
```

## GPU verification

```bash
cd /workspace/Pose-Invariant-Face-Recognition
source revision/.venv-cloud/bin/activate
export KERAS_HOME=/workspace/cache/keras
python revision/cloud/check_gpu.py
```

The script prints Python, TensorFlow, Keras, CUDA build information, the GPU model and memory when `nvidia-smi` or TensorFlow can see them, and the device used for a 256 by 256 matrix multiplication. It enables GPU memory growth before that computation. If TensorFlow has no GPU, the build is not a CUDA build, or the multiplication is not placed on a GPU, the script exits with an error. It does not continue on CPU.

A missing `nvidia-smi` binary is recorded in the JSON and is not, by itself, a failure when TensorFlow can still use the GPU.

## Preflight command

Run this after checksum verification and GPU verification. It downloads ImageNet weights for ResNet50 and EfficientNetV2B0 into `KERAS_HOME`, builds `fusion_mtl` from `revision/configs/fusion_mtl.json`, and runs one batch of two training images. It does not start the epoch loop and it does not read a test manifest.

```bash
cd /workspace/Pose-Invariant-Face-Recognition
source revision/.venv-cloud/bin/activate
export KERAS_HOME=/workspace/cache/keras
python revision/cloud/preflight.py
```

The report is printed and written to `/workspace/experiments/preflight/preflight_report.json`. It includes the training and validation counts, output shapes, trainable parameter counts after the config's freeze settings, and approximate GPU memory.

The freeze settings, loss weights, optimizer, and epoch count in the config stay as they are. Those values are provisional and are not a selected final hyperparameter set.

## Pilot training command

The pilot trains `fusion_mtl` for 3 epochs on the complete training and validation sets. Batch size is 32, seed is 42, both backbones use ImageNet weights, and mixed precision is off. Outputs go to `/workspace/experiments/pilot_fusion_mtl`.

```bash
bash /workspace/Pose-Invariant-Face-Recognition/revision/cloud/run_pilot.sh
```

The pilot does not write into the scientific experiment directories. A second launch into a non-empty pilot directory is refused by the trainer. Resume that directory, or use a new directory, instead of deleting it.

## Full experiment commands

Each command uses the matching file in `revision/configs/` and writes to its own directory under `/workspace/experiments/`. Epochs and the other training settings come from that file. The pilot's 3-epoch override is not applied.

```bash
bash revision/cloud/run_experiment.sh recognition_only
bash revision/cloud/run_experiment.sh independent_mtl
bash revision/cloud/run_experiment.sh fusion_mtl
bash revision/cloud/run_experiment.sh fusion_no_landmark_supervision
```

Run them from `/workspace/Pose-Invariant-Face-Recognition`, or call the scripts by absolute path. Each script activates `revision/.venv-cloud` itself.

`fusion_mtl` here is the full run in `/workspace/experiments/fusion_mtl`. It is a different directory from the pilot.

## Resume procedure

Resume uses `last.weights.h5` in the experiment directory. The mode is `weights` or `optimizer`.

- `weights` loads the last weights, creates a new Adam optimizer, and sets the learning rate to `learning_rate_next` from `training_state.json`. Optimizer moments are not restored.
- `optimizer` also restores `optimizer_state.npz`.

```bash
bash revision/cloud/resume_experiment.sh recognition_only optimizer
bash revision/cloud/resume_experiment.sh independent_mtl weights
bash revision/cloud/resume_experiment.sh fusion_mtl optimizer
bash revision/cloud/resume_experiment.sh fusion_no_landmark_supervision optimizer
```

Resume the pilot with the fusion config and the pilot directory name:

```bash
bash revision/cloud/resume_experiment.sh fusion_mtl optimizer pilot_fusion_mtl
```

A pilot resume keeps the 3-epoch, batch-size 32, seed 42, mixed-precision-off launch settings. A scientific resume leaves those values on the config file, including its epoch count.

The same dataset paths are passed again. Existing outputs are left in place. Resume requires `training_state.json`, `history.json`, `history.csv`, and the checkpoint files recorded there. If those disagree, the trainer stops and deletes nothing.

Continuation is not bit-exact. The shuffle order and other random state are not restored. `training_state.json` records that explicitly.

## Downloading checkpoints and logs

Copy the experiment directory back to the local machine with `scp` or the RunPod file browser. For a finished run, the useful files are:

- `config.json`
- `environment.json`
- `history.csv`
- `history.json`
- `best.weights.h5`
- `last.weights.h5`
- `optimizer_state.npz`
- `training_state.json`
- `training_summary.json`
- `model_summary.txt`
- `epoch_times.csv`

Example, with the host taken from the RunPod console:

```bash
scp -r USER@HOST:/workspace/experiments/fusion_mtl ./fusion_mtl
```

`best.weights.h5` is the historical best checkpoint. `last.weights.h5` is the final completed epoch. They can differ. Keep both, plus `training_state.json`, if the run may be resumed later.

Also keep `/workspace/experiments/preflight/preflight_report.json` from the preflight step.

## Safe shutdown checklist

1. Confirm the experiment directory contains the checkpoint and log files listed above.
2. Confirm `training_summary.json` exists for a finished run, or `training_state.json` exists if the run will be resumed.
3. Copy those files off the instance before stopping it.
4. Leave `/workspace` in place, including `pifr_data`, `cache/keras`, and `experiments`.
5. Stop the pod from the RunPod console.
6. Treat the container disk outside `/workspace` as disposable. Anything saved only in the home directory or in the virtual environment's package cache outside `/workspace` can disappear. The virtual environment in this setup lives inside the repository on `/workspace`.
