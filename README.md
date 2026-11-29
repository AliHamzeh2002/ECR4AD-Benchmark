# ECR4AD benchmark

Train on normal images, select checkpoints by mixed-validation AUROC, and calibrate the operating threshold on held-out normals. BMAD and MNIST share the training, model, scoring, and plotting modules.

## Run locally

From the repository directory, use a Python 3.10+ environment with CUDA-enabled PyTorch and compatible torchvision. Install the remaining dependencies with:

~~~text
python -m pip install -r requirements.txt
~~~

The default BMAD root points to the extracted tiles next to this repository. Override it with an extracted root or archive path.

~~~text
python train.py --experiment pilot --run-dir runs/pilot --device cuda
python eval.py --run-dir runs/pilot --split validation --device cuda
python visualize.py --run-dir runs/pilot --split validation --device cuda
~~~

A shorter smoke run can use a fresh run directory and `--max-train-batches 8`. Use the same settings and add `--resume` to continue an interrupted run from its latest completed epoch. The saved run includes resolved settings, training/validation membership, the frozen encoder, the best head and its calibrated threshold, and the latest training state.

Pass `--split test` to `eval.py` or `visualize.py` only after selecting configurations and checkpoints using validation. Evaluation reports AUROC, AP, F1-max, TPR/FPR, parameter counts, approximate FLOPs and MAC equivalents for counted tensor operations, and throughput for batches already on the device. F1-max describes the selected evaluation split. TPR/FPR and plot categories use the saved normal-validation threshold. Profile all compared models on the same device and with the same precision and batch size.

The local archive contains 5,088 normal training tiles, 117 normal and 119 abnormal validation tiles, and 1,003 normal and 994 abnormal test tiles. The paper describes 100 validation and 1,000 test tiles per class. The loader preserves the supplied split membership and reports measured counts.

## BMAD experiments

Choose a name from `configs/bmad.yaml` with `--experiment`. The file defines common settings and per-experiment overrides. Layer numbers are one-based. BMAD experiments E1–E6 use the released training budget of 100 epochs, with a physical batch of 32 in FP32 and 15,900 optimizer steps. They use StableAdamW with AMSGrad, a 100-step warmup from zero followed by cosine decay, and the released reconstruction-layer initialization. The one-epoch pilot keeps its lightweight settings. Resume uses the settings saved with the run, so older AdamW runs keep their original optimizer and schedule.

| Experiment | Configs |
| --- | --- |
| E1 baseline | `e1_baseline` |
| E4 regularizers (CONCH) | `e6_conch` (control), `e4_dropout`, `e4_jitter`, `e4_linear` |
| E5 depth (CONCH) | `e5_early`, `e5_strided`, `e6_conch` |
| E6 encoders | `ecr4ad`, `e6_conch` |

### E2 components

| Configuration | DINOv2-S with Registers | CONCH v1 |
| --- | --- | --- |
| Dinomaly baseline, layers 3–10 | `e1_baseline` | `e2_conch_baseline` |
| Remove regularizers, layers 3–10 | `e2_no_regularizers` | `e2_conch_no_regularizers` |
| Deep targets, layers 9–12 | `e2_deep_no_film` | `e2_conch_deep_no_film` |
| Frozen FiLM at the bottleneck | `e2_film_bottleneck` | `e2_conch_film_bottleneck` |
| Full ECR4AD with frozen FiLM at both locations | `ecr4ad` | `e6_conch` |

Both backbones use linear attention, grouped reconstruction, 0.2 bottleneck dropout, and no FiLM in the Dinomaly baseline. The eight-layer baseline has eight decoder blocks and two reconstruction groups of four. Moving to layers 9–12 in E2 changes both the target set and the number of decoder blocks. E5 keeps the decoder depth fixed across its three layer sets.

### E3 FiLM placement with CONCH

| FiLM placement | Frozen | Trainable |
| --- | --- | --- |
| Bottleneck only | `e2_conch_film_bottleneck` | `e3_trainable_bottleneck` |
| Decoder only | `e3_frozen_decoder` | `e3_trainable_decoder` |
| Both | `e6_conch` | `e3_trainable_both` |

Run each shared configuration once and reuse its results. Use `e2_conch_film_bottleneck` in E2 and E3, and `e6_conch` in E2–E6. Use a fresh run directory for the eight-layer E1 or any E3–E5 configuration previously run with DINOv2.

Training records validation AUROC and training loss for completed epochs. To regenerate both plots from a saved `history.json`, run `python visualize.py --run-dir PATH --history-only`. The command writes the figures to the run’s `plots` folder and works with histories from earlier versions.

### CONCH setup

For CONCH runs, install the optional package. The adapter calls the official Mahmood Lab loader for the gated model and uses its preprocessing. The project-level `.env` file can hold `HF_TOKEN` with CONCH access. An environment variable with the same name takes precedence.

~~~text
python -m pip install -r requirements-conch.txt
python train.py --experiment e6_conch --run-dir runs/e6_conch --device cuda
~~~

The benchmark supplies the configured 224×224 input size to the official CONCH loader. Add `--encoder-weights PATH_TO_CONCH_BIN` to use a local official checkpoint or run offline. Keep the local `.env` private.

## Run on Kaggle

1. Attach this source directory as a private Kaggle Dataset. Select **GPU T4 ×2** and enable Internet for package installation and first-use model and data downloads. Open `kaggle_runner.ipynb`. It finds a single source ZIP or extracted source folder under `/kaggle/input`. Set `REPO_INPUT` to the mounted source path when multiple source packages are attached.
2. Set `DATA_ROOT` to a mounted extracted dataset if available. For a mounted ZIP, set `BMAD_ARCHIVE` to its path and leave `DATA_ROOT` at its default session scratch path. With neither input available, the runner downloads the BMAD archive using the stable Google Drive file ID from the supplied link and extracts it once. `BMAD_DOWNLOAD_URL` can hold a fresh URL if needed. For a blocked or quota-limited download, attach the official ZIP.
3. Set `EXPERIMENTS` to two config names and use **Save & Run All**. The default pair compares `e1_baseline` and `e2_no_regularizers`. With `ACTION = "train_and_test"`, the notebook completes both training runs before final test evaluation, saves validation and test scores, and displays metrics and plots inline. Use `ACTION = "train"` for config tuning. The runner starts one job per available GPU and also runs on one GPU. Keep both jobs within the Kaggle session budget.
4. For any CONCH configuration, attach a Kaggle Secret named `HF_TOKEN` with CONCH access or attach your authorized CONCH v1 weight file and set `CONCH_WEIGHTS`. To use an offline DINOv2 checkpoint, attach its weight file and set `DINO_WEIGHTS`.
5. Checkpoints, per-image scores, plots, step status, logs, and `metrics_summary.csv` are written under `/kaggle/working/runs`. Attach a prior output as an input and point `PRIOR_RUNS` to its `runs` folder to resume or run evaluation and plots. Set `ACTION` and `SPLIT` in the runner.

## MNIST experiments

The MNIST split uses 27,500 normal training digits (0–4), a balanced validation set of 300 images per digit (1,500 normal and 1,500 abnormal), and a separate set of 1,596 normal calibration digits. These splits are derived deterministically from the official training data. The calibration count is the chosen deviation from the task's 3,000-normal specification. A run selects its checkpoint by balanced validation AUROC and computes the 95th-percentile threshold exclusively from the calibration scores of that checkpoint. The official test set has 5,139 normals and 4,861 abnormalities. Reserve it for final evaluation.

| Experiment | Configs |
| --- | --- |
| E1 | `e1_baseline` |
| E2 | `e1_baseline`, `e2_dinomaly_4_layers`, `e2_no_regularizers`, `e2_deep_no_film`, `e2_film_bottleneck`, `ecr4ad` |
| E3 | `e2_film_bottleneck`, `e3_frozen_decoder`, `ecr4ad`, `e3_trainable_bottleneck`, `e3_trainable_decoder`, `e3_trainable_both` |
| E4 | `ecr4ad`, `e4_dropout`, `e4_jitter`, `e4_linear` |
| E5 | `e5_early`, `e5_strided`, `ecr4ad` |
| E6 | `ecr4ad`, `e6_clip`, `e6_mae` |

Run shared controls once. E1–E5 and the E6 control use DINOv2-S with Registers. E6 adds CLIP ViT-B/16 with its projected image embedding and a compact MAE-pretrained encoder. DINOv2 and CLIP use RGB at 224×224 and their respective normalization. The compact encoder uses native grayscale 28×28 digits, 4×4 patches, eight blocks, width 192, and layers 5–8 for reconstruction. Its MAE pretraining uses only the 27,500 normal training digits. The detector loads the resulting encoder checkpoint and freezes the encoder.

~~~text
python train.py --config configs/mnist.yaml --experiment pilot --run-dir runs/mnist-pilot --device cuda
python pretrain_mnist_mae.py --download --run-dir runs/mnist-mae-pretrain --device cuda
python train.py --config configs/mnist.yaml --experiment e6_mae --run-dir runs/mnist-e6-mae --encoder-weights runs/mnist-mae-pretrain/mae_encoder.pt --device cuda
~~~

Use the separate `mnist_runner.ipynb` on Kaggle and attach `ecr4ad-mnist-source.zip`. Start with `ACTION = "train"` and `EPOCHS = 1` for timing before fixing the detector training budget. The YAML provides an initial budget of 20 epochs and physical batch size 32 in FP32. Run `ACTION = "pretrain_mae"` once to produce the MAE encoder. In a fresh detector session, attach that output and set `MAE_WEIGHTS` to its `mae_encoder.pt`. Select `ACTION = "train_and_test"` for final training and evaluation, or `ACTION = "evaluate"` and then `ACTION = "visualize"` to use an existing checkpoint. Use a fresh run directory or a fresh Kaggle session when moving from a pilot to a final run.

MNIST saves validation AUROC by epoch, per-digit score plots and scores, outcome heatmaps, and the normal scores behind its calibrated threshold. The Kaggle output folder is `/kaggle/working/mnist_runs`.

## Add a dataset

Register an adapter in `ecr4ad/data.py`. A dataset exposes stable sample IDs, binary labels, optional diagnostic groups, and `(tensor, label, index)` items. The split names used by the engine are `train`, `validation`, and `test`. An adapter can define a separate normal-only calibration split, as MNIST does. BMAD calibrates on the normal members of mixed validation.

Backbones provide a preprocessing specification, feature width, prefix count, patch-grid shape, selected block tokens, and one global embedding. DINOv2 can be reused with RGB-converted digit images. Add other encoders in `ecr4ad/backbones.py`.

## References

- [ECR4AD paper implementation](https://github.com/uobinxiao/wsi_anomaly_detection)
- [Official BMAD benchmark](https://github.com/DorisBao/BMAD)
- [Pretrained DINOv2 weights and model](https://github.com/facebookresearch/dinov2)
- [CONCH v1 instructions](https://github.com/mahmoodlab/CONCH#preparing-and-loading-the-model)
