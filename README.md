# ECR4AD Benchmark on BMAD and MNIST

This repository evaluates Explicit Conditional Reconstruction for Anomaly Detection (ECR4AD) on Camelyon16-BMAD pathology tiles and MNIST digits. It trains a reconstruction head on normal images with a frozen encoder, selects checkpoints by validation AUROC, and calibrates the anomaly threshold on held-out normal scores. The **2-page report** summarizes the method, the E1–E6 results, and the cross-dataset findings. **full-results** contains the complete experiment tables, validation AUROC and loss curves, score distributions, and heatmaps. [2-page report](reports/report.pdf) · [full-results](reports/full_results.pdf)

## How to use

Run the commands from the repository root. Use Python 3.10 or newer with CUDA-enabled PyTorch and compatible torchvision, then install the dependencies.

```sh
python -m pip install -r requirements.txt
```

### BMAD

Pass the path to an extracted Camelyon16-BMAD directory or its archive. The example uses the DINOv2-S baseline and evaluates its selected checkpoint on the test split.

```sh
python train.py --config configs/bmad.yaml --experiment e1_baseline --data-root "/path/to/Histopathology_AD.zip" --run-dir runs/bmad-e1 --device cuda
python eval.py --run-dir runs/bmad-e1 --split test --device cuda
python visualize.py --run-dir runs/bmad-e1 --split test --device cuda
```

Add `--download-bmad` to enable the loader's download fallback when the dataset is unavailable locally. For a CONCH run, install `requirements-conch.txt`, choose `e6_conch`, and set `HF_TOKEN` in your environment or a local `.env`. You can also pass official CONCH weights via `--encoder-weights`. [BMAD configs](configs/bmad.yaml) · [CONCH setup](https://github.com/mahmoodlab/CONCH#preparing-and-loading-the-model)

### MNIST

The default MNIST configuration downloads the dataset if needed. The example runs full ECR4AD with DINOv2-S.

```sh
python train.py --config configs/mnist.yaml --experiment ecr4ad --run-dir runs/mnist-ecr4ad --device cuda
python eval.py --run-dir runs/mnist-ecr4ad --split test --device cuda
python visualize.py --run-dir runs/mnist-ecr4ad --split test --device cuda
```

To run the optional domain-specific backbone, pretrain the MAE encoder on the normal training digits, then pass its saved weights to `e6_mae`. [MNIST configs](configs/mnist.yaml)

```sh
python pretrain_mnist_mae.py --download --run-dir runs/mnist-mae-pretrain --device cuda
python train.py --config configs/mnist.yaml --experiment e6_mae --encoder-weights runs/mnist-mae-pretrain/mae_encoder.pt --run-dir runs/mnist-e6-mae --device cuda
```

Use a fresh `--run-dir` for each run. For a smoke test, add `--epochs 1 --max-train-batches 8` to a training command. The run directory stores the config, split membership, checkpoints, and history. Evaluation writes metrics and per-image scores under the selected split. To redraw the training curves from a saved history, run `python visualize.py --run-dir runs/bmad-e1 --history-only`.

## Run on Kaggle

1. Import the notebook for your dataset into Kaggle. Enable a GPU and turn on Internet access for dependency and model downloads. Each runner uses one GPU per experiment, up to `MAX_PARALLEL`. [BMAD notebook](bmad_runner.ipynb) · [MNIST notebook](mnist_runner.ipynb)
2. Attach the project source as a Kaggle Dataset using **Add Input**. Include `ecr4ad/`, `configs/`, `train.py`, `eval.py`, `visualize.py`, `pretrain_mnist_mae.py`, and both requirements files. The runner can discover a single extracted source folder. If mounting a ZIP or attaching multiple source versions, set `REPO_INPUT` to the mounted ZIP or folder containing `train.py`. See the PowerShell packaging command below.
3. Set `EXPERIMENTS` to the config names you want to run, for example `["e1_baseline", "ecr4ad"]`, and set `ACTION = "train_and_test"`. Both runners then train, evaluate on validation and test, and generate the test diagnostics. Use `ACTION = "train"` for training only.
4. Configure data and weights in the first code cell.
   - **BMAD.** Set `DATA_ROOT` for extracted tiles or `BMAD_ARCHIVE` for an attached archive. The notebook can download BMAD when both are unavailable. For CONCH, attach a secret named `HF_TOKEN` with model access or set `CONCH_WEIGHTS` to the mounted weights.
   - **MNIST.** The runner downloads MNIST when it is missing. For `e6_mae`, first save a run with `ACTION = "pretrain_mae"`. Attach that run's output to the detector notebook and set `MAE_WEIGHTS` to the mounted `mae_pretraining/mae_encoder.pt`.
5. Use **Save Version → Save & Run All**. BMAD outputs are under `/kaggle/working/runs`, and MNIST outputs are under `/kaggle/working/mnist_runs`. To evaluate or visualize a previous checkpoint, attach its notebook output, point `PRIOR_RUNS` to the mounted parent of the named run folders, and set `ACTION` and `SPLIT`. [Kaggle notebook documentation](https://www.kaggle.com/docs/notebooks)