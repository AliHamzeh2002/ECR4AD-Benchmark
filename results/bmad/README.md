# BMAD results

The six directories use the experiment names from the entrance task. Each metrics.csv lists test metrics, with the model name matching its run folder. Shared baselines have complete copies in each applicable experiment.

The CSVs show AUROC, AP, F1-max, TPR and FPR as percentages, parameter counts in millions, and computation in GFLOPs and GMAC equivalents per image. Throughput is in images per second. Numeric display values use at most two decimal places. The per-run test metrics retain full precision, the profiling device, precision and batch size.

Validation AUROC and training loss start at epoch 1. The dashed line marks the selected checkpoint.

For full CONCH ECR4AD, 33,075,456 bottleneck and decoder parameters were updated. The five frozen FiLM modules contain 31,480,320 randomly initialized parameters that stay fixed throughout training. The released trainer excludes FiLM from optimizer updates but leaves its parameters flagged for gradients. Counting both groups gives 64,555,776, which matches the paper’s reported 64.56M.

The paper’s 154.95M total also matches the released model. Its full CONCH visual tower retains 2,563,584 caption-pooling parameters and 451,584 additional positional-embedding parameters from the default 448-pixel configuration. This benchmark uses the contrastive branch at 224 pixels, giving 151,933,440 total parameters.
