from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    name: str = "bmad"
    root: str = "../Histopathology_AD/camelyon16_256"
    download_if_missing: bool = False
    workers: int = 0


@dataclass
class ModelConfig:
    backbone: str = "dinov2_small_reg"
    weights: str | None = None
    image_size: int = 224
    target_layers: list[int] = field(default_factory=lambda: [9, 10, 11, 12])
    reconstruction: str = "layerwise"
    attention: str = "qkv"
    heads: int = 1
    bottleneck_dropout: float = 0.0
    feature_jitter_scale: float = 0.0
    film_placement: str = "both"
    film_trainable: bool = False


@dataclass
class TrainingConfig:
    seed: int = 1
    epochs: int = 20
    batch_size: int = 8
    accumulation_steps: int = 4
    learning_rate: float = 0.002
    min_learning_rate: float = 0.00002
    weight_decay: float = 0.0001
    warmup_steps: int = 100
    grad_clip: float = 0.1
    hard_mining_steps: int = 1000
    max_easy_fraction: float = 0.9
    easy_gradient_scale: float = 0.1
    precision: str = "fp16"
    optimizer: str = "adamw"
    max_train_batches: int | None = None


@dataclass
class ScoringConfig:
    top_fraction: float = 0.01
    calibration_percentile: float = 95.0
    smoothing_sigma: float = 4.0


@dataclass
class Config:
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    scoring: ScoringConfig

    @classmethod
    def from_dict(cls, values):
        config = cls(
            data=DataConfig(**values["data"]),
            model=ModelConfig(**values["model"]),
            training=TrainingConfig(**values["training"]),
            scoring=ScoringConfig(**values["scoring"]),
        )
        config.validate()
        return config

    def to_dict(self):
        return asdict(self)

    def validate(self):
        model, train, score = self.model, self.training, self.scoring
        if sorted(set(model.target_layers)) != model.target_layers or not model.target_layers or model.target_layers[0] < 1:
            raise ValueError("target_layers must contain increasing, unique, one-based block numbers.")
        if model.reconstruction not in {"layerwise", "grouped"} or (
            model.reconstruction == "grouped" and len(model.target_layers) < 2
        ):
            raise ValueError("Use layerwise or grouped reconstruction. Grouped requires at least two targets.")
        if model.film_placement not in {"none", "bottleneck", "decoder", "both"}:
            raise ValueError("Invalid FiLM placement.")
        if model.film_trainable and model.film_placement == "none":
            raise ValueError("Enable a FiLM placement before making it trainable.")
        if model.attention not in {"qkv", "linear"} or model.heads < 1 or model.image_size < 1:
            raise ValueError("Invalid attention or image settings.")
        if not 0 <= model.bottleneck_dropout < 1 or model.feature_jitter_scale < 0:
            raise ValueError("Invalid regularization setting.")
        if train.precision not in {"fp32", "fp16"} or min(train.epochs, train.batch_size, train.accumulation_steps) < 1:
            raise ValueError("Invalid precision, epochs, or batch size.")
        if train.optimizer not in {"adamw", "stable_adamw"}:
            raise ValueError("optimizer must be adamw or stable_adamw.")
        if train.max_train_batches is not None and train.max_train_batches < 1:
            raise ValueError("max_train_batches must be positive.")
        if not 0 < train.min_learning_rate <= train.learning_rate or train.warmup_steps < 0:
            raise ValueError("Invalid learning rate schedule.")
        if not 0 <= train.max_easy_fraction < 1 or not 0 <= train.easy_gradient_scale <= 1 or train.hard_mining_steps < 1:
            raise ValueError("Invalid hard-mining schedule.")
        if self.data.workers < 0 or not 0 < score.top_fraction <= 1 or not 0 <= score.calibration_percentile <= 100:
            raise ValueError("Invalid data workers or score settings.")
        if score.smoothing_sigma < 0:
            raise ValueError("smoothing_sigma must be nonnegative.")


def load_config(path, experiment, overrides=None):
    with Path(path).open(encoding="utf-8-sig") as source:
        document = yaml.safe_load(source)
    experiments = document["experiments"]
    if experiment not in experiments:
        raise ValueError(f"Unknown experiment {experiment!r}. Choose from: {', '.join(experiments)}")
    defaults = Config(DataConfig(), ModelConfig(), TrainingConfig(), ScoringConfig()).to_dict()
    for layer in (document.get("base", {}), experiments[experiment], overrides or {}):
        for section, values in layer.items():
            defaults[section].update(values)
    return Config.from_dict(defaults)

