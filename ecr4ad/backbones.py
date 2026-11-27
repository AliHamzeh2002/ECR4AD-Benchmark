from collections.abc import Callable
from dataclasses import dataclass
import json
import os
from pathlib import Path

import timm
from timm.data import resolve_model_data_config
import torch
from torch import nn
from torchvision import transforms


@dataclass(frozen=True)
class ImageSpec:
    size: tuple[int, int]
    mode: str
    mean: tuple[float, ...]
    std: tuple[float, ...]
    interpolation: str = "bicubic"
    preprocess: Callable | None = None

    def transform(self):
        if self.preprocess is not None:
            return self.preprocess
        return transforms.Compose([
            transforms.Lambda(self.convert),
            transforms.Resize(self.size, interpolation=transforms.InterpolationMode(self.interpolation)),
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std),
        ])

    def convert(self, image):
        return image.convert(self.mode)

    def unnormalize(self, image):
        mean = image.new_tensor(self.mean)[:, None, None]
        std = image.new_tensor(self.std)[:, None, None]
        return (image * std + mean).clamp(0, 1)


class VisionEncoder(nn.Module):
    def __init__(self, trunk, image_spec, condition_width):
        super().__init__()
        self.trunk = trunk
        self.image_spec = image_spec
        self.condition_width = condition_width
        self.width = trunk.embed_dim
        self.prefix_count = trunk.num_prefix_tokens
        self.grid_shape = trunk.patch_embed.grid_size
        self.depth = len(trunk.blocks)

    def forward(self, images, layers):
        tokens, features = self.trunk.forward_intermediates(
            images, indices=[layer - 1 for layer in layers], return_prefix_tokens=True, output_fmt="NLC"
        )
        full_tokens = [torch.cat((prefix, patches), dim=1) for patches, prefix in features]
        return full_tokens, self.condition(tokens)

    def condition(self, tokens):
        return tokens[:, 0]


class ConchEncoder(VisionEncoder):
    def __init__(self, visual, image_spec):
        super().__init__(visual.trunk, image_spec, visual.proj_contrast.shape[-1])
        self.attention_pool = visual.attn_pool_contrast
        self.pool_norm = visual.ln_contrast
        self.projection = visual.proj_contrast

    def condition(self, tokens):
        return self.pool_norm(self.attention_pool(tokens)[:, 0]) @ self.projection


def dinov2(config, pretrained):
    model = timm.create_model(
        "vit_small_patch14_reg4_dinov2.lvd142m", img_size=config.image_size, num_classes=0, pretrained=pretrained,
        pretrained_cfg_overlay={"hf_hub_id": None, "file": config.weights if pretrained else None},
    )
    data = resolve_model_data_config(model)
    spec = ImageSpec((config.image_size,) * 2, "RGB", data["mean"], data["std"], data["interpolation"])
    return VisionEncoder(model, spec, model.embed_dim)


def conch_v1(config, pretrained):
    try:
        from conch.open_clip_custom import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD, create_model_from_pretrained
        from conch.open_clip_custom.coca_model import _build_vision_tower
        from conch.open_clip_custom.factory import CFG_DIR
        from conch.open_clip_custom.transform import image_transform
        from dotenv import dotenv_values
    except ImportError as error:
        raise RuntimeError("Install CONCH with: python -m pip install -r requirements-conch.txt") from error

    model_name = "conch_ViT-B-16"
    if pretrained:
        token = None
        if config.weights:
            weights = Path(config.weights).expanduser()
            if not weights.is_file():
                raise FileNotFoundError(f"CONCH checkpoint does not exist: {weights}")
            checkpoint = str(weights)
        else:
            checkpoint = "hf_hub:MahmoodLab/conch"
            env_path = Path(__file__).resolve().parents[1] / ".env"
            token = os.environ.get("HF_TOKEN") or dotenv_values(env_path).get("HF_TOKEN")
        model, preprocess = create_model_from_pretrained(
            model_name, checkpoint, force_image_size=config.image_size, hf_auth_token=token,
        )
        visual = model.visual
    else:
        settings = json.loads((CFG_DIR / f"{model_name}.json").read_text(encoding="utf-8"))
        vision_settings = settings["vision_cfg"]
        vision_settings["image_size"] = config.image_size
        visual = _build_vision_tower(settings["embed_dim"], vision_settings, settings["embed_dim_caption"])
        preprocess = image_transform(visual.image_size, mean=OPENAI_DATASET_MEAN, std=OPENAI_DATASET_STD)
    spec = ImageSpec(
        (config.image_size,) * 2, "RGB", OPENAI_DATASET_MEAN, OPENAI_DATASET_STD, preprocess=preprocess,
    )
    return ConchEncoder(visual, spec)


BACKBONES = {"dinov2_small_reg": dinov2, "conch_v1": conch_v1}


def make_encoder(config, pretrained):
    try:
        build = BACKBONES[config.backbone]
    except KeyError as error:
        raise ValueError(f"Unknown backbone: {config.backbone}") from error
    return build(config, pretrained).requires_grad_(False).eval()

