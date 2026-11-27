import torch
from torch import nn
from torch.nn import functional as F

from .backbones import make_encoder


class Attention(nn.Module):
    def __init__(self, width, heads, kind):
        super().__init__()
        self.heads = heads
        self.kind = kind
        self.qkv = nn.Linear(width, width * 3)
        self.projection = nn.Linear(width, width)

    def forward(self, tokens):
        batch, length, width = tokens.shape
        qkv = self.qkv(tokens).reshape(batch, length, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind()
        if self.kind == "linear":
            with torch.autocast(tokens.device.type, enabled=False):
                query, key = F.elu(query.float()) + 1, F.elu(key.float()) + 1
                key_value = key.transpose(-1, -2) @ value.float()
                denominator = query @ key.sum(dim=-2, keepdim=True).transpose(-1, -2)
                output = (query @ key_value) / denominator.clamp_min(1e-6)
        else:
            output = F.scaled_dot_product_attention(query, key, value)
        return self.projection(output.transpose(1, 2).reshape(batch, length, width))


class DecoderBlock(nn.Module):
    def __init__(self, width, heads, attention):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width, eps=1e-8)
        self.feedforward_norm = nn.LayerNorm(width, eps=1e-8)
        self.attention = Attention(width, heads, attention)
        self.feedforward = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width))

    def forward(self, tokens):
        tokens = tokens + self.attention(self.attention_norm(tokens))
        return tokens + self.feedforward(self.feedforward_norm(tokens))


class FiLM(nn.Module):
    def __init__(self, condition_width, width):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(condition_width, width * 4), nn.GELU(), nn.Linear(width * 4, width * 2)
        )

    def forward(self, tokens, condition):
        scale, shift = self.project(condition).unsqueeze(1).chunk(2, dim=-1)
        return (1 + scale) * tokens + shift


class ReconstructionHead(nn.Module):
    def __init__(self, config, width, condition_width, prefix_count):
        super().__init__()
        count = len(config.target_layers)
        self.jitter_scale = config.feature_jitter_scale
        self.prefix_count = prefix_count
        self.grouped = config.reconstruction == "grouped"
        self.bottleneck = nn.Sequential(
            nn.LayerNorm(width), nn.Dropout(config.bottleneck_dropout), nn.Linear(width, width * 4), nn.GELU(),
            nn.Dropout(config.bottleneck_dropout), nn.Linear(width * 4, width), nn.Dropout(config.bottleneck_dropout),
        )
        self.decoder = nn.ModuleList(DecoderBlock(width, config.heads, config.attention) for _ in range(count))
        self.bottleneck_film = None
        self.decoder_film = None
        if config.film_placement in {"bottleneck", "both"}:
            self.bottleneck_film = FiLM(condition_width, width).requires_grad_(config.film_trainable)
        if config.film_placement in {"decoder", "both"}:
            self.decoder_film = nn.ModuleList(FiLM(condition_width, width) for _ in range(count))
            self.decoder_film.requires_grad_(config.film_trainable)

    def spatial_targets(self, features):
        patches = [tensor[:, self.prefix_count:] for tensor in features]
        if not self.grouped:
            return patches
        midpoint = len(patches) // 2
        return [torch.stack(group).mean(0) for group in (patches[:midpoint], patches[midpoint:])]

    def forward(self, features, condition):
        tokens = torch.stack(features).mean(0)
        if self.training and self.jitter_scale:
            scale = tokens.norm(dim=-1, keepdim=True) * (self.jitter_scale / tokens.shape[-1])
            tokens = tokens + torch.randn_like(tokens) * scale
        if self.bottleneck_film is not None:
            tokens = self.bottleneck_film(tokens, condition)
        tokens = self.bottleneck(tokens)
        reconstructed = []
        for index, block in enumerate(self.decoder):
            if self.decoder_film is not None:
                tokens = self.decoder_film[index](tokens, condition)
            tokens = block(tokens)
            reconstructed.append(tokens)
        return self.spatial_targets(features), self.spatial_targets(reconstructed[::-1])


class ReconstructionModel(nn.Module):
    def __init__(self, config, pretrained):
        super().__init__()
        self.encoder = make_encoder(config, pretrained)
        self.target_layers = config.target_layers
        if self.target_layers[-1] > self.encoder.depth:
            raise ValueError(f"Target layers exceed the encoder depth of {self.encoder.depth}.")
        if self.encoder.width % config.heads:
            raise ValueError("The decoder head count must divide the encoder feature width.")
        self.head = ReconstructionHead(
            config, self.encoder.width, self.encoder.condition_width, self.encoder.prefix_count,
        )

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, images):
        with torch.no_grad():
            features, condition = self.encoder(images, self.target_layers)
        return self.head(features, condition)


def reconstruction_loss(targets, predictions, step, config):
    easy_fraction = config.max_easy_fraction * min(1, step / config.hard_mining_steps)
    losses = []
    for target, prediction in zip(targets, predictions):
        target, prediction = target.float(), prediction.float()
        if easy_fraction:
            with torch.no_grad():
                errors = 1 - F.cosine_similarity(target, prediction, dim=-1)
                hard_count = max(1, int(errors.numel() * (1 - easy_fraction)))
                cutoff = errors.flatten().topk(hard_count).values[-1]
                easy = (errors < cutoff).unsqueeze(-1)
            detached = prediction.detach()
            attenuated = detached + config.easy_gradient_scale * (prediction - detached)
            prediction = torch.where(easy, attenuated, prediction)
        distance = 1 - F.cosine_similarity(target.flatten(1), prediction.flatten(1), dim=1)
        losses.append(distance.mean())
    return torch.stack(losses).mean()

