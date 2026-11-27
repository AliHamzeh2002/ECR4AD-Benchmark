import math

import torch
from torch import nn
from torch.optim import Optimizer


class StableAdamW(Optimizer):
    def __init__(self, params, lr=0.002, weight_decay=1e-4):
        super().__init__(params, {
            "lr": lr, "weight_decay": weight_decay, "betas": (0.9, 0.999),
            "eps": 1e-10, "amsgrad": True, "clip_threshold": 1.0,
        })

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            learning_rate = group["lr"]
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError("StableAdamW requires dense gradients.")
                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(parameter)
                    state["exp_avg_sq"] = torch.zeros_like(parameter)
                    state["max_exp_avg_sq"] = torch.zeros_like(parameter)

                parameter.mul_(1 - learning_rate * group["weight_decay"])
                state["step"] += 1
                step = state["step"]
                mean = state["exp_avg"]
                variance = state["exp_avg_sq"]
                peak_variance = state["max_exp_avg_sq"]
                mean.mul_(beta1).add_(gradient, alpha=1 - beta1)
                variance.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                torch.maximum(peak_variance, variance, out=peak_variance)
                denominator = (peak_variance.sqrt() / math.sqrt(1 - beta2**step)).add_(group["eps"])
                scaled_gradient = gradient / denominator
                rms = scaled_gradient.norm(2) / math.sqrt(gradient.numel())
                scale = max(1.0, rms / group["clip_threshold"])
                step_size = learning_rate / (1 - beta1**step) / scale
                parameter.addcdiv_(mean, denominator, value=-float(step_size))
        return loss


def initialize_reconstruction(head):
    for block in (head.bottleneck, head.decoder):
        for layer in block.modules():
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=0.01, a=-0.03, b=0.03)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.LayerNorm):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)


def configure_reference_math():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

