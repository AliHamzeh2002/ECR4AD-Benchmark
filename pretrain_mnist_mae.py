import argparse
from itertools import islice
from pathlib import Path

from filelock import FileLock
import torch
from timm.models.vision_transformer import Block
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ecr4ad.backbones import mnist_mae_encoder
from ecr4ad.mnist import MnistDigits, mnist_training_fingerprint, prepare_mnist
from ecr4ad.runtime import save_checkpoint, save_json, seed_all, select_device


class MaskedAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = mnist_mae_encoder()
        trunk = self.encoder.trunk
        width = 96
        self.patch_size = trunk.patch_embed.patch_size[0]
        self.project = nn.Linear(trunk.embed_dim, width)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, width))
        self.position = nn.Parameter(torch.zeros(1, trunk.patch_embed.num_patches + 1, width))
        self.decoder = nn.Sequential(Block(width, num_heads=3), Block(width, num_heads=3),
                                     nn.LayerNorm(width), nn.Linear(width, self.patch_size**2))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.position, std=0.02)

    def forward(self, images, mask_ratio):
        trunk = self.encoder.trunk
        patches = trunk.patch_embed(images) + trunk.pos_embed[:, 1:]
        batch, patch_count, width = patches.shape
        keep = min(patch_count - 1, max(1, int(patch_count * (1 - mask_ratio))))
        shuffled = torch.rand(batch, patch_count, device=images.device).argsort(dim=1)
        visible = patches.gather(1, shuffled[:, :keep, None].expand(-1, -1, width))
        cls = (trunk.cls_token + trunk.pos_embed[:, :1]).expand(batch, -1, -1)
        encoded = trunk.norm(trunk.blocks(trunk.norm_pre(torch.cat((cls, visible), dim=1))))

        decoded = self.project(encoded)
        mask_tokens = self.mask_token.to(decoded.dtype).expand(batch, patch_count - keep, -1)
        restored = torch.cat((decoded[:, 1:], mask_tokens), dim=1)
        restored = restored.gather(1, shuffled.argsort(dim=1)[:, :, None].expand(-1, -1, decoded.shape[-1]))
        predictions = self.decoder(torch.cat((decoded[:, :1], restored), dim=1) + self.position)[:, 1:]
        targets = F.unfold(images, kernel_size=self.patch_size, stride=self.patch_size).transpose(1, 2)
        masked = shuffled[:, keep:, None].expand(-1, -1, self.patch_size**2)
        return F.mse_loss(predictions.gather(1, masked).float(), targets.gather(1, masked))


def pretrain(args, run_dir, device):
    seed_all(args.seed)
    root = prepare_mnist(args.data_root, download_if_missing=args.download)
    model = MaskedAutoencoder().to(device)
    dataset = MnistDigits(root, "train", model.encoder.image_spec.transform())
    if len(dataset) != 27_500 or set(dataset.labels) != {0}:
        raise ValueError("MAE pretraining requires the 27,500 normal training digits.")
    fingerprint = mnist_training_fingerprint(root)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        generator=torch.Generator().manual_seed(args.seed), pin_memory=device.type == "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs,
                                                           eta_min=args.learning_rate * .01)
    fp16 = args.precision == "fp16" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    run_dir.mkdir(parents=True, exist_ok=False)
    save_json(run_dir / "settings.json", {**vars(args), "run_dir": str(run_dir), "data_root": str(root),
                                         "training_fingerprint": fingerprint})
    save_json(run_dir / "training_ids.json", dataset.ids)
    history = []
    for epoch in range(1, args.epochs + 1):
        loss_sum, seen = 0.0, 0
        for images, labels, _ in islice(loader, args.max_train_batches or len(loader)):
            if labels.count_nonzero().item():
                raise RuntimeError("MAE pretraining received a non-normal digit.")
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=fp16):
                loss = model(images, args.mask_ratio)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite MAE pretraining loss.")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * len(images)
            seen += len(images)
        schedule.step()
        history.append({"epoch": epoch, "loss": loss_sum / seen, "training_images": seen})
        save_checkpoint(run_dir / "mae_encoder.pt", {"backbone": "mnist_mae", "encoder": model.encoder.state_dict(),
                                                     "training_fingerprint": fingerprint, "epoch": epoch,
                                                     "full_training": args.max_train_batches is None})
        save_json(run_dir / "history.json", history)
        print(f"Epoch {epoch}/{args.epochs} | {seen} normal digits | masked patch MSE {loss_sum / seen:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Pretrain a masked autoencoder on the normal MNIST training split.")
    parser.add_argument("--data-root", type=Path, default=Path("../mnist"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--mask-ratio", type=float, default=0.75)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-train-batches", type=int)
    args = parser.parse_args()
    if (min(args.epochs, args.batch_size, args.max_train_batches or 1) < 1 or args.max_train_batches == 0
            or args.workers < 0 or args.learning_rate <= 0 or not 0 < args.mask_ratio < 1):
        parser.error("Expected positive training settings and a mask ratio strictly between 0 and 1.")
    run_dir = args.run_dir.resolve()
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(run_dir) + ".train.lock", timeout=0):
        pretrain(args, run_dir, select_device(args.device))


if __name__ == "__main__":
    main()
