"""Train HW4 models from scratch. Uses existing HW2 images and training helpers.
"""

import argparse
import csv
import hashlib
import json
import math
import platform
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from training.data import DATA_DIR, HW2Dataset
from training.model import IMAGE_SIZE
from training.train import train_epoch, evaluate
from .models import build_model


def better_accuracy(candidate, current):
    return current is None or (candidate["val_accuracy"], -candidate["val_loss"]) > (
        current["val_accuracy"], -current["val_loss"])


def run(name, args, train_data, val_data):
    output = args.output_dir / name
    output.mkdir()
    torch.manual_seed(args.seed)
    model = build_model(name, args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)
    config = {
        "model": name, "pretrained": False, "seed": args.seed,
        "epochs": args.epochs, "learning_rate": args.lr,
        "batch_size": args.batch_size, "optimizer": "AdamW", "weight_decay": args.weight_decay,
        "device": "cpu", "threads": args.threads, "deterministic": True,
        "classes": train_data.classes, "image_size": IMAGE_SIZE,
        "preprocessing": "RGB, bilinear resize 32x32, pixels / 255",
        "data_dir": str(args.data_dir.resolve()),
        "manifest_sha256": hashlib.sha256((args.data_dir / "metadata.json").read_bytes()).hexdigest(),
        "train_images": len(train_data), "val_images": len(val_data),
        "parameters": sum(p.numel() for p in model.parameters()),
        "checkpoint_selection": "save lowest loss and highest accuracy (ties: lowest loss)",
        "torch_version": str(torch.__version__), "python_version": platform.python_version(),
        "convnext_widths": [24, 48, 96] if name == "convnext" else None,
        "convnext_blocks_per_stage": 2 if name == "convnext" else None,
        "baseline_pooling": "max" if name == "fixed_fusion" else None,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    best = None
    best_accuracy = None
    start = perf_counter()
    try:
        with (output / "history.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["epoch", "train_loss", "train_accuracy",
                                                     "val_loss", "val_accuracy", "seconds"])
            writer.writeheader()
            for epoch in range(1, args.epochs + 1):
                epoch_start = perf_counter()
                train_loss, train_acc = train_epoch(model, train_loader, loss_fn, optimizer)
                val_loss, val_acc = evaluate(model, val_loader, loss_fn)
                if not math.isfinite(val_loss):
                    raise ValueError("Validation loss is not finite")
                row = dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_acc,
                           val_loss=val_loss, val_accuracy=val_acc, seconds=perf_counter() - epoch_start)
                writer.writerow(row)
                file.flush()
                if best is None or val_loss < best["val_loss"]:
                    best = row
                    torch.save({"model_state_dict": model.state_dict(), "config": config,
                                "epoch": epoch, "val_loss": val_loss, "val_accuracy": val_acc,
                                "selection": "loss"}, output / "best_model.pt")
                if better_accuracy(row, best_accuracy):
                    best_accuracy = row
                    torch.save({"model_state_dict": model.state_dict(), "config": config,
                                "epoch": epoch, "val_loss": val_loss, "val_accuracy": val_acc,
                                "selection": "accuracy"}, output / "best_accuracy_model.pt")
                print(f"[{name}] {epoch:03d}/{args.epochs} | "
                      f"train {train_loss:.4f}, {train_acc:.1%} | "
                      f"val {val_loss:.4f}, {val_acc:.1%} | {row['seconds']:.2f}s", flush=True)
        summary = dict(model=name, status="completed", best=best, best_accuracy=best_accuracy,
                       parameters=config["parameters"], total_seconds=perf_counter() - start)
    except Exception as exc:
        summary = dict(model=name, status="failed", error=f"{type(exc).__name__}: {exc}",
                       best=best, total_seconds=perf_counter() - start)
        print(f"[{name}] FAILED: {summary['error']}", flush=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=["mlp", "fixed_fusion", "convnext"],
                        default=["mlp", "fixed_fusion", "convnext"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "outputs" / "first_comparison")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("epochs, batch size, and threads must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("learning rate must be positive and weight decay nonnegative; both must be finite")
    if args.seed < 0 or args.seed > 2**32 - 2 or len(set(args.models)) != len(args.models):
        parser.error("Use a seed in 0..4294967294 and distinct model names")
    if args.output_dir.exists():
        parser.error("Output directory already exists; choose a new --output-dir")
    train_data = HW2Dataset("train", args.data_dir)
    val_data = HW2Dataset("val", args.data_dir)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    args.output_dir.mkdir(parents=True)
    results = []
    for name in args.models:
        results.append(run(name, args, train_data, val_data))
        (args.output_dir / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\nValidation comparison (loss and accuracy selection):")
    for row in results:
        if row["status"] == "completed":
            for selection, best in (("loss", row["best"]), ("accuracy", row["best_accuracy"])):
                print(f"{row['model']:12} {selection:8} | epoch {best['epoch']:3} | loss {best['val_loss']:.4f} | "
                      f"accuracy {best['val_accuracy']:.1%} | parameters {row['parameters']:,}")
        else:
            print(f"{row['model']}: {row['error']}")
    print(f"Saved to {args.output_dir.resolve()}. No test data was evaluated.")
    if any(row["status"] == "failed" for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
