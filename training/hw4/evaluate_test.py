"""Compare loss- and accuracy-selected HW4 checkpoints on the same test set."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from training.data import DATA_DIR, HW2Dataset
from training.model import IMAGE_SIZE
from .models import build_model


def evaluate_checkpoint(path, selection, dataset, manifest_hash):
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if (config["manifest_sha256"] != manifest_hash or config["classes"] != dataset.classes
            or config["image_size"] != IMAGE_SIZE):
        raise ValueError(f"Dataset or preprocessing mismatch: {path}")
    with (path.parent / "history.csv").open(newline="") as file:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(file)]
    selected = min(rows, key=lambda row: row["val_loss"]) if selection == "loss" else max(
        rows, key=lambda row: (row["val_accuracy"], -row["val_loss"]))
    if checkpoint["epoch"] != int(selected["epoch"]):
        raise ValueError(f"Checkpoint does not satisfy {selection} selection: {path}")
    model = build_model(config["model"], config["seed"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    confusion = torch.zeros(len(dataset.classes), len(dataset.classes), dtype=torch.int64)
    total_loss = 0.0
    predictions = []
    with torch.inference_mode():
        for images, labels in DataLoader(dataset, batch_size=config["batch_size"], shuffle=False):
            scores = model(images)
            loss = nn.functional.cross_entropy(scores, labels, reduction="sum")
            if not torch.isfinite(loss):
                raise ValueError("Non-finite test loss")
            total_loss += loss.item()
            probabilities = scores.softmax(dim=1)
            guesses = scores.argmax(dim=1)
            for index, (actual, guess) in enumerate(zip(labels.tolist(), guesses.tolist())):
                sample = dataset.samples[len(predictions)]
                confusion[actual, guess] += 1
                predictions.append(dict(path=sample["path"], actual=dataset.classes[actual],
                                        predicted=dataset.classes[guess], probabilities=probabilities[index].tolist()))
    true_positives = confusion.diag().double()
    precision = true_positives / confusion.sum(dim=0).clamp(min=1)
    recall = true_positives / confusion.sum(dim=1).clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
    count, correct = len(dataset), int(true_positives.sum())
    if hashlib.sha256(path.read_bytes()).hexdigest() != before:
        raise RuntimeError("Checkpoint changed during evaluation")
    return dict(model=config["model"], selection=selection, epoch=checkpoint["epoch"],
                val_loss=selected["val_loss"], val_accuracy=selected["val_accuracy"],
                test_loss=total_loss / count, test_accuracy=correct / count,
                error_rate=(count - correct) / count, macro_f1=f1.mean().item(),
                correct=correct, test_images=count, confusion_matrix=confusion.tolist(),
                per_class={name: dict(precision=float(precision[i]), recall=float(recall[i]), f1=float(f1[i]))
                           for i, name in enumerate(dataset.classes)},
                checkpoint_sha256=before, predictions=predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?",
                        default=Path(__file__).resolve().parent / "outputs" / "first_comparison")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    jobs = [(config.parent, selection, filename) for config in sorted(args.folder.glob("*/config.json"))
            for selection, filename in (("loss", "best_model.pt"), ("accuracy", "best_accuracy_model.pt"))]
    if not jobs:
        parser.error("No experiment configs found")
    for folder, _, filename in jobs:
        if not (folder / filename).is_file():
            parser.error(f"Missing checkpoint: {folder / filename}")
    dataset = HW2Dataset("test", args.data_dir)
    manifest_hash = hashlib.sha256((args.data_dir / "metadata.json").read_bytes()).hexdigest()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results = []
    for folder, selection, filename in jobs:
        result = evaluate_checkpoint(folder / filename, selection, dataset, manifest_hash)
        results.append(result)
        print(f"{result['model']:12} {selection:8} | epoch {result['epoch']:3} | "
              f"test loss {result['test_loss']:.4f} | accuracy {result['test_accuracy']:.1%} | "
              f"macro F1 {result['macro_f1']:.3f}", flush=True)
    report = dict(classes=dataset.classes, manifest_sha256=manifest_hash, results=results,
                  note="Selection uses validation only. Test split previously evaluated in HW2/HW3; do not tune on these test scores.")
    (args.folder / "test_results.json").write_text(json.dumps(report, indent=2) + "\n")
    fields = ["model", "selection", "epoch", "val_loss", "val_accuracy", "test_loss", "test_accuracy", "macro_f1", "correct", "test_images"]
    with (args.folder / "test_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved test_results.json and test_summary.csv to {args.folder}")


if __name__ == "__main__":
    main()
