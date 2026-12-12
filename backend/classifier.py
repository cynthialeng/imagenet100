"""HW4 model inference and saved evaluation."""

import csv
import hashlib
import json
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from time import perf_counter

import torch
from fastapi import APIRouter, HTTPException, Query, Request
from PIL import Image, UnidentifiedImageError

from training.data import prepare_image
from training.hw4.models import build_model


router = APIRouter(prefix="/classifier")
ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "training" / "hw4" / "outputs" / "first_comparison"
LABELS = {"convnext": "Small ConvNeXt", "mlp": "HW2 MLP", "fixed_fusion": "HW3 fixed fusion"}
ARCHITECTURES = {
    "convnext": "3×32×32 → stem (24 channels) → 2 blocks × (24, 48, 96 channels) → global average pool → 3 scores",
    "mlp": "3,072 inputs → 128 ReLU → 64 ReLU → 3 scores",
    "fixed_fusion": "CNN + MLP → 64 features each → 50/50 average → 3 scores",
}


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=503, detail="Saved model data is unavailable. Check the HW4 files in the README.") from exc


def get_entry(model_id):
    entries = {f"{name}_{rule}": (name, rule) for name in LABELS for rule in ("loss", "accuracy")}
    if model_id not in entries:
        raise HTTPException(status_code=404, detail="Model not found")
    return entries[model_id]


def read_report():
    report = read_json(OUTPUTS / "test_results.json")
    path = ROOT / "data" / "hw2" / "metadata.json"
    try:
        current_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise HTTPException(status_code=503, detail="Sample dataset is unavailable") from exc
    if current_hash != report["manifest_sha256"]:
        raise HTTPException(status_code=503, detail="Dataset changed. Re-run HW4 evaluation before displaying saved results.")
    return report


def model_data(model_id):
    name, rule = get_entry(model_id)
    report = read_report()
    row = next((row for row in report["results"] if row["model"] == name and row["selection"] == rule), None)
    if row is None:
        raise HTTPException(status_code=503, detail="Evaluation is missing for this model")
    return name, rule, report, row


@router.get("/models")
def catalog():
    report = read_report()
    manifest = read_json(ROOT / "data" / "hw2" / "metadata.json")
    models = []
    for row in report["results"]:
        name, rule = row["model"], row["selection"]
        config = read_json(OUTPUTS / name / "config.json")
        models.append(dict(id=f"{name}_{rule}", name=LABELS[name], model=name, selection=rule,
                           epoch=row["epoch"], parameters=config["parameters"],
                           architecture=ARCHITECTURES[name],
                           **{key: row[key] for key in ("val_loss", "val_accuracy", "test_loss", "test_accuracy", "macro_f1", "correct", "test_images")}))
    return dict(models=models, classes=report["classes"], default_model="convnext_loss",
                split_counts={split: sum(row["split"] == split for row in manifest["images"])
                              for split in ("train", "val", "test")})


@router.get("/results/{model_id}")
def results(model_id: str):
    name, rule, report, row = model_data(model_id)
    config = read_json(OUTPUTS / name / "config.json")
    try:
        with (OUTPUTS / name / "history.csv").open(newline="") as file:
            history = [{key: float(value) for key, value in record.items()} for record in csv.DictReader(file)]
    except OSError as exc:
        raise HTTPException(status_code=503, detail="Training history is missing") from exc
    manifest = read_json(ROOT / "data" / "hw2" / "metadata.json")
    samples = [sample for sample in manifest["images"] if sample["split"] == "test"]
    sample_ids = {sample["path"]: index for index, sample in enumerate(samples)}
    examples = [dict(sample_id=sample_ids[p["path"]], actual=p["actual"], predicted=p["predicted"],
                     correct=p["actual"] == p["predicted"], confidence=max(p["probabilities"]),
                     url=f"/prediction-samples/{sample_ids[p['path']]}/image")
                for p in row["predictions"] if p["path"] in sample_ids]
    return dict(id=model_id, name=LABELS[name], selection=rule, epoch=row["epoch"],
                architecture=ARCHITECTURES[name], classes=report["classes"], history=history,
                metrics={key: row[key] for key in ("test_loss", "test_accuracy", "macro_f1", "error_rate", "correct", "test_images")},
                per_class=row["per_class"], confusion_matrix=row["confusion_matrix"], examples=examples,
                config={key: config[key] for key in ("epochs", "learning_rate", "weight_decay", "optimizer", "seed", "batch_size", "parameters", "pretrained")})


@lru_cache(maxsize=6)
def loaded_model(model_id):
    name, rule, report, row = model_data(model_id)
    path = OUTPUTS / name / ("best_model.pt" if rule == "loss" else "best_accuracy_model.pt")
    try:
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["checkpoint_sha256"]:
            raise HTTPException(status_code=503, detail="Checkpoint changed. Re-run HW4 evaluation before serving this model.")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (checkpoint["config"]["classes"] != report["classes"]
                or checkpoint["config"]["image_size"] != 32
                or checkpoint["config"]["manifest_sha256"] != report["manifest_sha256"]):
            raise ValueError("Class order or preprocessing mismatch")
        model = build_model(name, checkpoint["config"]["seed"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        return model, report["classes"]
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        raise HTTPException(status_code=503, detail="Model checkpoint is unavailable or incompatible") from exc


def predict_bytes(content, model_id, compare):
    name, rule = get_entry(model_id)
    if not content:
        raise HTTPException(status_code=400, detail="Choose a nonempty image")
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller")
    try:
        with Image.open(BytesIO(content)) as image:
            if image.width * image.height > 20_000_000:
                raise ValueError("Image dimensions are too large; use at most 20 megapixels")
            tensor = prepare_image(image).unsqueeze(0)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="Use a readable JPEG, PNG, or other supported image up to 20 megapixels") from exc
    ids = [model_id]
    if compare:
        ids += [f"{baseline}_{rule}" for baseline in ("mlp", "fixed_fusion") if baseline != name]
    predictions = []
    for entry in ids:
        model, classes = loaded_model(entry)
        start = perf_counter()
        with torch.inference_mode():
            probabilities = model(tensor).softmax(dim=1)[0]
        index = int(probabilities.argmax())
        predictions.append(dict(model_id=entry, name=LABELS[get_entry(entry)[0]],
                                predicted_class=classes[index], inference_ms=(perf_counter() - start) * 1000,
                                probabilities=[dict(class_name=label, probability=float(probabilities[i])) for i, label in enumerate(classes)]))
    return dict(predictions=predictions, supported_classes=classes)


@router.post("/predict")
async def predict(request: Request, model_id: str = Query(default="convnext_loss"), compare: bool = Query(default=True)):
    # Bound uploads before decoding, including requests without Content-Length.
    from starlette.concurrency import run_in_threadpool
    data = bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data) > 10 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller")
    return await run_in_threadpool(predict_bytes, bytes(data), model_id, compare)
