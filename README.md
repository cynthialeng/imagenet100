# ImageNet100 Viewer

A local image-classification and annotation app. Select a sample or upload an
image, compare a small ConvNeXt classifier with MLP and CNN–MLP baselines, and
inspect successes, failures, and training curves. The classifier recognizes
**tabby cats, cauliflower, and computer keyboards** only.

## Setup and run

Requirements: Python 3.11 (recommended) or 3.12, Node.js 22.12+, and npm. Docker is optional.
Run all commands from **`imagenet100-viewer/`**, the directory containing
`package.json` and `backend/`.

Terminal 1 — backend:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.main:app --reload --port 8000
```

On Windows, activate with `.venv\Scripts\activate`.
If using an existing environment in the parent `viewer/` folder, activate that
instead. Keep this terminal running.

Terminal 2 — frontend:

```bash
npm ci
npm run dev
```

Open **http://localhost:5173**. The Vite server forwards `/api` requests to
`127.0.0.1:8000`. If Vite chooses another port, use the URL it prints.
The API documentation is at http://localhost:8000/docs.

### Docker backend

Instead of the local backend command, run:

```bash
docker compose up --build
```

Start the frontend separately using the commands above. Do not run both backend
options on port 8000. SQLite annotations and interactive training runs persist
through bind mounts. Docker must have access to the included data and weights.

## App workflow

- **Predict:** choose a model/checkpoint, select a test image or upload an image,
  and click Predict image. Optional comparison runs the same image through the
  MLP and fixed-fusion baselines with the same selection policy. The app displays
  class probabilities, the actual label for samples, and forward-pass timing.
- **Evaluate:** compare all six checkpoints; select a table row to inspect its
  architecture, training curves, confusion matrix, and per-class metrics. Filter
  correct/incorrect examples by actual class. Click an example to inspect it in
  Predict. Examples are shown in dataset order, not cherry-picked.
- **Browse & annotate:** the original 50-image viewer, with zoom, pan, labeled
  bounding boxes, and SQLite save/retrieve/delete. These 50 images cover more
  classes than the three-class classifier supports.
- **Training lab:** change learning rate and epochs for the original MLP, start
  or stop a run, watch live curves, and try the run's best model. Runs save
  separately and do not replace the evaluated classifiers.

Uploads are processed locally by the backend and are not saved. The classifier always chooses one of its
three labels, even for unrelated subjects. 

## Models, data, and results

The baseline MLP has layers 3,072 → 128 → 64 → 3 with ReLU. The HW3 baseline
combines 64 CNN features and 64 MLP features with a fixed 50/50 average; its CNN
uses global max pooling. The HW4 model is a small ConvNeXt-style adaptation with widths 24/48/96, two residual blocks per stage, 7×7 depthwise convolutions,
LayerNorm, GELU, and layer scaling. It has 237,555 parameters.
This is not the published ConvNeXt-Tiny. All weights are trained from scratch;
no pretrained ImageNet weights or model downloads are used.

Data: a public ImageNet100 subset, with **600 train / 150 validation / 150 test**
images in `data/hw2/`, indexed by `metadata.json`.
Inputs use RGB conversion, bilinear resize to 32×32, and pixel scaling to 0–1.
Train and validation come from the official training split; test set comes from the official validation split. The separate original viewer samples are in
`public/samples/metadata.json`.

HW4 reruns the baselines with the same AdamW optimizer, learning rate 0.001,
weight decay 0.01, 100 epochs, batch size 32, and seed 42. These differ from HW3's SGD settings.

| Model | Loss-selected test accuracy | Accuracy-selected test accuracy |
|---|---:|---:|
| HW2 MLP, retrained | 61.3% | 61.3% |
| HW3 fixed fusion, retrained | 62.0% | 65.3% |
| Small ConvNeXt | 74.7% | 70.7% |

The original HW3 fixed-fusion SGD run reached 66.0% test accuracy. Loss-selected ConvNeXt is the app's default;
all six checkpoints remain selectable. Accuracy ties use lower validation loss.
Test data is never used for weight updates or checkpoint selection.

Accuracy is the fraction correct. Precision measures correctness of a predicted class; recall measures how many true class images are found. Macro F1 averages
class-wise F1 equally. Cross-entropy also reflects prediction confidence.
The app reports these metrics on 150 held-out images and shows saved mistakes.
The default ConvNeXt confused 15 keyboards with cats. Possible contributors
include lost detail at 32×32 and images containing both objects; counts alone
cannot establish the cause.

The models overfit, and higher validation accuracy did not consistently improve
test accuracy. Only one seed was used. Future work would repeat seeds. 

## Reproduce the experiments

See [HW3](training/hw3/README.md) and [HW4](training/hw4/README.md) for architecture
and experiment details. To reproduce HW4 in a fresh directory:

```bash
python -m training.hw4.train --output-dir training/hw4/outputs/reproduction
python -m training.hw4.evaluate_test training/hw4/outputs/reproduction
```

Each model saves `best_model.pt` (lowest validation loss) and
`best_accuracy_model.pt` (highest validation accuracy, ties by lower loss), plus
config, CSV history, and summary. 

The app reads `training/hw4/outputs/first_comparison/`, including all six weights,
configs, histories, and `test_results.json`. Those files are included in the repo.


## Troubleshooting

- Connection errors: keep both servers running; restart Vite after config changes.
- Import errors for `backend`: run from `imagenet100-viewer/`.
- Missing model results: check the files under `training/hw4/outputs/first_comparison/`.
- Port conflict: stop the other backend instead of starting Docker and Uvicorn together.

## Main libraries and attribution

React/Vite; FastAPI/Uvicorn; PyTorch; NumPy/Pillow; SQLite; optional Docker Compose.
Annotations use a REST API; the browser never accesses SQLite directly.
Architecture reference: Liu et al., [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545).
Dataset: [clane9/imagenet-100](https://huggingface.co/datasets/clane9/imagenet-100).