# HW4 Small ConvNeXt from scratch

Classify tabby, cauliflower, and computer keyboard using the existing HW2 data
(600 train / 150 validation / 150 test). No new images, pretrained weights,
Torchvision, or model downloads are required.

## Model

A **ConvNeXt-style adaptation**, not the published ConvNeXt-Tiny:
237,555 trainable parameters.

```text
RGB 32×32 → 3×3 stem (24 channels)
→ 2 blocks at 24 channels → downsample to 16×16
→ 2 blocks at 48 channels → downsample to 8×8
→ 2 blocks at 96 channels → global average pool → LayerNorm → 3 scores
```

Each block uses a 7×7 depthwise convolution, channel-wise LayerNorm,
4× channel expansion, GELU, projection, layer scale (initially 1e-6), and a
residual connection. Widths and depth are reduced and the stem preserves
resolution for 32×32 images. Stochastic depth is omitted for this small model.

## Run

From `imagenet100-viewer/`, with your existing Python environment activated:

```bash
python -m pip install -r backend/requirements.txt
python -m training.hw4.models
python -m unittest training.hw4.test_training -v
python -m training.hw4.train
```

The runner compares the HW2 MLP, HW3 max-pooling fixed fusion, and new model.
All are randomly initialized and use the same data, batch order, 100 epochs,
seed 42, batch size 32, and AdamW (learning rate 0.001, weight decay 0.01).
The optimizer differs from HW3's SGD; baselines are rerun with the same HW4
settings to avoid attributing that change solely to architecture. No augmentation
or preprocessing changes are introduced in this first comparison.

Only train and validation data are loaded. Save `best_model.pt` by lowest
validation cross-entropy and `best_accuracy_model.pt` by highest validation
accuracy, breaking ties by lower validation loss (exact ties keep the earlier
epoch). Each model saves weights, config, history, and summary
under `outputs/first_comparison/`; existing output directories are refused.
Use `--models convnext` to run only the new model, or `--output-dir` for a new
experiment directory. Failed runs retain partial histories and an error summary.

## Evaluate both checkpoint versions

```bash
python -m training.hw4.evaluate_test
```

Both selection rules use validation data only. The evaluator checks checkpoint
epochs against the recorded history and saves test loss, accuracy, macro F1,
per-class precision/recall/F1, confusion matrices, and per-image predictions in
`outputs/first_comparison/test_results.json` and `test_summary.csv`.
Use these test scores for reporting rather than further tuning.

Seed-42 test results on 150 images:

| Model | Loss-selected epoch / accuracy | Accuracy-selected epoch / accuracy |
|---|---|---|
| MLP | 11 / 61.3% | 11 / 61.3% |
| Fixed fusion | 7 / 62.0% | 67 / 65.3% |
| Small ConvNeXt | 42 / 74.7% | 52 / 70.7% |

Highest validation accuracy did not consistently improve test accuracy. Both
versions are retained and reported; the original loss-based policy remains
available. These results are from one seed on the previously examined test set.

For old runs that saved only the lowest-loss weights:

```bash
python -m training.hw4.recover_checkpoints training/hw4/outputs/first_comparison
```

Architecture reference: Liu et al., [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545).