# Soil Image Classification

![CI](https://github.com/Madkinny/soil-image-classification/actions/workflows/ci.yml/badge.svg)

A reproducible pipeline for classifying soil type from photos: Alluvial, Black, and Clay soil.

The project covers the full ML engineering loop on a small, messy, real-world dataset:

1. **Data audit.** Finds exact and near-duplicate images, flags photos filed under two labels, and builds a stratified, group-aware train/val/test split with zero leakage.
2. **Classical baseline.** Color and texture features (HSV histograms, Lab moments, LBP, GLCM) with scikit-learn. Model selection uses the validation split; the test split is scored once.
3. **CNN.** MobileNetV2 transfer learning: frozen-backbone head training, then partial fine-tuning, with augmentation and class weighting.
4. **Evaluation.** Accuracy, balanced accuracy, macro-F1, per-class metrics, confusion matrices, and bootstrap 95% confidence intervals, because a 28-image test set is noisy.
5. **Compression and benchmarking.** TFLite fp32 / fp16 / dynamic-range int8 export, each re-scored on the test set with model size and p50/p95 CPU latency.
6. **PyTorch port and GPU benchmark.** The same model and two-phase recipe in PyTorch, with optional mixed precision, plus a throughput and memory benchmark (fp32 vs AMP, contiguous vs channels_last, batch sizes 1–256).
7. **Serving.** A CLI (`soilclf predict`) and a Streamlit app, both using the same image loader as training, so there is no train/serve skew.

Every step is a command-line call driven by one config file (`configs/default.yaml`) and a fixed seed. Tests and CI cover the pipeline.

## Quick start

```bash
git clone https://github.com/Madkinny/soil-image-classification.git
cd soil-image-classification
make install-train          # pip install -e ".[train,app,dev]"
# put the dataset at Datasets/<class name>/*.jpg
make all                    # audit -> baseline -> train -> evaluate -> export
make app                    # Streamlit demo
```

No local GPU? [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Madkinny/soil-image-classification/blob/main/notebooks/colab_train.ipynb) runs the whole pipeline on a free T4 GPU.

Individual steps:

```bash
soilclf audit
soilclf baseline
soilclf train
soilclf evaluate
soilclf export
soilclf predict path/to/photo.jpg --model artifacts/cnn/model_fp16.tflite
soilclf --set train.epochs_head=5 --set seed=7 train     # override any config value
```

## Data audit

The raw dataset contains 235 images collected from the web. `soilclf audit` found:

| Class | Files found | Used after cleaning |
|---|---|---|
| Alluvial soil | 54 | 49 |
| Black Soil | 116 | 91 |
| Clay soil | 65 | 53 |
| **Total** | **235** | **193** |

- **40 exact duplicates removed**, e.g. `images398.jpg`, `Copy of images398.jpg`, `Copy of images398(1).jpg`.
- **8 near-duplicate groups** (re-encoded, re-cropped, or re-shot photos of the same scene) are each kept inside a single split.
- **1 label conflict**: the same stock photo appears as both Alluvial and Clay soil. Both copies are dropped.
- **Split:** 138 train / 28 val / 27 test, stratified by class, **0 duplicate groups shared between splits**.
- **The split is frozen** in [`reports/manifest.csv`](reports/manifest.csv). `soilclf audit` verifies that the files and bytes still match and reuses it, because `StratifiedGroupKFold` gave a different split under a different scikit-learn version (77 of 193 images moved). Use `--resplit` to create a new one.

Why this matters: with a plain random split, copies of the same photo land in both train and test, and test accuracy measures memorization instead of generalization.

Near-duplicate detection uses a 256-bit difference hash plus a thumbnail correlation check. The thresholds were set by inspecting candidate pairs in this dataset: true duplicates sat at ≤ 15 differing bits, or 32 bits with r = 0.985 for a re-shot photo, while unrelated photos sat at ≥ 30 bits with r < 0.82. An earlier average-hash version wrongly merged three different Black Soil photos with an Alluvial photo, which is why it was replaced.

Full report: [`reports/data_audit.md`](reports/data_audit.md).

## Results

Held-out test split (n = 27), seed 42, trained on a Colab T4 GPU in 98 seconds. Results were produced by commit `6ff9347`.

| Model | Accuracy (95% CI) | Macro-F1 (95% CI) | Recall: Alluvial / Black / Clay |
|---|---|---|---|
| Baseline: color/texture features + Random Forest | 0.778 (0.630–0.926) | 0.730 (0.534–0.883) | 3/7 · 12/12 · 6/8 |
| **MobileNetV2 transfer learning** | **0.852 (0.704–0.963)** | **0.822 (0.634–0.962)** | 4/7 · 12/12 · 7/8 |

- The CNN improves on the baseline mainly in Alluvial and Clay soil, but **the confidence intervals overlap**. With 27 test images, this run cannot show that the CNN is significantly better. More data would be needed for that.
- Alluvial soil is still the hard class for both models. It is the smallest class and is visually close to Clay soil.
- On validation (n = 28), the CNN reached 0.786 accuracy. Only 1 of 27 test images fell below the 60% confidence threshold.

<p>
  <img src="reports/cnn/confusion_matrix.png" width="45%" alt="CNN confusion matrix">
  <img src="reports/baseline/confusion_matrix.png" width="45%" alt="Baseline confusion matrix">
</p>

### Training curves and a fine-tuning bug

![Training curves](reports/cnn/training_curves.png)

The dashed line marks the switch from head training to fine-tuning the top 30 backbone layers. At that point, train accuracy dropped from 0.91 to 0.54 even though the learning rate was only 1e-5. That points to BatchNorm layers switching to training mode on small batches, not to the weight updates. The backbone was called with `training=False`, but that alone did not keep BatchNorm frozen. `cnn.unfreeze_top` now keeps every BatchNorm layer explicitly frozen during fine-tuning, and a unit test checks it. The numbers above were produced *before* this fix; running `make train evaluate export` again will reflect it.

### Compression and latency

Same 27 test images, single-image CPU inference with 1 thread on Colab:

| Variant | Size (MB) | Test accuracy | Macro-F1 | Latency p50 (ms) | Latency p95 (ms) |
|---|---|---|---|---|---|
| Keras (`.keras`) | 21.90 | 0.852 | 0.822 | 156.6 | 220.5 |
| TFLite fp32 | 8.90 | 0.852 | 0.822 | 8.6 | 13.1 |
| **TFLite fp16** | **4.52** | **0.852** | **0.822** | **8.5** | **12.9** |
| TFLite int8 (dynamic range) | 2.53 | 0.852 | 0.822 | 20.7 | 24.1 |

- **No accuracy was lost** in any compressed variant on this test set.
- **fp16 is the best trade-off:** 4.8× smaller than the Keras file and as fast as fp32. The app and CLI default to it.
- **int8 dynamic-range is the smallest (8.6× smaller) but 2.4× slower** on this CPU. Its weights are stored as int8, but activations stay in float, so the hybrid kernels pay a conversion cost. Full-integer quantization with a calibration set would be the next step if size matters more than latency.
- The Keras latency includes per-call Python and eager-execution overhead, so it is not a like-for-like kernel comparison. It shows what a naive serving loop costs.

## PyTorch port and GPU benchmark

`src/soilclf/torch_cnn.py` re-implements the CNN in PyTorch on the **same frozen split** and with the same recipe: frozen-backbone head training, then fine-tuning the last 4 feature blocks with every BatchNorm layer kept frozen (the fix from the Keras version, with a unit test that checks the running statistics do not move). The class-weighted loss follows Keras `class_weight` semantics, and early stopping restores the best validation-loss weights in each phase. Preprocessing is inside the model, as in the Keras version.

`src/soilclf/torch_bench.py` measures inference and full training-step throughput, p50/p95 latency (CUDA events, after warm-up) and peak GPU memory for fp32 vs mixed precision (fp16 autocast) and contiguous vs channels_last memory format. It also checks that mixed precision does not change the answers: maximum probability difference and argmax agreement against fp32, and test-set accuracy under each setting.

```bash
make install-torch
soilclf train-torch [--amp]       # artifacts/torch_cnn/model.pt, reports/torch_cnn/training.json
soilclf evaluate-torch [--amp]    # reports/torch_cnn/metrics.json (metrics_amp.json with --amp)
soilclf bench-torch               # reports/torch_bench/{results.csv,results.json,report.md,throughput_memory.png}
soilclf predict photo.jpg --model artifacts/torch_cnn/model.pt
```

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Madkinny/soil-image-classification/blob/main/notebooks/colab_torch_benchmark.ipynb) runs training (fp32 and AMP), evaluation, and the benchmark on a T4 GPU.

### Results (Colab T4, PyTorch 2.14.1, CUDA 13.0, seed 42)

**Accuracy.** Same frozen split, held-out test set (n = 27):

| Model | Accuracy (95% CI) | Macro-F1 (95% CI) | Recall: Alluvial / Black / Clay |
|---|---|---|---|
| Keras MobileNetV2 (before the BatchNorm fix, see above) | 0.852 (0.704–0.963) | 0.822 (0.634–0.962) | 4/7 · 12/12 · 7/8 |
| **PyTorch MobileNetV2, fp32 training** | **0.889 (0.741–1.000)** | **0.877 (0.707–1.000)** | 6/7 · 11/12 · 7/8 |
| PyTorch MobileNetV2, AMP training | 0.889 (0.741–1.000) | 0.877 (0.707–1.000) | 6/7 · 11/12 · 7/8 |

- The PyTorch model gets 24 of 27 test images right, one more than Keras: 2 more Alluvial images are correct and 1 fewer Black Soil image. **The confidence intervals overlap heavily**, so this is not evidence that one framework is better. The two runs also differ in weights, normalization, and augmentation.
- Validation accuracy was 0.857 (n = 28). 2 of 27 test images fell below the 60% confidence threshold.
- **Fine-tuning no longer collapses.** With BatchNorm frozen, train accuracy went from 0.93 to 0.87 in the first fine-tuning epoch and recovered to 0.95. The Keras run before the fix fell from 0.91 to 0.54. Early stopping ended fine-tuning after 7 epochs.
- Training (20 head + 7 fine-tune epochs) took 23.0 s in fp32 and 23.6 s with AMP. Peak GPU memory was 279 MB and 198 MB (−29%). On 138 small images the run is bound by data loading, not GPU compute, so AMP does not speed it up here.

![PyTorch training curves](reports/torch_cnn/training_curves.png)

**Mixed precision does not change the answers.** On the test set, fp32 and AMP fp16 inference give the same accuracy (0.889) and the same top-1 prediction for 27 of 27 images, with a maximum probability difference of 0.0019. AMP training reproduced the fp32-trained test metrics exactly.

**Throughput and memory** (synthetic 224×224 inputs, random weights, 10 warm-up + 50 timed iterations, CUDA events). Full table: [`reports/torch_bench/report.md`](reports/torch_bench/report.md).

| Batch 128 | Inference img/s | Training-step img/s | Training peak memory |
|---|---|---|---|
| fp32, contiguous (baseline) | 1,194 | 268 | 10.9 GB |
| fp32, channels_last | 1,152 (0.97×) | 162 (0.61×) | 11.0 GB |
| AMP fp16, contiguous | 2,136 (1.79×) | 467 (1.74×) | 5.0 GB |
| **AMP fp16, channels_last** | 2,114 (1.77×) | **669 (2.50×)** | **5.0 GB (2.2× less)** |

![Throughput and memory](reports/torch_bench/throughput_memory.png)

- **AMP roughly doubles throughput** once the GPU is busy: 1.8× for inference from batch 32 up, and 1.7–1.9× for training. The T4's tensor cores only run fp16 math.
- **channels_last only helps together with AMP.** For training it adds about 30% on top of AMP (2.30–2.50× vs 1.74–1.91× at batch 32–128). In fp32 it is slower (0.61–0.83× for training at batch 8 and up), so it should not be turned on by default.
- **AMP halves training memory**, so batch 256 fits in 9.9 GB, while fp32 training at batch 256 ran out of the T4's 14.6 GB.
- **At batch size 1, fp32 contiguous is fastest** (185 img/s, 5.4 ms). Small batches are bound by kernel-launch overhead, and AMP adds cast operations. Single-image serving does not need AMP.
- On CPU (1 thread, fp32 eager PyTorch), single-image latency is 30.9 ms p50. The TFLite fp16 model above takes 8.5 ms, so TFLite remains the right choice for CPU serving.

Known differences from the Keras model that can change accuracy: torchvision ImageNet weights instead of Keras weights, ImageNet mean/std normalization instead of scaling to [-1, 1], and rotation/zoom augmentation that fills borders with black instead of reflecting.

## Project layout

```
configs/default.yaml        all hyperparameters, paths, thresholds, seed
src/soilclf/
  data.py                   scanning, de-duplication, near-duplicate grouping, splits
  images.py                 the one image loader used everywhere (RGB, EXIF-aware)
  features.py               handcrafted color/texture features
  baseline.py               scikit-learn baseline with validation-based model selection
  cnn.py                    MobileNetV2 model, tf.data pipeline, two-phase training, evaluation
  export.py                 TFLite conversion and latency benchmark
  metrics.py                metrics, bootstrap CIs, confusion-matrix plots
  torch_cnn.py              PyTorch port: same model, split, and two-phase recipe; optional AMP
  torch_bench.py            GPU throughput / latency / memory benchmark, fp32 vs AMP agreement check
  cli.py                    `soilclf` command
app/streamlit_app.py        demo app (serves the fp16 TFLite model)
notebooks/colab_train.ipynb run everything on Colab
notebooks/colab_torch_benchmark.ipynb  PyTorch training + GPU benchmark on Colab
reports/                    committed outputs: audit, manifest, metrics, figures
tests/                      pytest suite on a synthetic dataset with planted duplicates
```

## Design decisions

- **The split is grouped by near-duplicate cluster, not by file.** This is the single most important choice for honest metrics on this dataset.
- **Preprocessing lives inside the model.** A `Rescaling` layer maps RGB [0, 255] to MobileNetV2's [-1, 1], so the CLI, the app, and TFLite all feed raw RGB and cannot get the color order or scaling wrong.
- **The test set is scored once.** Baseline model choice and CNN early stopping use the validation split only.
- **Confidence intervals are always reported.** With 27 test images, one image is about 3.7 accuracy points.
- **Library versions are saved with every metrics file.** The Random Forest baseline can shift by one test image between scikit-learn/OpenCV versions; logistic regression reproduced exactly.
- **The app abstains below 60% confidence** and warns the user instead of always forcing one of 3 labels.

## Limitations

- Small, web-scraped dataset: 193 usable images and only 27 test images, imbalanced (Black Soil is 47%), some watermarked stock photos.
- The images are not standardized field samples, so the model may learn photo style as much as soil properties.
- The dataset is not redistributed here. Use your own copy in `Datasets/`.

## Development

```bash
make install    # core + pytest, no TensorFlow
make test
```

CI runs the test suite three times: without TensorFlow (data, features, metrics, baseline, frozen-split validation), with TensorFlow (BatchNorm freezing, plus an end-to-end train → evaluate → export → predict smoke test on synthetic images), and with CPU-only PyTorch (BatchNorm freezing and running statistics, plus an end-to-end train-torch → evaluate-torch → bench-torch → predict smoke test).

Built with the help of an AI coding agent (Claude Code). The data audit thresholds and every reported number come from running the code in this repository.

## License

MIT
