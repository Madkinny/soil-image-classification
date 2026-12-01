# PyTorch MobileNetV2 benchmark

Device: device cuda, torch 2.14.1+cu130, torchvision 0.29.1+cu130, gpu Tesla T4, gpu_memory_gb 14.56, cuda 13.0, cudnn 92800

| Task | Precision | Memory format | Batch | img/s | p50 ms | p95 ms | Peak MB | Speedup vs fp32 |
|---|---|---|---|---|---|---|---|---|
| inference | amp_fp16 | channels_last | 1 | 140.4 | 7.05 | 7.94 | 33 | 0.76x |
| inference | amp_fp16 | contiguous | 1 | 105.2 | 8.90 | 14.59 | 33 | 0.57x |
| inference | fp32 | channels_last | 1 | 128.0 | 7.57 | 9.85 | 29 | 0.69x |
| inference | fp32 | contiguous | 1 | 185.2 | 5.36 | 6.00 | 28 | 1.00x |
| inference | amp_fp16 | channels_last | 8 | 1079.2 | 7.37 | 8.00 | 144 | 1.03x |
| inference | amp_fp16 | contiguous | 8 | 1113.3 | 6.85 | 10.05 | 97 | 1.06x |
| inference | fp32 | channels_last | 8 | 788.8 | 10.04 | 13.99 | 112 | 0.75x |
| inference | fp32 | contiguous | 8 | 1050.2 | 6.89 | 9.77 | 155 | 1.00x |
| inference | amp_fp16 | channels_last | 32 | 2176.0 | 14.70 | 14.92 | 526 | 1.82x |
| inference | amp_fp16 | contiguous | 32 | 2120.5 | 15.06 | 15.23 | 334 | 1.78x |
| inference | fp32 | channels_last | 32 | 1203.8 | 26.58 | 26.69 | 789 | 1.01x |
| inference | fp32 | contiguous | 32 | 1193.7 | 26.81 | 26.86 | 399 | 1.00x |
| inference | amp_fp16 | channels_last | 64 | 2196.8 | 29.08 | 29.42 | 1036 | 1.84x |
| inference | amp_fp16 | contiguous | 64 | 2148.4 | 29.78 | 29.97 | 652 | 1.80x |
| inference | fp32 | channels_last | 64 | 1205.4 | 53.06 | 53.46 | 777 | 1.01x |
| inference | fp32 | contiguous | 64 | 1193.3 | 53.66 | 53.86 | 777 | 1.00x |
| inference | amp_fp16 | channels_last | 128 | 2114.1 | 60.66 | 60.85 | 2051 | 1.77x |
| inference | amp_fp16 | contiguous | 128 | 2135.8 | 59.78 | 60.88 | 1285 | 1.79x |
| inference | fp32 | channels_last | 128 | 1152.0 | 111.11 | 112.24 | 1536 | 0.97x |
| inference | fp32 | contiguous | 128 | 1193.6 | 107.15 | 108.05 | 1536 | 1.00x |
| inference | amp_fp16 | channels_last | 256 | 2109.9 | 121.58 | 122.09 | 4085 | 1.80x |
| inference | amp_fp16 | contiguous | 256 | 2111.1 | 121.52 | 122.30 | 2554 | 1.80x |
| inference | fp32 | channels_last | 256 | 1092.0 | 234.39 | 238.34 | 3056 | 0.93x |
| inference | fp32 | contiguous | 256 | 1171.7 | 218.38 | 221.05 | 3056 | 1.00x |
| train | amp_fp16 | channels_last | 1 | 34.8 | 27.69 | 37.31 | 86 | 0.76x |
| train | amp_fp16 | contiguous | 1 | 36.9 | 26.35 | 32.12 | 86 | 0.81x |
| train | fp32 | channels_last | 1 | 43.5 | 22.48 | 26.77 | 1006 | 0.95x |
| train | fp32 | contiguous | 1 | 45.6 | 21.36 | 23.64 | 1005 | 1.00x |
| train | amp_fp16 | channels_last | 8 | 275.8 | 28.32 | 33.05 | 361 | 1.13x |
| train | amp_fp16 | contiguous | 8 | 262.6 | 29.39 | 38.43 | 361 | 1.08x |
| train | fp32 | channels_last | 8 | 203.2 | 38.97 | 41.78 | 1559 | 0.83x |
| train | fp32 | contiguous | 8 | 244.0 | 32.33 | 35.88 | 1556 | 1.00x |
| train | amp_fp16 | channels_last | 32 | 629.4 | 50.48 | 52.71 | 1293 | 2.35x |
| train | amp_fp16 | contiguous | 32 | 512.2 | 62.37 | 63.64 | 1293 | 1.91x |
| train | fp32 | channels_last | 32 | 191.0 | 167.82 | 170.32 | 3451 | 0.71x |
| train | fp32 | contiguous | 32 | 267.9 | 119.33 | 120.76 | 3359 | 1.00x |
| train | amp_fp16 | channels_last | 64 | 624.0 | 102.13 | 105.80 | 2544 | 2.30x |
| train | amp_fp16 | contiguous | 64 | 510.0 | 125.46 | 126.97 | 2542 | 1.88x |
| train | fp32 | channels_last | 64 | 182.8 | 350.15 | 358.03 | 5946 | 0.68x |
| train | fp32 | contiguous | 64 | 270.8 | 236.04 | 239.70 | 5763 | 1.00x |
| train | amp_fp16 | channels_last | 128 | 669.1 | 191.22 | 193.19 | 5008 | 2.50x |
| train | amp_fp16 | contiguous | 128 | 467.2 | 273.99 | 278.81 | 5004 | 1.74x |
| train | fp32 | channels_last | 128 | 162.3 | 789.38 | 798.92 | 10950 | 0.61x |
| train | fp32 | contiguous | 128 | 267.9 | 476.98 | 485.94 | 10912 | 1.00x |
| train | amp_fp16 | channels_last | 256 | 638.9 | 401.89 | 405.80 | 9945 | n/a (fp32 OOM) |
| train | amp_fp16 | contiguous | 256 | 493.6 | 518.78 | 527.22 | 9943 | n/a (fp32 OOM) |

Peak MB is `torch.cuda.max_memory_allocated`, which includes cuDNN autotuning workspace. That is why fp32 training at batch size 1 shows about 1 GB.

Out of memory: train fp32 contiguous bs=256; train fp32 channels_last bs=256

CPU single-image latency (1 thread, fp32 eager): p50 30.9 ms, p95 35.5 ms

## Mixed precision vs fp32 (same inputs)

```
{
  "weights": "trained model",
  "random_batch": {
    "n": 64,
    "max_abs_prob_diff": 0.0020248889923095703,
    "argmax_agreement": 0.984375
  },
  "test_split": {
    "n": 27,
    "accuracy_fp32": 0.8888888888888888,
    "accuracy_amp_fp16": 0.8888888888888888,
    "max_abs_prob_diff": 0.0019297599792480469,
    "argmax_agreement": 1.0
  }
}
```
