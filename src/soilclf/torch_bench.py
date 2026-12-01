"""GPU throughput and memory benchmark for the PyTorch MobileNetV2.

Measures, for every combination of task x precision x memory format x batch size:
- latency per batch (p50 / p95 / mean, ms), timed with CUDA events after warm-up,
- throughput (images per second),
- peak GPU memory allocated (MB).

Tasks:
- `inference`: forward pass in eval mode under `torch.inference_mode()`.
- `train`: one full-network training step (forward, backward, Adam update), all layers
  trainable and BatchNorm in training mode, i.e. what training from scratch would cost.

Speed does not depend on the weights, so the benchmark uses random weights and random
inputs. Correctness is checked separately: fp32 vs mixed-precision outputs on the same batch
and, when a trained model and the dataset are available, test-set accuracy under each setting.

Also reports single-image CPU latency with 1 thread, comparable to the TFLite table.
"""
from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .metrics import environment, save_json
from .torch_cnn import SoilMobileNetV2, amp_dtype, device_info, get_device, load_model, predict_proba


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_ms(fn, warmup: int, iters: int, device: torch.device) -> np.ndarray:
    """Per-iteration wall time in ms. CUDA work is timed with events, not the Python clock."""
    for _ in range(warmup):
        fn()
    _sync(device)
    times = []
    for _ in range(iters):
        if device.type == "cuda":
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        else:
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000)
    return np.asarray(times)


def _memory_format(name: str) -> torch.memory_format:
    return {"contiguous": torch.contiguous_format, "channels_last": torch.channels_last}[name]


def build_bench_model(task: str, num_classes: int, fmt: str, device: torch.device) -> SoilMobileNetV2:
    model = SoilMobileNetV2(num_classes, dropout=0.3, pretrained=False)
    if task == "train":
        model.freeze_bn = False
        for p in model.parameters():
            p.requires_grad = True
        model.train()
    else:
        model.eval()
    return model.to(device=device, memory_format=_memory_format(fmt))


def bench_one(task: str, precision: str, fmt: str, batch_size: int, image_size: int, num_classes: int,
              device: torch.device, warmup: int, iters: int, seed: int) -> dict:
    torch.manual_seed(seed)
    amp = precision != "fp32"
    model = build_bench_model(task, num_classes, fmt, device)
    x = (torch.rand(batch_size, 3, image_size, image_size, device=device) * 255).contiguous(
        memory_format=_memory_format(fmt))
    y = torch.randint(0, num_classes, (batch_size,), device=device)
    dtype = amp_dtype(device)

    if task == "inference":
        def step():
            with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
                model(x)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler(device.type, enabled=amp)

        def step():
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
                logits = model(x)
            loss = nn.functional.cross_entropy(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    ms = time_ms(step, warmup, iters, device)
    row = {
        "task": task, "precision": precision, "memory_format": fmt, "batch_size": batch_size,
        "status": "ok",
        "ms_p50": float(np.percentile(ms, 50)), "ms_p95": float(np.percentile(ms, 95)),
        "ms_mean": float(ms.mean()),
        "images_per_s": float(batch_size / (ms.mean() / 1000)),
    }
    if device.type == "cuda":
        row["peak_memory_mb"] = torch.cuda.max_memory_allocated(device) / 2**20
    return row


def throughput_sweep(cfg: dict, device: torch.device) -> list[dict]:
    b = cfg["torch_bench"]
    size, n_cls, seed = cfg["data"]["image_size"], len(cfg["data"]["classes"]), cfg["seed"]
    precisions = [p for p in b["precisions"] if p == "fp32" or device.type == "cuda"]
    rows = []
    for task in b["tasks"]:
        for precision in precisions:
            for fmt in b["memory_formats"]:
                for bs in sorted(b["batch_sizes"]):
                    row = None
                    try:
                        row = bench_one(task, precision, fmt, bs, size, n_cls, device,
                                        b["warmup"], b["iters"], seed)
                    except torch.cuda.OutOfMemoryError:
                        pass
                    if row is None:  # free memory outside the except block, after the traceback is gone
                        gc.collect()
                        torch.cuda.empty_cache()
                        rows.append({"task": task, "precision": precision, "memory_format": fmt,
                                     "batch_size": bs, "status": "oom"})
                        print(f"{task:9s} {precision:8s} {fmt:13s} bs={bs:4d}  out of memory, skipping larger batches")
                        break
                    rows.append(row)
                    print(f"{task:9s} {precision:8s} {fmt:13s} bs={bs:4d}  {row['images_per_s']:9.1f} img/s  "
                          f"p50 {row['ms_p50']:8.2f} ms  peak {row.get('peak_memory_mb', float('nan')):8.1f} MB")
    return rows


def cpu_single_image_latency(cfg: dict) -> dict:
    """Single-image, 1-thread CPU latency in fp32 eager mode (compare with the TFLite table)."""
    size, n_cls = cfg["data"]["image_size"], len(cfg["data"]["classes"])
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        cpu = torch.device("cpu")
        model = build_bench_model("inference", n_cls, "contiguous", cpu)
        x = torch.rand(1, 3, size, size) * 255

        def step():
            with torch.inference_mode():
                model(x)

        ms = time_ms(step, cfg["benchmark"]["warmup"], cfg["benchmark"]["runs"], cpu)
    finally:
        torch.set_num_threads(threads)
    return {"threads": 1, "ms_p50": float(np.percentile(ms, 50)), "ms_p95": float(np.percentile(ms, 95))}


def precision_agreement(cfg: dict, device: torch.device, manifest: pd.DataFrame | None) -> dict:
    """Does mixed precision change the answers? Compare against fp32 on the same inputs."""
    if device.type != "cuda":
        return {"skipped": "mixed precision is only benchmarked on CUDA"}
    out: dict = {}
    model_path = Path(cfg["paths"]["artifacts"]) / "torch_cnn" / "model.pt"
    trained = model_path.exists()
    if trained:
        model = load_model(model_path, device)
    else:
        torch.manual_seed(cfg["seed"])
        model = SoilMobileNetV2(len(cfg["data"]["classes"]), 0.3, pretrained=False).to(device).eval()
    out["weights"] = "trained model" if trained else "random init (train-torch not run yet)"

    rng = np.random.default_rng(cfg["seed"])
    size = cfg["data"]["image_size"]
    x = rng.integers(0, 256, (64, size, size, 3), dtype=np.uint8)
    p32 = predict_proba(model, x, amp=False)
    p16 = predict_proba(model, x, amp=True)
    out["random_batch"] = {
        "n": len(x),
        "max_abs_prob_diff": float(np.abs(p32 - p16).max()),
        "argmax_agreement": float((p32.argmax(1) == p16.argmax(1)).mean()),
    }

    if trained and manifest is not None:
        from .cnn import load_split

        try:
            xt, yt = load_split(manifest, cfg, "test")
        except FileNotFoundError as e:
            out["test_split"] = {"skipped": f"dataset not found: {e}"}
        else:
            t32 = predict_proba(model, xt, amp=False)
            t16 = predict_proba(model, xt, amp=True)
            out["test_split"] = {
                "n": len(yt),
                "accuracy_fp32": float((t32.argmax(1) == yt).mean()),
                "accuracy_amp_fp16": float((t16.argmax(1) == yt).mean()),
                "max_abs_prob_diff": float(np.abs(t32 - t16).max()),
                "argmax_agreement": float((t32.argmax(1) == t16.argmax(1)).mean()),
            }
    return out


def speedups(df: pd.DataFrame) -> pd.DataFrame:
    """Throughput relative to fp32 + contiguous at the same task and batch size."""
    ok = df[df["status"] == "ok"].copy()
    base = ok[(ok["precision"] == "fp32") & (ok["memory_format"] == "contiguous")]
    base = base.set_index(["task", "batch_size"])["images_per_s"]
    key = list(zip(ok["task"], ok["batch_size"]))
    ok["speedup_vs_fp32"] = [r / base.get(k, np.nan) for r, k in zip(ok["images_per_s"], key)]
    return ok


def plot(df: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = df[df["status"] == "ok"]
    tasks = list(dict.fromkeys(ok["task"]))
    has_mem = "peak_memory_mb" in ok and ok["peak_memory_mb"].notna().any()
    ncols = 2 if has_mem else 1
    fig, axes = plt.subplots(len(tasks), ncols, figsize=(5 * ncols, 3.4 * len(tasks)), squeeze=False)
    for r, task in enumerate(tasks):
        sub = ok[ok["task"] == task]
        for (prec, fmt), g in sub.groupby(["precision", "memory_format"]):
            g = g.sort_values("batch_size")
            label = f"{prec}, {fmt}"
            axes[r][0].plot(g["batch_size"], g["images_per_s"], marker="o", label=label)
            if has_mem:
                axes[r][1].plot(g["batch_size"], g["peak_memory_mb"], marker="o", label=label)
        axes[r][0].set_title(f"{task}: throughput")
        axes[r][0].set_ylabel("images / s")
        if has_mem:
            axes[r][1].set_title(f"{task}: peak GPU memory")
            axes[r][1].set_ylabel("MB")
        for ax in axes[r]:
            ax.set_xscale("log", base=2)
            ax.set_xlabel("batch size")
            ax.legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def markdown(info: dict, df: pd.DataFrame, cpu: dict, agree: dict) -> str:
    lines = ["# PyTorch MobileNetV2 benchmark", ""]
    lines.append("Device: " + ", ".join(f"{k} {v}" for k, v in info.items()))
    lines.append("")
    sp = speedups(df)
    if not sp.empty:
        lines += ["| Task | Precision | Memory format | Batch | img/s | p50 ms | p95 ms | Peak MB | Speedup vs fp32 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for _, r in sp.sort_values(["task", "batch_size", "precision", "memory_format"]).iterrows():
            mem = f"{r['peak_memory_mb']:.0f}" if "peak_memory_mb" in r and pd.notna(r.get("peak_memory_mb")) else "-"
            speed = f"{r['speedup_vs_fp32']:.2f}x" if pd.notna(r["speedup_vs_fp32"]) else "n/a (fp32 OOM)"
            lines.append(f"| {r['task']} | {r['precision']} | {r['memory_format']} | {int(r['batch_size'])} | "
                         f"{r['images_per_s']:.1f} | {r['ms_p50']:.2f} | {r['ms_p95']:.2f} | {mem} | "
                         f"{speed} |")
        lines += ["", "Peak MB is `torch.cuda.max_memory_allocated`, which includes cuDNN autotuning workspace. "
                      "That is why fp32 training at batch size 1 shows about 1 GB."]
    oom = df[df["status"] == "oom"]
    if not oom.empty:
        lines += ["", "Out of memory: " + "; ".join(
            f"{r.task} {r.precision} {r.memory_format} bs={r.batch_size}" for r in oom.itertuples())]
    lines += ["", f"CPU single-image latency (1 thread, fp32 eager): p50 {cpu['ms_p50']:.1f} ms, "
                  f"p95 {cpu['ms_p95']:.1f} ms", ""]
    lines += ["## Mixed precision vs fp32 (same inputs)", "", "```", _pretty(agree), "```", ""]
    return "\n".join(lines)


def _pretty(obj) -> str:
    import json

    return json.dumps(obj, indent=2)


def run(cfg: dict, manifest: pd.DataFrame | None = None, device: str | None = None) -> dict:
    dev = get_device(device or cfg.get("torch", {}).get("device"))
    # Measure the fastest kernels: no deterministic-only algorithms, let cuDNN autotune each shape.
    torch.use_deterministic_algorithms(False)
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
    info = device_info(dev)
    print("Benchmark device:", info)
    rows = throughput_sweep(cfg, dev)
    df = pd.DataFrame(rows)
    cpu = cpu_single_image_latency(cfg)
    agree = precision_agreement(cfg, dev, manifest)

    rep = Path(cfg["paths"]["reports"]) / "torch_bench"
    rep.mkdir(parents=True, exist_ok=True)
    speedups(df).to_csv(rep / "results.csv", index=False)
    save_json({"device_info": info, "environment": environment(), "config": cfg["torch_bench"],
               "image_size": cfg["data"]["image_size"], "results": rows,
               "cpu_single_image": cpu, "precision_agreement": agree}, rep / "results.json")
    plot(df, rep / "throughput_memory.png")
    md = markdown(info, df, cpu, agree)
    (rep / "report.md").write_text(md)
    print(md)
    return {"results": rows, "cpu_single_image": cpu, "precision_agreement": agree}
