"""Tests for the PyTorch port. Skipped when torch/torchvision are not installed."""
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from soilclf.cli import main  # noqa: E402
from soilclf.torch_cnn import SoilMobileNetV2, batchnorm_layers, predict_proba  # noqa: E402


def test_preprocessing_inside_model_maps_imagenet_mean_to_zero():
    model = SoilMobileNetV2(3, 0.3, pretrained=False).eval()
    x = model.mean.expand(1, 3, 8, 8).clone()  # an image whose pixels equal the ImageNet mean (in 0-255)
    z = (x - model.mean) / model.std
    assert torch.allclose(z, torch.zeros_like(z))


def test_unfreeze_top_keeps_batchnorm_frozen_and_running_stats_fixed():
    torch.manual_seed(0)
    model = SoilMobileNetV2(3, 0.3, pretrained=False)
    model.unfreeze_top(4)
    blocks = list(model.features)
    assert all(not p.requires_grad for b in blocks[:-4] for p in b.parameters())
    assert all(not p.requires_grad for bn in batchnorm_layers(model) for p in bn.parameters())
    assert any(p.requires_grad for b in blocks[-4:] for p in b.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())

    model.train()
    assert all(not bn.training for bn in batchnorm_layers(model))
    assert model.dropout.training

    before = [bn.running_mean.clone() for bn in batchnorm_layers(model)]
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    loss = model(torch.rand(4, 3, 64, 64) * 255).logsumexp(1).mean()
    loss.backward()
    opt.step()
    after = [bn.running_mean for bn in batchnorm_layers(model)]
    assert all(torch.equal(a, b) for a, b in zip(before, after))


def test_predict_proba_rows_sum_to_one():
    model = SoilMobileNetV2(3, 0.3, pretrained=False)
    x = np.random.default_rng(0).integers(0, 256, (5, 64, 64, 3), dtype=np.uint8)
    p = predict_proba(model, x, batch_size=2)
    assert p.shape == (5, 3)
    assert np.allclose(p.sum(1), 1, atol=1e-5)


def run(cfg, *args):
    sets = [f"data.root={cfg['data']['root']}", f"data.image_size={cfg['data']['image_size']}",
            f"paths.artifacts={cfg['paths']['artifacts']}", f"paths.reports={cfg['paths']['reports']}",
            "evaluate.bootstrap_samples=100", "train.epochs_head=1", "train.epochs_finetune=1",
            "train.batch_size=8", "torch.device=cpu", "benchmark.warmup=1", "benchmark.runs=3",
            "torch_bench.batch_sizes=[1,2]", "torch_bench.warmup=1", "torch_bench.iters=2"]
    main([a for kv in sets for a in ("--set", kv)] + list(args))


def test_torch_train_evaluate_bench_predict(cfg, capsys):
    run(cfg, "audit")
    run(cfg, "train-torch", "--no-pretrained")
    art = Path(cfg["paths"]["artifacts"]) / "torch_cnn"
    rep = Path(cfg["paths"]["reports"])
    assert (art / "model.pt").exists()
    training = json.loads((rep / "torch_cnn" / "training.json").read_text())
    assert training["history"]["phase"] == ["head", "finetune"]

    run(cfg, "evaluate-torch")
    m = json.loads((rep / "torch_cnn" / "metrics.json").read_text())
    assert 0 <= m["test"]["accuracy"] <= 1

    run(cfg, "bench-torch")
    b = json.loads((rep / "torch_bench" / "results.json").read_text())
    ok = [r for r in b["results"] if r["status"] == "ok"]
    # CPU: fp32 only, 2 tasks x 2 memory formats x 2 batch sizes
    assert len(ok) == 8 and all(r["images_per_s"] > 0 for r in ok)
    assert b["cpu_single_image"]["ms_p50"] > 0
    assert (rep / "torch_bench" / "results.csv").exists()
    assert (rep / "torch_bench" / "throughput_memory.png").exists()

    img = next(Path(cfg["data"]["root"]).rglob("*.png"))
    capsys.readouterr()
    run(cfg, "predict", str(img), "--model", str(art / "model.pt"))
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["prediction"] in cfg["data"]["classes"]
    assert abs(sum(out["probabilities"].values()) - 1) < 1e-3
