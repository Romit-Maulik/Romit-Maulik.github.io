"""Train and export a small thickness-conditioned rectified flow on CPU."""
import argparse
import base64
import copy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import tempfile

import numpy as np
import torch
from torch import nn

from data import dataset, DIGEST, GRID, URL


HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "assets" / "airfoil"
SEED, DIM, HIDDEN, STEPS, ODE_STEPS = 117, 10, 64, 4800, 24


def fetch(path):
    if path.exists():
        return
    # One bounded request, atomic publish, no retries or per-profile requests.
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        subprocess.run(["curl", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
                        "--max-time", "60", "--max-filesize", "4000000",
                        URL, "-o", tmp.name], check=True)
        raw = Path(tmp.name).read_bytes()
        if sha256(raw).hexdigest() != DIGEST:
            raise ValueError("Upstream archive changed; not caching it or training.")
        os.link(tmp.name, path)


def encode(s):
    u, l = s[:, 0], s[:, 1]
    return np.concatenate([(u + l) / 2, 0.2 * np.sqrt(np.maximum(u - l, 0))], axis=1)


def decode(z, mean, decoder, target=None):
    camber, root = np.split(mean + z @ decoder, 2, axis=1)
    gap = np.maximum(root / 0.2, 0) ** 2
    camber[:, [0, -1]] = 0
    gap[:, 0] = 0
    # PCA can undershoot zero on very thin aft sections. Join neighboring
    # predicted positive gaps, retaining both actual endpoints of the model.
    for g in gap:
        valid = g > 0
        valid[[0, -1]] = True
        g[~valid] = np.interp(GRID[~valid], GRID[valid], g[valid])
    if target is not None:
        gap *= target.reshape(-1, 1) / gap.max(1, keepdims=True)
    return np.stack([camber + gap / 2, camber - gap / 2], axis=1)


class Velocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(DIM + 4, HIDDEN), nn.Tanh(),
                                 nn.Linear(HIDDEN, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, DIM))

    def forward(self, z, t, c):
        variance = (1 - t).square() + t.square()
        inputs = torch.cat([z / variance.sqrt(), 2 * t - 1,
                            torch.sin(math.pi * t), torch.cos(math.pi * t), c], 1)
        # Known velocity for independent Gaussian endpoints; learn its residual.
        return (2 * t - 1) / variance * z + self.net(inputs)


def pairs(z, c, rng):
    e = torch.randn(z.shape, generator=rng)
    t = torch.rand(len(z), 1, generator=rng)
    return ((1 - t) * e + t * z, t, c), z - e


@torch.no_grad()
def integrate(net, z, c):
    h = 1 / ODE_STEPS
    for i in range(ODE_STEPS):
        t = torch.full_like(c, i * h)
        mid = z + 0.5 * h * net(z, t, c)
        z = z + h * net(mid, t + 0.5 * h, c)
    return z.numpy()


def packed(a):
    return base64.b64encode(np.asarray(a, dtype="<f4").tobytes()).decode("ascii")


def public_noise(seed):
    # Same FNV-1a + Mulberry32 + Box-Muller as the public JS sampler (ASCII fixtures).
    mask = (1 << 32) - 1
    state = 2166136261
    for b in str(seed).encode("ascii"):
        state = ((state ^ b) * 16777619) & mask

    def uniform():
        nonlocal state
        state = (state + 0x6d2b79f5) & mask
        a = ((state ^ (state >> 15)) * (1 | state)) & mask
        a ^= (a + (((a ^ (a >> 7)) * (61 | a)) & mask)) & mask
        return ((a ^ (a >> 14)) + 0.5) / 4294967296

    result = []
    for _ in range((DIM + 1) // 2):
        r, phi = math.sqrt(-2 * math.log(uniform())), 2 * math.pi * uniform()
        result.extend([r * math.cos(phi), r * math.sin(phi)])
    return result[:DIM]


def tensor(a):
    return torch.as_tensor(a, dtype=torch.float32)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="ascii")


def train(path, assets, reports):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(SEED + 1)
    shapes, labels, split, manifest = dataset(path)
    tr, va, te = [split == key for key in ("train", "validation", "test")]
    features = encode(shapes)
    mean = features[tr].mean(0)
    _, singular, axes = np.linalg.svd(features[tr] - mean, full_matrices=False)
    scale = singular[:DIM] / math.sqrt(tr.sum() - 1)
    decoder = axes[:DIM] * scale[:, None]
    latent = tensor(((features - mean) @ axes[:DIM].T) / scale)
    cmean, cstd = float(labels[tr].mean()), float(labels[tr].std())
    cond = tensor((labels[:, None] - cmean) / cstd)
    lo, hi = np.quantile(labels[tr], [0.025, 0.975])
    lo, hi = math.ceil(lo * 100) / 100, math.floor(hi * 100) / 100
    net = Velocity()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.0001)
    ztrain, ctrain = latent[tr], cond[tr]
    fixed, target = pairs(latent[va].repeat(16, 1), cond[va].repeat(16, 1),
                          torch.Generator().manual_seed(SEED + 2))
    best_loss, best_step, state = math.inf, 0, None
    for step in range(1, STEPS + 1):
        idx = torch.randint(len(ztrain), (192,), generator=rng)
        inputs, v = pairs(ztrain[idx], ctrain[idx], rng)
        loss = (net(*inputs) - v).square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        sched.step()
        if step % 200 == 0:
            with torch.no_grad():
                val = float((net(*fixed) - target).square().mean())
            if val < best_loss:
                best_loss, best_step, state = val, step, copy.deepcopy(net.state_dict())
    net.load_state_dict(state)

    test_rng = torch.Generator().manual_seed(SEED + 3)
    fixed, target = pairs(latent[te].repeat(16, 1), cond[te].repeat(16, 1), test_rng)
    z, t, c = fixed
    with torch.no_grad():
        test_loss = float((net(*fixed) - target).square().mean())
        baseline = float((((2*t-1) / ((1-t)**2+t**2)) * z - target).square().mean())
        shuffled = float((net(z, t, c[torch.randperm(len(c), generator=test_rng)])
                          - target).square().mean())
    recon = decode(latent[te].numpy(), mean, decoder)
    in_range = te & (labels >= lo) & (labels <= hi)
    targets = np.tile(labels[in_range], 8)
    samples = integrate(net, torch.randn(len(targets), DIM, generator=test_rng),
                        tensor((targets[:, None] - cmean) / cstd))
    raw = decode(samples, mean, decoder)
    raw_tc = (raw[:, 0] - raw[:, 1]).max(1)

    weights = {
        "version": 1, "dim": DIM, "hidden": HIDDEN, "steps": ODE_STEPS, "points": len(GRID),
        "min": lo, "max": hi, "cmean": cmean, "cstd": cstd,
        "mean": packed(mean), "decoder": packed(decoder),
        "layers": [[packed(layer.weight.detach()), packed(layer.bias.detach())]
                   for layer in net.net if isinstance(layer, nn.Linear)],
    }
    js = ("// UIUC coordinate-derived conditional flow. Generated by tools/airfoil/train.py.\n"
          "window.ISCLAirfoilWeights=" + json.dumps(weights, separators=(",", ":")) + ";\n")
    fixtures = []
    for thick, seed in [(lo, "42"), ((lo + hi) / 2, "demo"), (hi, "-1")]:
        z = integrate(net, tensor([public_noise(seed)]), tensor([[(thick - cmean) / cstd]]))
        shape = decode(z, mean, decoder, np.array([thick]))[0]
        fixtures.append({"t": thick, "seed": seed, "y": shape[:, ::8].round(8).tolist()})
    report = {
        "source": URL, "archive_sha256": DIGEST, "archive_bytes": path.stat().st_size,
        "python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
        "counts": {k: len(v) for k, v in manifest.items()}, "seed": SEED,
        "trainable_parameters": sum(p.numel() for p in net.parameters()), "optimization_steps": STEPS,
        "selected_step": best_step, "public_thickness_range": [lo, hi],
        "train_pca_variance_retained": float(sum(singular[:DIM]**2) / sum(singular**2)),
        "test_pca_surface_rmse_chord": float(np.sqrt(np.mean((recon - shapes[te])**2))),
        "validation_velocity_mse": best_loss, "test_velocity_mse": test_loss,
        "test_gaussian_reference_velocity_mse": baseline, "test_shuffled_condition_velocity_mse": shuffled,
        "heldout_conditions_in_public_range": int(in_range.sum()), "raw_samples_per_condition": 8,
        "raw_thickness_mae_chord": float(abs(raw_tc - targets).mean()),
        "raw_thickness_correlation": float(np.corrcoef(raw_tc, targets)[0, 1]),
        "raw_thickness_p95_abs_error_chord": float(np.quantile(abs(raw_tc - targets), 0.95)),
        "raw_median_peak_abs_camber_chord": float(np.median(abs(raw.mean(1)).max(1))),
        "test_median_peak_abs_camber_chord_in_range": float(np.median(abs(shapes[in_range].mean(1)).max(1))),
        "weights_js_sha256": sha256(js.encode("ascii")).hexdigest(), "python_parity": fixtures,
    }
    assets.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    (assets / "weights.js").write_text(js, encoding="ascii")
    save_json(reports / "splits.json", manifest)
    save_json(reports / "metrics.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "python_parity"}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", required=True, type=Path, help="path to pinned ZIP, preferably outside the repo")
    ap.add_argument("--download", action="store_true", help="fetch once if --archive does not exist")
    ap.add_argument("--assets", type=Path, default=ASSETS)
    ap.add_argument("--reports", type=Path, default=HERE)
    args = ap.parse_args()
    if args.download:
        fetch(args.archive)
    train(args.archive, args.assets, args.reports)
