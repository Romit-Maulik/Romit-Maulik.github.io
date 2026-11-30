"""Read the pinned UIUC Selig-format ZIP in memory; never extract its members."""
from hashlib import sha256
from pathlib import Path
import re
import zipfile

import numpy as np


URL = "https://m-selig.web.engr.illinois.edu/ads/archives/coord_seligFmt.zip"
DIGEST = "5a17e5400322d7d1b0171554cee3764bcf34aa2cc349e0e4e95aeafe5062fda7"
GRID = (1 - np.cos(np.linspace(0, np.pi, 81))) / 2


class Reject(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise Reject(reason)


def surface(branch):
    x, y = branch.T.copy()
    require(len(x) >= 10, "too few points per side")
    require(abs(x[-1] - 1) <= 0.003, "incomplete trailing edge")
    x[-1] = 1
    require(np.min(np.diff(x)) >= -1e-8, "not single-valued in x")
    keep = np.r_[True, np.diff(x) > 1e-8]
    require(not np.any(np.abs(np.diff(y))[~keep[1:]] > 0.0001), "vertical segment")
    x, y = x[keep], y[keep]
    require(np.max(np.diff(x)) <= 0.21, "sparse surface")
    return x, y


def canonical(raw):
    lines = raw.decode("latin1").replace("\x1a", "").strip().splitlines()
    rows = [line.split("#")[0].split() for line in lines[1:]]
    try:
        p = np.asarray([list(map(float, row)) for row in rows if row])
    except ValueError:
        raise Reject("invalid coordinate row") from None
    require(p.ndim == 2 and p.shape[1] == 2 and len(p) >= 20, "invalid coordinate table")
    require(np.isfinite(p).all(), "non-finite coordinates")
    te = (p[0] + p[-1]) / 2
    nose = p[:, 0].argmin()
    for _ in range(4):
        dx, dy = te - p[nose]
        length2 = dx * dx + dy * dy
        require(dx > 0 and abs(dy) <= 0.15 * dx, "not a near-horizontal chord")
        q = (p - p[nose]) @ np.array([[dx, -dy], [dy, dx]]) / length2
        if q[:, 0].min() >= -1e-10:
            break
        nose = q[:, 0].argmin()
    else:
        raise Reject("ambiguous leading edge")
    ux, uy = surface(q[:nose + 1][::-1])
    lx, ly = surface(q[nose:])
    # Differences of piecewise-linear functions attain extrema at their knots.
    knots = np.union1d(ux, lx)
    gap = np.interp(knots, ux, uy) - np.interp(knots, lx, ly)
    require(gap.min() >= -1e-6, "surface crossing")
    require(gap[-1] <= 0.03, "large trailing-edge gap")
    upper = np.interp(GRID, ux, uy)
    lower = np.interp(GRID, lx, ly)
    thickness = float(gap.max())
    require(0.035 <= thickness <= 0.30, "outside modeled thickness band")
    require(np.max(abs((upper + lower) / 2)) <= 0.12, "outside modeled camber band")
    return np.stack([upper, lower]), thickness


def split_for(name):
    stem = re.sub(r"(smoothed|sm|[-_]?il|mod)+$", "", Path(name).stem.lower())
    fraction = int(sha256(("iscl-cfm-v1/" + stem).encode()).hexdigest()[:8], 16) % 100
    return "test" if fraction < 10 else "validation" if fraction < 20 else "train"


def dataset(path):
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Not the pinned UIUC archive; refusing to mix dataset revisions.")
    names, coords, labels, excluded = [], [], [], {}
    with zipfile.ZipFile(path) as archive:
        for member in sorted(archive.namelist()):
            if not re.fullmatch(r"coord_seligFmt/[^/]+\.dat", member, re.I):
                continue
            name = Path(member).name
            try:
                shape, thickness = canonical(archive.read(member))
            except Reject as exc:
                excluded[name] = str(exc)
                continue
            names.append(name)
            coords.append(shape)
            labels.append(thickness)

    # Keep only the first sorted representative within a 0.001-chord envelope.
    shapes = np.stack(coords)
    keep = []
    for i, shape in enumerate(shapes):
        near = np.flatnonzero(np.max(abs(shapes[keep] - shape), axis=(1, 2)) <= 0.001)
        if near.size:
            excluded[names[i]] = "near duplicate: " + names[keep[near[0]]]
        else:
            keep.append(i)
    names = [names[i] for i in keep]
    split = np.array([split_for(name) for name in names])
    manifest = {s: [n for n, k in zip(names, split) if k == s]
                for s in ("train", "validation", "test")}
    manifest["excluded"] = dict(sorted(excluded.items()))
    return shapes[keep], np.array(labels)[keep], split, manifest
