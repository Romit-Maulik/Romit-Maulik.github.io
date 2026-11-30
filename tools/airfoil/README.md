# UIUC airfoil section generator

A small conditional flow matching model of two-dimensional cross-section coordinates.
It conditions on one observed **geometric** quantity: maximum upper-minus-lower
separation at a common chordwise station, divided by chord. It does not predict
lift, drag, stall, or suitability for flight. Samples are for visualization only.

## Browser contract

Load classic scripts `assets/airfoil/weights.js` **then** `assets/airfoil/model.js`.
No module loader, fetch, server, external dependency, or initialization promise.
Under HTTP(S) or `file://`:

```js
const {minThickness, maxThickness, sample} = window.ISCLAirfoil;
const {upper, lower} = sample(0.12, "section-7");
```

- Range: **0.06 to 0.21** (6% to 21%). Finite numeric inputs clamp to the range;
  non-numbers, NaN, and infinities throw. Use fractions, not percentages.
- Numeric and string seeds are converted to strings; absent seed defaults to 0.
  Equal seed and condition reproduce a sample. Keeping the seed fixed while
  adjusting thickness follows the same initial noise through the conditional flow.
- Each side is a fresh array of 81 `[x,y]` pairs, both **leading to trailing
  edge**, increasing from x=0 to x=1 on a cosine grid. The leading edge is shared;
  the trailing-edge midpoint is on the chord, but its gap need not be zero.
  Reverse one side in the renderer to trace a closed outline.
- `trajectory(thickness, seed)` also returns the starting `noise` coefficients,
  the unscaled decoded `frames` at solver times 0 through 1, and the final,
  thickness-adjusted `section` (identical to `sample(thickness, seed)`).
  The homepage interpolates adjacent frames for playback, not for inference.
- Only the two model scripts are needed for inference.
  There are no source shapes, shape lookup tables, or precomputed seed galleries inside.

## Source and selection

Credit: [UIUC Airfoil Coordinates Database](https://m-selig.web.engr.illinois.edu/ads/coord_database.html),
Michael Selig, the UIUC Applied Aerodynamics Group, and the individual coordinate
contributors. Source: the official [Selig-format ZIP](https://m-selig.web.engr.illinois.edu/ads/archives/coord_seligFmt.zip),
listed by UIUC as updated February 23, 2026. Retrieved November 29, 2026 (US Eastern).
The ZIP was 1,073,409 bytes, SHA-256
`5a17e5400322d7d1b0171554cee3764bcf34aa2cc349e0e4e95aeafe5062fda7`.
Public access is not a blanket license claim. We do not redistribute the archive.

`data.py` reads members directly from the pinned ZIP. Its 1,665 top-level DAT
files have Selig ordering: upper trailing edge to nose to lower trailing edge.
We align the nose-to-trailing-edge-midpoint chord with x, divide both axes by
its length, split the surfaces at the leading edge, and use linear interpolation.
The measured label is the maximum gap on the **union of the original surface
knots** after normalization; this gives the maximum of the piecewise-linear gap,
not a thickness inferred from a name or a grid-point approximation.

The loader rejects malformed or nonfinite records, short or sparse sides,
non-monotone surfaces, incomplete trailing edges, crossings (tolerance 0.000001
chord), and geometry outside the modeled envelope: thickness 0.035 to 0.30,
peak absolute camber at most 0.12, trailing gap at most 0.03 chord. It rejects
near-duplicates before splitting: in filename order, keep the first contour
unless an earlier kept contour differs by at most 0.001 chord at every resampled
surface ordinate. Of 79 exclusions, 23 are near-duplicates.

`splits.json` accounts for every filename exactly once: **1,264 train, 170
validation, 152 test**, or an exclusion reason (including the duplicate's
representative). Splits use SHA-256 buckets of normalized filenames, grouping
common smoothed/modified suffixes. Distinct designs from the same broader
family can span splits: this is a profile holdout, **not** a family holdout.
Only training profiles determine the PCA basis, normalization statistics, and
public interval (2.5th/97.5th thickness percentiles rounded inward to 0.01).

## Model and checks

1. Encode 81 camber ordinates and 81 scaled square-root gaps. Train-only PCA
   and whitening reduce these features to 10 coordinates (99.78% retained
   variance; held-out surface reconstruction RMSE 0.000806 chord).
2. Draw independent Gaussian noise `e`, a training latent `z`, its measured
   thickness `c`, and uniform time `t`. Regress velocity against `z-e` at
   `(1-t)e+t*z`, using MSE. The field adds a learned residual to the analytic
   independent-Gaussian velocity. A 64/64 tanh MLP sees the scaled current
   latent, three time features, and standardized thickness: 5,770 trainable parameters.
3. Fit with AdamW, batch size 192, seed 117, 4,800 CPU steps. Select the lowest
   fixed validation velocity MSE every 200 steps (selected: 4,000). The test set
   is not used for PCA, range selection, or checkpoint selection.
4. At inference, integrate from seeded Gaussian noise with 24 explicit midpoint
   steps, undo whitening/PCA, and recover camber and nonnegative gap. If a
   square-root gap undershoots zero, interpolate the collapsed interior span
   between predicted neighbors, retaining the endpoints. Finally scale only the
   gap to match the requested fraction exactly, without scaling camber.

`metrics.json` records versions, checkpoint, artifact hash, held-out diagnostics
and Python reference outputs. Test velocity MSE: **1.306** vs **1.532** for the
analytic Gaussian reference and **2.279** with shuffled thickness labels. On
eight independent draws for each of 145 in-range held-out profiles, **before
exact thickness adjustment**, mean absolute thickness error was **0.00286 chord**,
95th percentile 0.00767, correlation 0.995. This measures conditioning, not
reconstruction of a particular target profile. Conditioning alone cannot identify
any particular shape. The lightweight PCA model smooths fine geometric details.

`verify.cjs` checks the exported artifact hash, determinism, different seeds,
clamping, invalid input, Python parity (three conditions), and finite ordered
surfaces/endpoint geometry on 100 seeds at 13 conditions. Verified on 1,300
draws: no crossings or interior contacts; maximum final thickness error
5.6e-17 chord; maximum deviation at Python fixture stations below 1.0e-8 chord.
These checks are geometric and do not validate aerodynamic behavior.

## Reproduce

Run from the website root with Python 3.11, NumPy and CPU PyTorch (fitted with
3.11.4 / 2.4.2 / 2.10.0). Node 18+ is sufficient for the offline JS checks.
The example writes *all* new outputs outside the repository. The pinned ZIP is
downloaded once only if missing. With an existing ZIP, omit `--download` for
fully offline training. A changed upstream checksum is an error, not a fallback.

```sh
work=$(mktemp -d)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  PYTHONDONTWRITEBYTECODE=1 python3 tools/airfoil/train.py \
  --archive "$work/coord_seligFmt.zip" --download \
  --assets "$work/assets" --reports "$work/reports"
node tools/airfoil/verify.cjs
# Optional: isolated local-file smoke test of the shipped scripts in actual Chrome.
node tools/airfoil/verify.cjs --chrome "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
```

Remove the disposable work directory when finished. To deliberately regenerate
the shipped weights, manifest, and metrics instead, omit `--assets` and
`--reports`. Compare results within tolerance on other BLAS/PyTorch versions;
binary reproducibility is not promised across runtimes. No optimizer checkpoint
or bulk source data is needed by the website.
