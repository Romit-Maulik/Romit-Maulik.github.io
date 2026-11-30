/* Offline checks of the exact classic scripts, no npm dependencies. */
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const {createHash} = require("node:crypto");
const assets = path.resolve(__dirname, "../../assets/airfoil");
const report = require("./metrics.json");
const ctx = vm.createContext({window: {}, atob});
for (const file of ["weights.js", "model.js"]) {
  const js = fs.readFileSync(path.join(assets, file), "utf8");
  if (file === "weights.js") assert.equal(createHash("sha256").update(js).digest("hex"), report.weights_js_sha256);
  vm.runInContext(js, ctx, {filename: file});
}
const api = ctx.window.ISCLAirfoil;
const {minThickness: lo, maxThickness: hi, sample} = api;
assert.deepEqual([lo, hi], report.public_thickness_range);
let maxParityError = 0, maxThicknessError = 0, maxPeakCamber = 0, interiorContacts = 0;
for (const {t, seed, y} of report.python_parity) {
  const {upper, lower} = sample(t, seed);
  for (const [side, expected] of [[upper, y[0]], [lower, y[1]]]) {
    expected.forEach((v, i) => { maxParityError = Math.max(maxParityError, Math.abs(side[8*i][1] - v)); });
  }
}
assert.ok(maxParityError < 2e-6, "browser-port mismatch against Python-generated fixtures");
assert.deepEqual(sample(lo - 1, 42), sample(lo, "42"));
assert.deepEqual(sample(hi + 1, "delta"), sample(hi, "delta"));
assert.deepEqual(sample(lo), sample(lo, 0));
assert.throws(() => sample(NaN), /finite/);
assert.throws(() => sample(Infinity), /finite/);
assert.throws(() => sample("0.12"), /finite/);
assert.notDeepEqual(sample(0.12, 3), sample(0.12, 4));
assert.deepEqual(sample(0.12, "foil-\u2601"), sample(0.12, "foil-\u2601"));

for (const t of [lo, 0.12, hi]) {
  const trace = api.trajectory(t, "animation-check");
  assert.deepEqual(trace.section, sample(t, "animation-check"));
  assert.deepEqual(trace.noise, api.trajectory(hi, "animation-check").noise);
  assert.equal(trace.frames.length, ctx.window.ISCLAirfoilWeights.steps + 1);
  trace.frames.forEach((frame, i) => {
    assert.equal(frame.t, i / (trace.frames.length - 1));
    assert.ok(frame.upper.concat(frame.lower).every(p => p.every(Number.isFinite)));
  });
  assert.notDeepEqual(trace.frames[0].upper, trace.frames[1].upper);
}

let total = 0;
for (let c = 0; c <= 12; ++c) {
  const t = lo + (hi - lo) * c / 12;
  for (let seed = 0; seed < 100; ++seed) {
    const {upper, lower} = sample(t, seed);
    assert.equal(upper.length, 81);
    assert.equal(lower.length, 81);
    assert.equal(upper[0][0], 0);
    assert.equal(upper[0][1], 0);
    assert.equal(lower[0][1], 0);
    assert.equal(upper[80][0], 1);
    assert.equal(upper[80][1] + lower[80][1], 0);
    let peak = 0, contact = false;
    for (let i = 0; i < 81; ++i) {
      const [x, u] = upper[i], [lx, l] = lower[i];
      assert.equal(x, lx);
      assert.ok(Number.isFinite(x) && Number.isFinite(u) && Number.isFinite(l));
      assert.ok((i === 0 || x > upper[i-1][0]) && u >= l);
      contact ||= i > 0 && i < 80 && u === l;
      peak = Math.max(peak, u - l);
      maxPeakCamber = Math.max(maxPeakCamber, Math.abs(0.5 * (u + l)));
    }
    interiorContacts += Number(contact);
    maxThicknessError = Math.max(maxThicknessError, Math.abs(peak - t));
    total++;
  }
}
assert.ok(maxThicknessError < 1e-12);
assert.equal(interiorContacts, 0);
console.log(JSON.stringify({total, maxParityError, maxThicknessError, maxPeakCamber, interiorContacts}, null, 2));

// Optional actual file:// load, not a VM or a localhost server. Use a fresh
// disposable browser profile, with no file-access or web-security overrides.
if (process.argv[2] === "--chrome") {
  const os = require("node:os");
  const {pathToFileURL} = require("node:url");
  const {execFileSync} = require("node:child_process");
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "iscl-airfoil-smoke-"));
  try {
    const scripts = ["weights.js", "model.js"].map(name =>
      '<script src="' + pathToFileURL(path.join(assets, name)).href + '"></script>').join("\n");
    const page = path.join(tmp, "smoke.html");
    fs.writeFileSync(page, '<!doctype html><meta charset="utf-8"><pre id="result">idle</pre>' + scripts +
      `<script>
       const api = window.ISCLAirfoil, fixture = ${JSON.stringify(report.python_parity[1])};
       const foil = api.sample(fixture.t, fixture.seed);
       let err = 0;
       for (const [side, key] of ["upper","lower"].entries()) {
         fixture.y[side].forEach((y,i) => { err = Math.max(err, Math.abs(y - foil[key][i*8][1])); });
       }
       if (location.protocol === "file:" && err < 2e-6)
         document.getElementById("result").textContent = "passed";
       </script>`);
    const html = execFileSync(process.argv[3] || "chromium", [
      "--headless", "--disable-gpu", "--no-first-run", "--disable-background-networking",
      "--disable-component-update", "--user-data-dir=" + path.join(tmp, "profile"),
      "--dump-dom", pathToFileURL(page).href,
    ], {encoding: "utf8", timeout: 30000, stdio: ["ignore", "pipe", "pipe"]});
    assert.ok(html.includes('<pre id="result">passed</pre>'), "file:// classic scripts failed");
    console.log("Chrome file:// parity check passed");
  } finally {
    fs.rmSync(tmp, {recursive: true, force: true, maxRetries: 3});
  }
}
