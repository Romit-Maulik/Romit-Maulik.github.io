/* Static UIUC coordinate model. Load weights.js as a classic script first. */
(function (root) {
  "use strict";
  const w = root.ISCLAirfoilWeights;
  if (!w || w.version !== 1) throw new Error("Load airfoil/weights.js before model.js");

  function unpack(text) {
    const bytes = Uint8Array.from(atob(text), ch => ch.charCodeAt(0));
    const view = new DataView(bytes.buffer);
    return Float32Array.from({length: bytes.length / 4}, (_, i) => view.getFloat32(i * 4, true));
  }
  const {dim, hidden, steps, points, min, max, cmean, cstd} = w;
  const mean = unpack(w.mean), decoder = unpack(w.decoder);
  const layers = w.layers.map(([weight, bias]) => [unpack(weight), unpack(bias)]);
  const xs = Float64Array.from({length: points}, (_, i) =>
    (1 - Math.cos(Math.PI * i / (points - 1))) / 2);

  function normals(seed) {
    const key = String(seed);
    let state = 2166136261;
    for (let i = 0; i < key.length; ++i) {
      state = Math.imul(state ^ key.charCodeAt(i), 16777619);
    }
    function uniform() {
      state = (state + 0x6d2b79f5) >>> 0;
      let a = Math.imul(state ^ (state >>> 15), state | 1);
      a ^= a + Math.imul(a ^ (a >>> 7), a | 61);
      return (((a ^ (a >>> 14)) >>> 0) + 0.5) / 4294967296;
    }
    const z = new Float64Array(dim);
    for (let i = 0; i < dim; i += 2) {
      const r = Math.sqrt(-2 * Math.log(uniform())), phi = 2 * Math.PI * uniform();
      z[i] = r * Math.cos(phi);
      if (i + 1 < dim) z[i + 1] = r * Math.sin(phi);
    }
    return z;
  }

  function dense(input, [weight, bias], output, activate) {
    for (let i = 0, k = 0; i < bias.length; ++i) {
      let v = bias[i];
      for (let j = 0; j < input.length; ++j) v += weight[k++] * input[j];
      output[i] = activate ? Math.tanh(v) : v;
    }
  }

  function integrate(thickness, seed, observe) {
    if (!Number.isFinite(thickness)) throw new TypeError("thickness must be a finite fraction");
    const target = Math.max(min, Math.min(max, thickness)), c = (target - cmean) / cstd;
    const z = normals(seed), mid = new Float64Array(dim), v = new Float64Array(dim);
    const input = new Float64Array(dim + 4), a = new Float64Array(hidden), b = new Float64Array(hidden);
    function velocity(state, t) {
      const variance = (1 - t) ** 2 + t * t, sigma = Math.sqrt(variance);
      for (let j = 0; j < dim; ++j) input[j] = state[j] / sigma;
      input[dim] = 2 * t - 1;
      input[dim + 1] = Math.sin(Math.PI * t);
      input[dim + 2] = Math.cos(Math.PI * t);
      input[dim + 3] = c;
      dense(input, layers[0], a, true);
      dense(a, layers[1], b, true);
      dense(b, layers[2], v, false);
      for (let j = 0; j < dim; ++j) v[j] += (2 * t - 1) / variance * state[j];
    }
    if (observe) observe(z, 0);
    for (let i = 0; i < steps; ++i) {
      velocity(z, i / steps);
      for (let j = 0; j < dim; ++j) mid[j] = z[j] + 0.5 / steps * v[j];
      velocity(mid, (i + 0.5) / steps);
      for (let j = 0; j < dim; ++j) z[j] += v[j] / steps;
      if (observe) observe(z, (i + 1) / steps);
    }
    return decode(z, target);
  }

  function decode(z, target) {
    const shape = Float64Array.from(mean);
    for (let i = 0, k = 0; i < dim; ++i) {
      for (let j = 0; j < shape.length; ++j) shape[j] += z[i] * decoder[k++];
    }
    shape[0] = shape[points - 1] = shape[points] = 0;
    const gap = shape.subarray(points);
    let peak = 0;
    for (let i = 0; i < points; ++i) {
      gap[i] = Math.max(0, gap[i] / 0.2) ** 2;
      peak = Math.max(peak, gap[i]);
    }
    if (target !== undefined && !(peak > 0)) throw new Error("Degenerate model output");
    // Interpolate isolated collapsed spans, keeping both predicted endpoints.
    for (let left = 0; left < points - 1;) {
      let right = left + 1;
      while (right < points - 1 && gap[right] === 0) ++right;
      for (let i = left + 1; i < right; ++i) {
        const a = (xs[i] - xs[left]) / (xs[right] - xs[left]);
        gap[i] = (1 - a) * gap[left] + a * gap[right];
      }
      left = right;
    }
    const upper = [], lower = [];
    for (let i = 0; i < points; ++i) {
      const half = target === undefined ? 0.5 * gap[i] : 0.5 * target * gap[i] / peak;
      upper.push([xs[i], shape[i] + half]);
      lower.push([xs[i], shape[i] - half]);
    }
    return {upper, lower};
  }

  function sample(thickness, seed = 0) {
    return integrate(thickness, seed);
  }

  // Preserve the unscaled decoder output at each solver station. The thickness
  // correction belongs to the final section, not to the learned flow.
  function trajectory(thickness, seed = 0) {
    let noise;
    const frames = [];
    const section = integrate(thickness, seed, (z, t) => {
      if (t === 0) noise = Array.from(z);
      frames.push({t, ...decode(z)});
    });
    return {noise, frames, section};
  }

  root.ISCLAirfoil = Object.freeze({minThickness: min, maxThickness: max, sample, trajectory});
})(window);
