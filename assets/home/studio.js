(() => {
  const el = id => document.getElementById(id);
  const model = window.ISCLAirfoil, status = el('foil-status');
  if (!model || typeof model.trajectory !== 'function') {
    el('studio-placeholder').hidden = false;
    status.textContent = 'The model is unavailable. The drawing area has been left empty.';
    return;
  }

  const slider = el('foil-thickness'), target = el('foil-target');
  const button = el('generate-foil'), replay = el('replay-foil'), plot = el('studio-plot');
  const section = el('foil-section'), noiseGroup = el('foil-noise'), axes = plot.querySelector('.axis-labels');
  const phase = el('foil-phase'), motion = matchMedia('(prefers-reduced-motion: reduce)');
  let seed = null, raf = 0;
  slider.min = Math.ceil(model.minThickness * 200 - 1e-7) / 2;
  slider.max = Math.floor(model.maxThickness * 200 + 1e-7) / 2;
  slider.value = Math.max(+slider.min, Math.min(12, +slider.max));

  const X = x => (40 + 480 * x).toFixed(2);
  const Y = y => (114 - 480 * y).toFixed(2);
  const mix = (a, b, t) => a + (b - a) * t;

  function showTarget() {
    target.value = Number(slider.value).toFixed(1) + '%';
    slider.setAttribute('aria-valuetext', target.value + ' of chord');
  }

  // Render adjacent solver states in the same chord coordinates. Blend only
  // between adjacent frames for display, never between independent samples.
  function outline(a, b = a, t = 0) {
    const side = key => a[key].map(([x,y], i) => X(x) + ' ' + Y(mix(y, b[key][i][1], t)));
    const path = 'M' + [...side('upper'), ...side('lower').reverse()].join('L') + 'Z';
    plot.querySelector('.foil-outline').setAttribute('d', path);
    plot.querySelector('.foil-texture').setAttribute('d', path);
  }

  function showNoise(noise) {
    const scale = 66 / Math.max(2, ...noise.map(Math.abs));
    noiseGroup.replaceChildren();
    noise.forEach((z,i) => {
      const x = 40 + 480 * i / (noise.length - 1), y = 114 - z * scale;
      for (const [tag, attrs] of [
        ['line', {x1:x, y1:114, x2:x, y2:y, stroke:'#b59d6e'}],
        ['circle', {cx:x, cy:y, r:4, fill:'#f2d39b'}]
      ]) {
        const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
        for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
        noiseGroup.append(node);
      }
    });
  }

  function finish(shape) {
    noiseGroup.style.opacity = 0;
    axes.style.opacity = section.style.opacity = 1;
    outline(shape);
    const {upper, lower} = shape;
    const gap = i => upper[i][1] - lower[i][1];
    const i = upper.reduce((best, _, j) => gap(j) > gap(best) ? j : best, 0);
    const x = X(upper[i][0]), top = Y(upper[i][1]), bottom = Y(lower[i][1]);
    plot.querySelector('.foil-gauge').setAttribute('d', 'M'+x+' '+top+'V'+bottom+'m-4 0h8M'+x+' '+top+'m-4 0h8');
    const measured = (100 * gap(i)).toFixed(1) + '%';
    phase.textContent = '03 / Sampled section';
    el('foil-caption').textContent = 'Generated airfoil with maximum thickness ' + measured + ' of chord.';
    status.textContent = 'Sample ' + seed.toString(16).toUpperCase().padStart(8,'0') + ' / Measured thickness: ' + measured;
  }

  function run(animate) {
    cancelAnimationFrame(raf);
    const thickness = Number(slider.value) / 100;
    try {
      el('studio-placeholder').hidden = true;
      plot.removeAttribute('hidden');
      phase.hidden = false;
      replay.hidden = false;
      button.textContent = 'Sample another shape';
      if (!animate || motion.matches) { finish(model.sample(thickness,seed)); return; }

      const {noise, frames, section: final} = model.trajectory(thickness,seed);
      showNoise(noise);
      plot.querySelector('.foil-gauge').removeAttribute('d');
      el('foil-caption').textContent = 'Gaussian latent noise, followed by its evolving decoded airfoil outline.';
      status.textContent = 'Sampling an airfoil at ' + target.value + ' thickness.';
      const start = performance.now();
      function tick(now) {
        const elapsed = now - start;
        if (elapsed >= 3400 || motion.matches) { finish(final); return; }
        const blend = Math.max(0, Math.min(1, (elapsed - 500) / 330));
        noiseGroup.style.opacity = 1 - blend;
        axes.style.opacity = section.style.opacity = blend;
        if (elapsed < 830) {
          phase.textContent = '01 / Gaussian noise (' + noise.length + ' latent coordinates)';
          outline(frames[0]);
        } else if (elapsed < 3000) {
          const t = (elapsed - 830) / 2170, pos = t * (frames.length - 1), i = Math.floor(pos);
          phase.textContent = '02 / Learned flow  ·  t = ' + t.toFixed(2);
          outline(frames[i], frames[i+1], pos-i);
        } else {
          phase.textContent = '03 / Fitting final thickness';
          outline(frames[frames.length-1], final, (elapsed-3000)/400);
        }
        raf = requestAnimationFrame(tick);
      }
      tick(start);
    } catch {
      plot.setAttribute('hidden','');
      el('studio-placeholder').hidden = false;
      phase.hidden = replay.hidden = true;
      status.textContent = 'No valid section to display. Try another sample.';
    }
  }

  slider.addEventListener('input', () => {
    showTarget();
    if (seed !== null) { cancelAnimationFrame(raf); raf = requestAnimationFrame(() => run(false)); }
  });
  function newSample(animate) {
    seed = crypto.getRandomValues(new Uint32Array(1))[0];
    run(animate);
  }

  button.addEventListener('click', () => newSample(true));
  replay.addEventListener('click', () => run(true));
  showTarget();
  document.querySelector('.studio-controls').hidden = false;
  newSample(false);
})();
