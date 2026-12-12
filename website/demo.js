/* Live demo: GeoMoE's hierarchical search over the released Seattle descriptors.
 *
 * Every number shown is computed here, in the browser, from the released
 * B11/E5 test descriptors (int8, one scale per vector) and the router
 * probabilities recorded from the same forward pass. The beam follows the
 * paper's protocol: K = 4, temperature 0.07, no PRC rerank.
 */
(() => {
  const root = document.querySelector("[data-demo]");
  if (!root) return;

  const BASE = "assets/demo/";
  const DIM = 768;
  const COLORS = { l1: "#f5281d", l2: "#21c15b", l3: "#00afef", hit: "#f28a22" };
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  const canvas = root.querySelector("[data-demo-map]");
  const context = canvas.getContext("2d");
  const badge = root.querySelector("[data-demo-badge]");
  const loading = root.querySelector("[data-demo-loading]");
  const queryView = root.querySelector("[data-demo-query]");
  const pano = root.querySelector("[data-demo-pano]");
  const coords = root.querySelector("[data-demo-coords]");
  const runButton = root.querySelector("[data-demo-run]");
  const randomButtons = [...root.querySelectorAll("[data-demo-random]")];
  const zoomButtons = [...root.querySelectorAll("[data-demo-zoom]")];
  const hint = root.querySelector("[data-demo-hint]");
  const hover = root.querySelector("[data-demo-hover]");
  const hoverImage = hover.querySelector("img");
  const steps = [...root.querySelectorAll("[data-step]")];

  let data = null;
  let size = 0;
  let dpr = 1;
  let frame = 0;
  let runToken = 0;
  const camera = { x: 0.5, y: 0.5, z: 1 };
  let flight = null;
  const view = { selected: -1, hover: -1, stage: "idle", trace: null };
  const overview = new Image();
  const tileCache = new Map();

  /* ---------- Data ---------- */

  async function load() {
    const [meta, router, vectors, scales] = await Promise.all([
      fetch(`${BASE}seattle.json`).then((response) => response.json()),
      fetch(`${BASE}router.json`).then((response) => response.json()),
      fetch(`${BASE}vectors.i8`).then((response) => response.arrayBuffer()),
      fetch(`${BASE}scales.f32`).then((response) => response.arrayBuffer()),
    ]);
    const counts = meta.counts;
    const base = {
      L1: 0,
      L2: counts.L1,
      L3: counts.L1 + counts.L2,
      Q: counts.L1 + counts.L2 + counts.L3,
    };
    const vec = new Int8Array(vectors);
    const scale = new Float32Array(scales);
    if (vec.length !== (base.Q + counts.queries) * DIM || scale.length !== base.Q + counts.queries) {
      throw new Error("Descriptor files do not match the metadata");
    }

    const l2Index = new Map(meta.L2.map(([r, c], index) => [r * 16 + c, index]));
    const windowStart = (index) => Math.min(Math.max(index - 2, 0), 12);
    const l1Children = meta.L1.map(([r, c]) => {
      const group = [];
      for (let row = windowStart(r); row < windowStart(r) + 4; row += 1) {
        for (let col = windowStart(c); col < windowStart(c) + 4; col += 1) {
          const child = l2Index.get(row * 16 + col);
          if (child !== undefined) group.push(child);
        }
      }
      return group;
    });
    const l2Children = meta.L2.map(() => []);
    meta.L3.forEach(([r, c], index) => {
      l2Children[l2Index.get(Math.floor(r / 4) * 16 + Math.floor(c / 4))].push(index);
    });

    const [minLon, minLat, maxLon, maxLat] = meta.bounds;
    const toWorld = (lat, lon) => [(lon - minLon) / (maxLon - minLon), (maxLat - lat) / (maxLat - minLat)];

    data = {
      meta,
      router,
      vec,
      scale,
      base,
      l1Children,
      l2Children,
      windowStart,
      toWorld,
      points: meta.points.map(([lat, lon]) => toWorld(lat, lon)),
      queries: meta.queries.map((query) => ({ ...query, world: toWorld(query.lat, query.lon) })),
    };
  }

  function dot(a, b) {
    const { vec, scale } = data;
    let sum = 0;
    const offsetA = a * DIM;
    const offsetB = b * DIM;
    for (let k = 0; k < DIM; k += 1) sum += vec[offsetA + k] * vec[offsetB + k];
    return sum * scale[a] * scale[b];
  }

  function logSoftmax(values, temperature) {
    let max = -Infinity;
    for (const value of values) max = Math.max(max, value / temperature);
    let total = 0;
    for (const value of values) total += Math.exp(value / temperature - max);
    const shift = max + Math.log(total);
    return values.map((value) => value / temperature - shift);
  }

  /* The paper's K = 4 probabilistic beam, restricted to Seattle's galleries. */
  function search(queryIndex) {
    const { meta, base, l1Children, l2Children } = data;
    const T = meta.temperature;
    const K = meta.beam;
    const q = base.Q + queryIndex;

    const l1Sim = meta.L1.map((_, index) => dot(q, base.L1 + index));
    const l1LogP = logSoftmax(l1Sim, T);
    const l1Order = l1LogP.map((_, index) => index).sort((a, b) => l1LogP[b] - l1LogP[a] || a - b);
    const l1Kept = l1Order.slice(0, K);

    const merged = new Map();
    l1Kept.forEach((window) => {
      const children = l1Children[window];
      const raw = children.map((child) => dot(q, base.L2 + child));
      const local = logSoftmax(raw, T);
      children.forEach((child, k) => {
        const path = l1LogP[window] + local[k];
        const previous = merged.get(child);
        if (!previous || path > previous.path) merged.set(child, { index: child, path, sim: raw[k], window });
      });
    });
    const l2Candidates = [...merged.values()];
    const l2Kept = [...l2Candidates].sort((a, b) => b.path - a.path).slice(0, K);

    const l3Candidates = [];
    let best = null;
    l2Kept.forEach((parent) => {
      const children = l2Children[parent.index];
      if (!children.length) return;
      const raw = children.map((child) => dot(q, base.L3 + child));
      const local = logSoftmax(raw, T);
      children.forEach((child, k) => {
        const candidate = { index: child, path: parent.path + local[k], sim: raw[k], parent: parent.index };
        l3Candidates.push(candidate);
        if (!best || candidate.path > best.path) best = candidate;
      });
    });
    const l3Ranked = [...l3Candidates].sort((a, b) => b.path - a.path);

    const expect = meta.queries[queryIndex].expect;
    const matches =
      expect.l1.every((value, k) => value === l1Kept[k]) &&
      expect.l2.every((value, k) => value === l2Kept[k].index) &&
      expect.top === best.index;
    if (!matches) console.warn("GeoMoE demo: browser search differs from the offline export", queryIndex);

    return {
      l1: { sim: l1Sim, logp: l1LogP, kept: l1Kept },
      l2: { candidates: l2Candidates, kept: l2Kept },
      l3: { candidates: l3Candidates, ranked: l3Ranked, best },
      compared: meta.L1.length + l2Candidates.length + l3Candidates.length,
      matches,
    };
  }

  /* ---------- Geometry ---------- */

  const l2Rect = ([r, c]) => [c / 16, r / 16, 1 / 16, 1 / 16];
  const l3Rect = ([r, c]) => [c / 64, r / 64, 1 / 64, 1 / 64];
  function windowRect([r, c]) {
    const x0 = Math.max(c - 1.5, 0);
    const y0 = Math.max(r - 1.5, 0);
    const x1 = Math.min(c + 2.5, 16);
    const y1 = Math.min(r + 2.5, 16);
    return [x0 / 16, y0 / 16, (x1 - x0) / 16, (y1 - y0) / 16];
  }

  function union(rects) {
    let x0 = Infinity;
    let y0 = Infinity;
    let x1 = -Infinity;
    let y1 = -Infinity;
    rects.forEach(([x, y, w, h]) => {
      x0 = Math.min(x0, x);
      y0 = Math.min(y0, y);
      x1 = Math.max(x1, x + w);
      y1 = Math.max(y1, y + h);
    });
    return [x0, y0, x1 - x0, y1 - y0];
  }

  function fit([x, y, w, h], padding = 0.12) {
    const span = Math.max(w, h) * (1 + padding * 2);
    const z = Math.min(Math.max(1 / span, 1), 24);
    return clampCamera({ x: x + w / 2, y: y + h / 2, z });
  }

  function clampCamera(target) {
    const z = Math.min(Math.max(target.z, 1), 24);
    const half = 0.5 / z;
    return {
      x: Math.min(Math.max(target.x, half), 1 - half),
      y: Math.min(Math.max(target.y, half), 1 - half),
      z,
    };
  }

  function haversine(lat1, lon1, lat2, lon2) {
    const rad = Math.PI / 180;
    const a =
      Math.sin(((lat2 - lat1) * rad) / 2) ** 2 +
      Math.cos(lat1 * rad) * Math.cos(lat2 * rad) * Math.sin(((lon2 - lon1) * rad) / 2) ** 2;
    return 2 * 6371000 * Math.asin(Math.sqrt(a));
  }

  function l3Center([r, c]) {
    const [minLon, minLat, maxLon, maxLat] = data.meta.bounds;
    return [maxLat - ((r + 0.5) / 64) * (maxLat - minLat), minLon + ((c + 0.5) / 64) * (maxLon - minLon)];
  }

  /* ---------- Rendering ---------- */

  function resize() {
    const box = canvas.getBoundingClientRect();
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    size = Math.round(box.width);
    canvas.width = Math.round(size * dpr);
    canvas.height = Math.round(size * dpr);
    requestDraw();
  }

  function requestDraw() {
    if (!frame) frame = requestAnimationFrame(draw);
  }

  function screen(wx, wy) {
    const scale = size * camera.z;
    return [(wx - camera.x) * scale + size / 2, (wy - camera.y) * scale + size / 2];
  }

  function toWorldPoint(sx, sy) {
    const scale = size * camera.z;
    return [(sx - size / 2) / scale + camera.x, (sy - size / 2) / scale + camera.y];
  }

  function rectPath([x, y, w, h]) {
    const [sx, sy] = screen(x, y);
    const scale = size * camera.z;
    return [sx, sy, w * scale, h * scale];
  }

  function tileImage(r, c) {
    const key = `${String(r).padStart(2, "0")}_${String(c).padStart(2, "0")}`;
    if (!tileCache.has(key)) {
      const image = new Image();
      image.decoding = "async";
      image.onload = requestDraw;
      image.src = `${BASE}l2/r${key.replace("_", "_c")}.webp`;
      tileCache.set(key, image);
    }
    return tileCache.get(key);
  }

  function drawBasemap() {
    const scale = size * camera.z;
    if (overview.complete && overview.naturalWidth) {
      const [x, y] = screen(0, 0);
      context.drawImage(overview, x, y, scale, scale);
    }
    if (scale / 16 > 150) {
      const [wx0, wy0] = toWorldPoint(0, 0);
      const [wx1, wy1] = toWorldPoint(size, size);
      for (let r = Math.max(0, Math.floor(wy0 * 16)); r <= Math.min(15, Math.floor(wy1 * 16)); r += 1) {
        for (let c = Math.max(0, Math.floor(wx0 * 16)); c <= Math.min(15, Math.floor(wx1 * 16)); c += 1) {
          const image = tileImage(r, c);
          if (image.complete && image.naturalWidth) {
            const [x, y, w, h] = rectPath(l2Rect([r, c]));
            context.drawImage(image, x, y, w + 0.5, h + 0.5);
          }
        }
      }
    }
    context.fillStyle = "rgba(8, 16, 13, 0.32)";
    context.fillRect(0, 0, size, size);
  }

  function shade(rects, color, alphas) {
    rects.forEach((rect, index) => {
      const [x, y, w, h] = rectPath(rect);
      context.globalAlpha = alphas[index];
      context.fillStyle = color;
      context.fillRect(x, y, w, h);
    });
    context.globalAlpha = 1;
  }

  function outline(rects, color, width) {
    context.lineWidth = width;
    context.strokeStyle = color;
    rects.forEach((rect) => {
      const [x, y, w, h] = rectPath(rect);
      context.strokeRect(x + width / 2, y + width / 2, w - width, h - width);
    });
  }

  /* Rank tags, 1 to 4, at the top-left corner of each rect. */
  function tags(rects, color) {
    context.font = "700 12px Inter, system-ui, sans-serif";
    context.textAlign = "center";
    context.textBaseline = "middle";
    rects.forEach((rect, index) => {
      const [x, y] = rectPath(rect);
      context.fillStyle = color;
      context.fillRect(x, y, 18, 18);
      context.fillStyle = "#0d1714";
      context.fillText(String(index + 1), x + 9, y + 9.5);
    });
  }

  function mask(rects) {
    context.save();
    context.beginPath();
    context.rect(0, 0, size, size);
    rects.forEach((rect) => {
      const [x, y, w, h] = rectPath(rect);
      context.rect(x, y, w, h);
    });
    context.fillStyle = "rgba(8, 16, 13, 0.55)";
    context.fill("evenodd");
    context.restore();
  }

  /* Opacity from cosine similarity: the power keeps weak matches near clear. */
  const intensity = (values, power, floor = 0) => {
    const max = Math.max(...values);
    const min = Math.min(...values);
    return values.map((value) => floor + (0.72 - floor) * ((value - min) / (max - min || 1)) ** power);
  };

  function drawOverlay() {
    const trace = view.trace;
    if (!trace || view.stage === "idle" || view.stage === "encode") return;
    const { meta } = data;
    const best = l3Rect(meta.L3[trace.l3.best.index]);

    if (view.stage === "l1") {
      shade(meta.L1.map(l2Rect), COLORS.l1, intensity(trace.l1.sim, 2));
      const kept = trace.l1.kept.map((index) => meta.L1[index]);
      outline(kept.slice(1).map(windowRect), "rgba(245, 40, 29, 0.8)", 1.5);
      outline([windowRect(kept[0])], COLORS.l1, 2.5);
      tags(kept.map(l2Rect), COLORS.l1);
      return;
    }
    if (view.stage === "l2") {
      const candidates = trace.l2.candidates;
      const cells = candidates.map((entry) => l2Rect(meta.L2[entry.index]));
      const kept = trace.l2.kept.map((entry) => l2Rect(meta.L2[entry.index]));
      mask(cells);
      shade(cells, COLORS.l2, intensity(candidates.map((entry) => entry.sim), 2, 0.05));
      outline(cells, "rgba(255, 255, 255, 0.16)", 1);
      outline(kept, COLORS.l2, 2.5);
      tags(kept, COLORS.l2);
      return;
    }
    if (view.stage === "l3") {
      const candidates = trace.l3.candidates;
      const cells = candidates.map((entry) => l3Rect(meta.L3[entry.index]));
      const kept = trace.l2.kept.map((entry) => l2Rect(meta.L2[entry.index]));
      const top = trace.l3.ranked.slice(0, 4).map((entry) => l3Rect(meta.L3[entry.index]));
      mask(kept);
      shade(cells, COLORS.l3, intensity(candidates.map((entry) => entry.sim), 2, 0.05));
      outline(kept, "rgba(33, 193, 91, 0.85)", 1.5);
      outline(top.slice(1), "rgba(0, 175, 239, 0.85)", 1.5);
      outline([best], COLORS.l3, 3);
      tags(top, COLORS.l3);
      return;
    }
    if (view.stage === "result") {
      mask([best]);
      outline([best], COLORS.hit, 3);
    }
  }

  function drawPoints() {
    if (!data) return;
    const active = view.stage !== "idle" && view.stage !== "encode";
    const radius = Math.min(1 + camera.z * 0.25, 3);
    context.fillStyle = active ? "rgba(255, 255, 255, 0.12)" : "rgba(255, 255, 255, 0.3)";
    data.points.forEach(([wx, wy]) => {
      const [x, y] = screen(wx, wy);
      if (x < -4 || y < -4 || x > size + 4 || y > size + 4) return;
      context.fillRect(x - radius / 2, y - radius / 2, radius, radius);
    });

    const base = Math.min(Math.max(size / 250, 1.6), 2.6);
    const dotRadius = Math.min(base + camera.z * 0.2, 4.5);
    context.lineWidth = 1;
    data.queries.forEach((query, index) => {
      if (index === view.selected) return;
      const [x, y] = screen(...query.world);
      if (x < -6 || y < -6 || x > size + 6 || y > size + 6) return;
      context.globalAlpha = active ? 0.28 : 1;
      context.beginPath();
      context.arc(x, y, index === view.hover ? dotRadius + 2 : dotRadius, 0, Math.PI * 2);
      context.fillStyle = "#f8faf7";
      context.fill();
      context.strokeStyle = "rgba(13, 23, 20, 0.85)";
      context.stroke();
    });
    context.globalAlpha = 1;

    if (view.selected >= 0) {
      const [x, y] = screen(...data.queries[view.selected].world);
      context.beginPath();
      context.arc(x, y, 9, 0, Math.PI * 2);
      context.lineWidth = 3;
      context.strokeStyle = COLORS.hit;
      context.stroke();
      context.beginPath();
      context.arc(x, y, 4, 0, Math.PI * 2);
      context.fillStyle = "#ffffff";
      context.fill();
    }
  }

  function draw() {
    frame = 0;
    if (!size) return;
    if (flight) stepFlight();
    const touch = camera.z > 1.01 ? "none" : "pan-y";
    if (canvas.style.touchAction !== touch) canvas.style.touchAction = touch;
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.fillStyle = "#0d1714";
    context.fillRect(0, 0, size, size);
    drawBasemap();
    if (data) {
      drawOverlay();
      drawPoints();
    }
    if (flight) requestDraw();
  }

  /* ---------- Camera motion ---------- */

  function flyTo(target, duration = 900) {
    const end = clampCamera(target);
    if (reducedMotion.matches || duration === 0) {
      Object.assign(camera, end);
      flight = null;
      requestDraw();
      return;
    }
    flight = { start: { ...camera }, end, t0: performance.now(), duration };
    requestDraw();
  }

  function stepFlight() {
    const t = Math.min((performance.now() - flight.t0) / flight.duration, 1);
    const e = t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2;
    const { start, end } = flight;
    const z = Math.exp(Math.log(start.z) + (Math.log(end.z) - Math.log(start.z)) * e);
    camera.x = start.x + (end.x - start.x) * e;
    camera.y = start.y + (end.y - start.y) * e;
    camera.z = z;
    if (t >= 1) flight = null;
  }

  function zoomAt(factor, sx = size / 2, sy = size / 2) {
    flight = null;
    const [wx, wy] = toWorldPoint(sx, sy);
    const z = Math.min(Math.max(camera.z * factor, 1), 24);
    const scale = size * z;
    Object.assign(camera, clampCamera({ x: wx - (sx - size / 2) / scale, y: wy - (sy - size / 2) / scale, z }));
    requestDraw();
  }

  /* ---------- Panel ---------- */

  const format = (value, digits = 3) => value.toFixed(digits);
  const percent = (value) => `${(value * 100).toFixed(value >= 0.1 ? 1 : 2)}%`;

  function setStage(name) {
    view.stage = name;
    const trace = view.trace;
    const labels = {
      l1: "L1 · 256 windows",
      l2: trace && `L2 · ${trace.l2.candidates.length} candidates`,
      l3: trace && `L3 · ${trace.l3.candidates.length} candidates`,
      result: "Top-1 L3 tile",
    };
    badge.textContent = labels[name] || "";
    badge.hidden = !labels[name];
    badge.dataset.level = name;
    steps.forEach((step) => step.classList.toggle("is-current", step.dataset.step === name));
    requestDraw();
  }

  function cameraFor(name) {
    const trace = view.trace;
    const { meta } = data;
    if (!trace || name === "encode" || name === "l1") return { x: 0.5, y: 0.5, z: 1 };
    if (name === "l2") return fit(union(trace.l2.candidates.map((entry) => l2Rect(meta.L2[entry.index]))), 0.06);
    if (name === "l3") return fit(union(trace.l2.kept.map((entry) => l2Rect(meta.L2[entry.index]))), 0.1);
    return fit(l3Rect(meta.L3[trace.l3.best.index]), 1.2);
  }

  function rows(entries) {
    return `<table class="demo-table"><thead><tr><th scope="col">Rank</th><th scope="col">Cosine</th><th scope="col">${entries.label}</th></tr></thead><tbody>${entries.items
      .map((item, index) => `<tr${item.mark ? ' class="is-mark"' : ""}><th scope="row">${index + 1}</th><td>${format(item.sim)}</td><td>${percent(item.p)}</td></tr>`)
      .join("")}</tbody></table>`;
  }

  function bodyFor(name) {
    const trace = view.trace;
    const index = view.selected;
    const { meta, router } = data;
    if (name === "encode") {
      const probs = router.probs[index];
      const chosen = router.top2[index];
      const mix = chosen.map((expert) => probs[expert] / (probs[chosen[0]] + probs[chosen[1]]));
      return `
        <p>The panorama passes through the GeoMoE encoder once. In block 11 the router reads the CLS token and sends the view to two of five experts.</p>
        <ul class="demo-experts">${probs
          .map(
            (p, expert) => `<li class="${chosen.includes(expert) ? "is-on" : ""}"><span>Expert ${expert + 1}</span><span class="demo-bar"><i style="width:${(p * 100).toFixed(1)}%"></i></span><span class="demo-num">${format(p, 2)}</span></li>`,
          )
          .join("")}</ul>
        <p class="demo-small">Selected: expert ${chosen[0] + 1} and expert ${chosen[1] + 1}, mixed ${format(mix[0], 2)} : ${format(mix[1], 2)}. The output is one 768-d descriptor:</p>
        <canvas class="demo-barcode" width="768" height="24" aria-label="The 768 values of this view's descriptor"></canvas>`;
    }
    if (name === "l1") {
      const kept = trace.l1.kept.map((window) => ({ sim: trace.l1.sim[window], p: Math.exp(trace.l1.logp[window]) }));
      return `<p>Cosine similarity against all 256 L1 windows of Seattle, turned into probabilities (temperature 0.07). The beam keeps the best four.</p>${rows({ label: "Probability", items: kept })}`;
    }
    if (name === "l2") {
      const items = trace.l2.kept.map((entry) => ({ sim: entry.sim, p: Math.exp(entry.path) }));
      return `<p>The four windows open into ${trace.l2.candidates.length} L2 tiles. A path's score adds the window's log-probability to the tile's local one; four paths survive.</p>${rows({ label: "Path prob.", items })}`;
    }
    if (name === "l3") {
      const items = trace.l3.ranked.slice(0, 4).map((entry, rank) => ({ sim: entry.sim, p: Math.exp(entry.path), mark: rank === 0 }));
      return `<p>The four tiles open into ${trace.l3.candidates.length} L3 tiles. The highest-scoring path is returned.</p>${rows({ label: "Path prob.", items })}`;
    }
    if (name === "result") {
      const query = meta.queries[index];
      const tile = meta.L3[trace.l3.best.index];
      const [lat, lon] = l3Center(tile);
      const distance = haversine(query.lat, query.lon, lat, lon);
      return `
        <div class="demo-match">
          <figure><img src="${BASE}pano/${query.pano}.webp" alt="" width="640" height="320"><figcaption>Query</figcaption></figure>
          <figure><canvas class="demo-crop" width="320" height="320" aria-label="Predicted satellite tile"></canvas><figcaption>Top-1 L3 tile</figcaption></figure>
        </div>
        <p><strong>The top-1 tile is the ground truth.</strong> The panorama was taken ${Math.round(distance)} m from the tile's centre.</p>
        <p class="demo-small">This search compared ${trace.compared.toLocaleString("en-US")} descriptors (${meta.L1.length} + ${trace.l2.candidates.length} + ${trace.l3.candidates.length}). An exhaustive scan of Seattle's L3 gallery compares ${meta.L3.length.toLocaleString("en-US")}.</p>`;
    }
    return "";
  }

  function summaryFor(name) {
    const trace = view.trace;
    const index = view.selected;
    if (name === "encode") {
      const chosen = data.router.top2[index];
      return `Experts ${chosen[0] + 1} + ${chosen[1] + 1}`;
    }
    if (name === "l1") return `256 scored, 4 kept`;
    if (name === "l2") return `${trace.l2.candidates.length} scored, 4 kept`;
    if (name === "l3") return `${trace.l3.candidates.length} scored, top-1`;
    if (name === "result") return "Ground truth";
    return "";
  }

  function paintBarcode(container) {
    const target = container.querySelector(".demo-barcode");
    if (!target) return;
    const graphics = target.getContext("2d");
    const row = data.base.Q + view.selected;
    const values = data.vec.subarray(row * DIM, row * DIM + DIM);
    let max = 1;
    values.forEach((value) => {
      max = Math.max(max, Math.abs(value));
    });
    values.forEach((value, k) => {
      const t = Math.abs(value) / max;
      graphics.fillStyle = value >= 0 ? `rgba(189, 67, 44, ${0.1 + 0.9 * t})` : `rgba(20, 123, 114, ${0.1 + 0.9 * t})`;
      graphics.fillRect(k, 0, 1, 24);
    });
  }

  function paintCrop(container) {
    const target = container.querySelector(".demo-crop");
    if (!target) return;
    const [r, c] = data.meta.L3[view.trace.l3.best.index];
    const image = tileImage(Math.floor(r / 4), Math.floor(c / 4));
    const paint = () => {
      const graphics = target.getContext("2d");
      const cell = image.naturalWidth / 4;
      graphics.drawImage(image, (c % 4) * cell, (r % 4) * cell, cell, cell, 0, 0, 320, 320);
    };
    if (image.complete && image.naturalWidth) paint();
    else image.addEventListener("load", paint, { once: true });
  }

  function reveal(name) {
    const step = steps.find((item) => item.dataset.step === name);
    const body = step.querySelector("[data-step-body]");
    body.innerHTML = bodyFor(name);
    body.hidden = false;
    step.querySelector("[data-step-sum]").textContent = summaryFor(name);
    step.classList.add("is-done");
    step.querySelector("[data-step-head]").disabled = false;
    steps.forEach((item) => {
      const open = item === step;
      if (!open) item.querySelector("[data-step-body]").hidden = true;
      item.querySelector("[data-step-head]").setAttribute("aria-expanded", String(open));
    });
    paintBarcode(body);
    paintCrop(body);
  }

  function resetSteps() {
    steps.forEach((step) => {
      step.classList.remove("is-done", "is-current");
      step.querySelector("[data-step-body]").hidden = true;
      step.querySelector("[data-step-body]").innerHTML = "";
      step.querySelector("[data-step-sum]").textContent = "";
      step.querySelector("[data-step-head]").disabled = true;
      step.querySelector("[data-step-head]").setAttribute("aria-expanded", "false");
    });
  }

  const wait = (ms) => new Promise((resolve) => window.setTimeout(resolve, reducedMotion.matches ? Math.min(ms, 250) : ms));

  async function run() {
    if (view.selected < 0) return;
    const token = ++runToken;
    runButton.disabled = true;
    view.trace = search(view.selected);
    resetSteps();
    const order = [
      ["encode", 1300],
      ["l1", 1700],
      ["l2", 1700],
      ["l3", 1700],
      ["result", 0],
    ];
    for (const [name, pause] of order) {
      if (token !== runToken) return;
      setStage(name);
      reveal(name);
      flyTo(cameraFor(name));
      if (pause) await wait(pause);
    }
    if (token === runToken) {
      runButton.disabled = false;
      runButton.textContent = "Run again";
    }
  }

  function select(index, { fly = false } = {}) {
    runToken += 1;
    view.selected = index;
    view.trace = null;
    resetSteps();
    setStage("idle");
    const query = data.queries[index];
    pano.src = `${BASE}pano/${query.pano}.webp`;
    coords.textContent = `${query.lat.toFixed(4)} N  ${Math.abs(query.lon).toFixed(4)} W`;
    runButton.disabled = false;
    runButton.textContent = "Localize this view";
    loading.hidden = true;
    queryView.hidden = false;
    if (fly) flyTo({ x: 0.5, y: 0.5, z: 1 }, 600);
    requestDraw();
  }

  function randomQuery() {
    let index = view.selected;
    while (index === view.selected) index = Math.floor(Math.random() * data.queries.length);
    return index;
  }

  /* ---------- Map input ---------- */

  function nearest(sx, sy, radius = 12) {
    let best = -1;
    let bestDistance = radius * radius;
    data.queries.forEach((query, index) => {
      const [x, y] = screen(...query.world);
      const distance = (x - sx) ** 2 + (y - sy) ** 2;
      if (distance < bestDistance) {
        best = index;
        bestDistance = distance;
      }
    });
    return best;
  }

  function setHover(index) {
    if (index === view.hover) return;
    view.hover = index;
    canvas.style.cursor = index >= 0 ? "pointer" : camera.z > 1.01 ? "grab" : "default";
    if (index >= 0 && index !== view.selected) {
      const [x, y] = screen(...data.queries[index].world);
      hoverImage.src = `${BASE}pano/${data.queries[index].pano}.webp`;
      hover.style.left = `${Math.min(Math.max(x, 100), size - 100)}px`;
      hover.style.top = `${y}px`;
      hover.classList.toggle("is-below", y < 120);
      hover.hidden = false;
    } else hover.hidden = true;
    requestDraw();
  }

  let drag = null;
  canvas.addEventListener("pointerdown", (event) => {
    if (!data) return;
    drag = { id: event.pointerId, x: event.offsetX, y: event.offsetY, moved: false, camera: { ...camera } };
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!data) return;
    if (drag && drag.id === event.pointerId) {
      const dx = event.offsetX - drag.x;
      const dy = event.offsetY - drag.y;
      if (!drag.moved && dx * dx + dy * dy > 16 && camera.z > 1.01) {
        drag.moved = true;
        canvas.setPointerCapture(event.pointerId);
      }
      if (drag.moved) {
        flight = null;
        const scale = size * camera.z;
        Object.assign(camera, clampCamera({ x: drag.camera.x - dx / scale, y: drag.camera.y - dy / scale, z: camera.z }));
        requestDraw();
      }
      return;
    }
    if (event.pointerType === "mouse") setHover(nearest(event.offsetX, event.offsetY));
  });
  canvas.addEventListener("pointerleave", () => setHover(-1));
  canvas.addEventListener("pointerup", (event) => {
    if (!data || !drag || drag.id !== event.pointerId) return;
    const moved = drag.moved;
    drag = null;
    if (moved) return;
    const hit = nearest(event.offsetX, event.offsetY, event.pointerType === "mouse" ? 12 : 20);
    if (hit >= 0) {
      setHover(-1);
      select(hit);
    }
  });
  canvas.addEventListener("pointercancel", () => {
    drag = null;
  });
  canvas.addEventListener("dblclick", (event) => zoomAt(2, event.offsetX, event.offsetY));
  canvas.addEventListener(
    "wheel",
    (event) => {
      if (!data) return;
      if (!event.ctrlKey && !event.metaKey) {
        hint.classList.add("is-flash");
        window.clearTimeout(hint.timer);
        hint.timer = window.setTimeout(() => hint.classList.remove("is-flash"), 1200);
        return;
      }
      event.preventDefault();
      zoomAt(Math.exp(-event.deltaY * 0.0025), event.offsetX, event.offsetY);
    },
    { passive: false },
  );

  zoomButtons.forEach((button) => {
    button.addEventListener("click", () => {
      if (!data) return;
      const mode = button.dataset.demoZoom;
      if (mode === "reset") flyTo({ x: 0.5, y: 0.5, z: 1 }, 500);
      else zoomAt(mode === "in" ? 2 : 0.5);
    });
  });
  randomButtons.forEach((button) => button.addEventListener("click", () => data && select(randomQuery(), { fly: true })));
  runButton.addEventListener("click", run);

  steps.forEach((step) => {
    step.querySelector("[data-step-head]").addEventListener("click", () => {
      if (!view.trace) return;
      const name = step.dataset.step;
      runToken += 1;
      runButton.disabled = false;
      setStage(name);
      reveal(name);
      flyTo(cameraFor(name), 700);
    });
  });

  /* ---------- Start ---------- */

  if ("ResizeObserver" in window) new ResizeObserver(resize).observe(canvas);
  else window.addEventListener("resize", resize);
  resize();

  let started = false;
  const start = () => {
    if (started) return;
    started = true;
    overview.onload = requestDraw;
    overview.src = `${BASE}overview.webp`;
    load()
      .then(() => {
        root.querySelector("[data-demo-total]").textContent = data.points.length.toLocaleString("en-US");
        select(Math.floor(Math.random() * data.queries.length));
      })
      .catch((error) => {
        console.error(error);
        loading.textContent = "The demo data could not be loaded. Please reload the page.";
      });
  };
  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          observer.disconnect();
          start();
        }
      },
      { rootMargin: "600px 0px" },
    );
    observer.observe(root);
  } else start();
})();
