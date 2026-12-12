const menuButton = document.querySelector(".menu-button");
const navigation = document.querySelector(".nav-links");

if (menuButton && navigation) {
  menuButton.addEventListener("click", () => {
    const isOpen = menuButton.getAttribute("aria-expanded") === "true";
    menuButton.setAttribute("aria-expanded", String(!isOpen));
    menuButton.setAttribute("aria-label", isOpen ? "Open navigation" : "Close navigation");
    navigation.dataset.open = String(!isOpen);
  });

  navigation.querySelectorAll("a").forEach((link) => {
    link.addEventListener("click", () => {
      menuButton.setAttribute("aria-expanded", "false");
      menuButton.setAttribute("aria-label", "Open navigation");
      navigation.dataset.open = "false";
    });
  });
}

const copyButton = document.querySelector("[data-copy-bibtex]");
const bibtex = document.querySelector("#bibtex code");

async function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) {
    try {
      await navigator.clipboard.writeText(text);
      return;
    } catch {
      // Fall through for browsers that expose Clipboard API without permission.
    }
  }

  const textArea = document.createElement("textarea");
  textArea.value = text;
  textArea.style.position = "fixed";
  textArea.style.opacity = "0";
  document.body.appendChild(textArea);
  textArea.focus();
  textArea.select();
  const copied = document.execCommand("copy");
  textArea.remove();

  if (!copied) {
    throw new Error("Copy command was rejected");
  }
}

if (copyButton && bibtex) {
  copyButton.addEventListener("click", async () => {
    const originalLabel = copyButton.textContent;

    try {
      await copyText(bibtex.textContent.trim());
      copyButton.textContent = "Copied";
    } catch {
      copyButton.textContent = "Copy failed";
    }

    window.setTimeout(() => {
      copyButton.textContent = originalLabel;
    }, 1800);
  });
}

const mapZoom = document.querySelector("[data-map-zoom]");

if (mapZoom) {
  const layers = [...mapZoom.querySelectorAll("[data-map-layer]")];
  const labels = [...mapZoom.querySelectorAll("[data-map-label]")];
  const jumpButtons = [...mapZoom.querySelectorAll("[data-map-jump]")];
  const progressBar = mapZoom.querySelector("[data-map-progress]");
  const target = mapZoom.querySelector(".geo-target");
  const horizontalAxis = mapZoom.querySelector(".geo-axis-x");
  const verticalAxis = mapZoom.querySelector(".geo-axis-y");
  const stageName = mapZoom.querySelector("[data-map-stage]");
  const stageResolution = mapZoom.querySelector("[data-map-resolution]");
  const mapViewport = mapZoom.querySelector(".geo-sticky");
  const mapCanvas = mapZoom.querySelector("[data-map-canvas]");
  const mapContext = mapCanvas?.getContext("2d", { alpha: false });
  const stages = [
    { name: "City-scale gallery", resolution: "49,152 px source" },
    { name: "Regional candidate", resolution: "12,288 px window" },
    { name: "District candidate", resolution: "4,096 px window" },
    { name: "Local candidate", resolution: "2 x 2 L3 tiles" },
  ];
  const baseZooms = layers.map((layer) => Number(layer.dataset.baseZoom));
  const baseLogZooms = baseZooms.map((zoom) => Math.log2(zoom));
  const maxLogZoom = 6;
  const transitionWidth = 0.46;
  const layerReady = new Array(layers.length).fill(false);
  const layerSources = new Array(layers.length).fill(null);
  let frameRequested = false;
  let lastRenderSignature = "";
  let renderedStageIndex = -1;

  function clamp(value, minimum = 0, maximum = 1) {
    return Math.min(maximum, Math.max(minimum, value));
  }

  function smoothstep(start, end, value) {
    const amount = clamp((value - start) / (end - start));
    return amount * amount * (3 - 2 * amount);
  }

  const warmCanvas = document.createElement("canvas");
  warmCanvas.width = 1;
  warmCanvas.height = 1;
  const warmContext = warmCanvas.getContext("2d");

  async function prepareLayer(layer, index) {
    if (layerReady[index] || !layer.naturalWidth) return;

    if (typeof layer.decode === "function") {
      try {
        await layer.decode();
      } catch {
        // A loaded image remains usable if explicit decoding is interrupted.
      }
    }

    let source = layer;
    if ("createImageBitmap" in window) {
      try {
        source = await createImageBitmap(layer);
      } catch {
        source = layer;
      }
    }

    layerSources[index] = source;
    if (warmContext) {
      warmContext.clearRect(0, 0, 1, 1);
      warmContext.drawImage(source, 0, 0, 1, 1);
    }
    layerReady[index] = true;
    lastRenderSignature = "";
    requestMapFrame();
  }

  function sizeCanvas(width, height) {
    if (!mapCanvas || !mapContext) return;
    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    const outputWidth = Math.round(width * pixelRatio);
    const outputHeight = Math.round(height * pixelRatio);

    if (mapCanvas.width !== outputWidth || mapCanvas.height !== outputHeight) {
      mapCanvas.width = outputWidth;
      mapCanvas.height = outputHeight;
      mapCanvas.style.width = `${width}px`;
      mapCanvas.style.height = `${height}px`;
    }

    mapContext.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    mapContext.imageSmoothingEnabled = true;
    mapContext.imageSmoothingQuality = "high";
  }

  function drawVisibleMap({
    globalZoom,
    opacities,
    renderedSize,
    targetX,
    targetY,
    viewportWidth,
    viewportHeight,
  }) {
    if (!mapCanvas || !mapContext) return;
    const visibleLayers = opacities
      .map((opacity, index) => ({ index, opacity }))
      .filter(({ opacity, index }) => opacity > 0.001 && layerReady[index]);

    if (!visibleLayers.length) return;

    sizeCanvas(viewportWidth, viewportHeight);
    mapContext.globalAlpha = 1;
    mapContext.fillStyle = "#07110f";
    mapContext.fillRect(0, 0, viewportWidth, viewportHeight);

    visibleLayers.forEach(({ index, opacity }, visibleLayerIndex) => {
      const layer = layers[index];
      const source = layerSources[index] || layer;
      const sourceNaturalWidth = source.width || layer.naturalWidth;
      const sourceNaturalHeight = source.height || layer.naturalHeight;
      const scale = globalZoom / baseZooms[index];
      const drawSize = renderedSize * scale;
      const focusX = Number(layer.dataset.focusX);
      const focusY = Number(layer.dataset.focusY);
      const drawLeft = targetX - drawSize * focusX;
      const drawTop = targetY - drawSize * focusY;
      const destinationLeft = Math.max(0, drawLeft);
      const destinationTop = Math.max(0, drawTop);
      const destinationRight = Math.min(viewportWidth, drawLeft + drawSize);
      const destinationBottom = Math.min(viewportHeight, drawTop + drawSize);
      const destinationWidth = destinationRight - destinationLeft;
      const destinationHeight = destinationBottom - destinationTop;

      if (destinationWidth <= 0 || destinationHeight <= 0) return;

      const sourceX = (destinationLeft - drawLeft) / drawSize * sourceNaturalWidth;
      const sourceY = (destinationTop - drawTop) / drawSize * sourceNaturalHeight;
      const sourceWidth = destinationWidth / drawSize * sourceNaturalWidth;
      const sourceHeight = destinationHeight / drawSize * sourceNaturalHeight;

      mapContext.globalAlpha = visibleLayerIndex === 0 ? 1 : opacity;
      mapContext.drawImage(
        source,
        sourceX,
        sourceY,
        sourceWidth,
        sourceHeight,
        destinationLeft,
        destinationTop,
        destinationWidth,
        destinationHeight,
      );
    });

    mapContext.globalAlpha = 1;
    mapCanvas.classList.add("is-ready");
  }

  layers.forEach((layer, index) => {
    if (layer.complete && layer.naturalWidth) {
      prepareLayer(layer, index);
    } else {
      layer.addEventListener("load", () => prepareLayer(layer, index), { once: true });
    }
  });

  function renderMapZoom() {
    const bounds = mapZoom.getBoundingClientRect();
    const scrollDistance = Math.max(1, mapZoom.offsetHeight - window.innerHeight);
    const progress = clamp(-bounds.top / scrollDistance);
    const logZoom = progress * maxLogZoom;
    const globalZoom = 2 ** logZoom;
    const compactViewport = window.innerWidth <= 780;
    const viewportWidth = mapViewport.clientWidth;
    const viewportHeight = mapViewport.clientHeight;
    const renderSignature = [
      progress.toFixed(6),
      viewportWidth,
      viewportHeight,
      Math.min(window.devicePixelRatio || 1, 2),
      layerReady.map(Number).join(""),
    ].join(":");

    if (renderSignature === lastRenderSignature) {
      frameRequested = false;
      return;
    }
    lastRenderSignature = renderSignature;

    const renderedSize = Math.max(viewportWidth, viewportHeight);
    const renderedLeft = (viewportWidth - renderedSize) / 2;
    const renderedTop = (viewportHeight - renderedSize) / 2;
    const panProgress = smoothstep(0.03, 0.36, progress);
    const naturalTargetX = renderedLeft + renderedSize * Number(layers[0].dataset.focusX);
    const naturalTargetY = renderedTop + renderedSize * Number(layers[0].dataset.focusY);
    const initialTargetX = compactViewport
      ? Math.max(viewportWidth * 0.08, naturalTargetX)
      : naturalTargetX;
    const initialTargetY = clamp(naturalTargetY, viewportHeight * 0.08, viewportHeight * 0.92);
    const targetX = initialTargetX + (viewportWidth / 2 - initialTargetX) * panProgress;
    const targetY = initialTargetY + (viewportHeight / 2 - initialTargetY) * panProgress;
    const idealOpacities = new Array(layers.length).fill(0);
    const opacities = new Array(layers.length).fill(0);
    let activeIndex = 0;

    for (let index = 1; index < baseLogZooms.length; index += 1) {
      if (logZoom >= baseLogZooms[index]) activeIndex = index;
    }

    const nextIndex = activeIndex + 1;
    if (nextIndex < layers.length) {
      const transitionEnd = baseLogZooms[nextIndex];
      const transitionStart = transitionEnd - transitionWidth;
      const blend = smoothstep(transitionStart, transitionEnd, logZoom);
      idealOpacities[activeIndex] = 1 - blend;
      idealOpacities[nextIndex] = blend;
    } else {
      idealOpacities[activeIndex] = 1;
    }

    const readyOpacity = idealOpacities.reduce(
      (total, opacity, index) => total + (layerReady[index] ? opacity : 0),
      0,
    );

    if (readyOpacity > 0.001) {
      idealOpacities.forEach((opacity, index) => {
        if (layerReady[index]) opacities[index] = opacity / readyOpacity;
      });
    } else {
      let fallbackIndex = activeIndex;
      while (fallbackIndex >= 0 && !layerReady[fallbackIndex]) fallbackIndex -= 1;
      if (fallbackIndex < 0) fallbackIndex = layerReady.findIndex(Boolean);
      if (fallbackIndex >= 0) opacities[fallbackIndex] = 1;
    }

    const visibleIndex = opacities.reduce(
      (bestIndex, opacity, index) => opacity > opacities[bestIndex] ? index : bestIndex,
      0,
    );

    drawVisibleMap({
      globalZoom,
      opacities,
      renderedSize,
      targetX,
      targetY,
      viewportWidth,
      viewportHeight,
    });

    if (visibleIndex !== renderedStageIndex) {
      labels.forEach((label, index) => {
        label.classList.toggle("is-active", index === visibleIndex);
        const button = label.querySelector("[data-map-jump]");
        if (button) {
          if (index === visibleIndex) button.setAttribute("aria-current", "step");
          else button.removeAttribute("aria-current");
        }
      });
      if (stageName) stageName.textContent = stages[visibleIndex].name;
      if (stageResolution) stageResolution.textContent = stages[visibleIndex].resolution;
      renderedStageIndex = visibleIndex;
    }

    if (progressBar) progressBar.style.transform = `scaleX(${progress})`;
    if (target) {
      target.style.left = `${targetX}px`;
      target.style.top = `${targetY}px`;
    }
    if (horizontalAxis) horizontalAxis.style.top = `${targetY}px`;
    if (verticalAxis) verticalAxis.style.left = `${targetX}px`;
    frameRequested = false;
  }

  function requestMapFrame() {
    if (frameRequested) return;
    frameRequested = true;
    window.requestAnimationFrame(renderMapZoom);
  }

  window.addEventListener("scroll", requestMapFrame, { passive: true });
  window.addEventListener("resize", requestMapFrame);

  jumpButtons.forEach((button) => {
    button.addEventListener("click", () => {
      const level = Number(button.dataset.mapLevel);
      if (!Number.isInteger(level) || level < 0 || level >= baseLogZooms.length) return;

      const sectionTop = window.scrollY + mapZoom.getBoundingClientRect().top;
      const scrollDistance = Math.max(mapZoom.offsetHeight - window.innerHeight, 1);
      const levelProgress = baseLogZooms[level] / maxLogZoom;
      const targetTop = sectionTop + levelProgress * scrollDistance;
      const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      window.scrollTo({ top: targetTop, behavior: reducedMotion ? "auto" : "smooth" });
    });
  });

  renderMapZoom();
}

/* Interactive modules */

const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const SVG_NS = "http://www.w3.org/2000/svg";

function svgElement(name, attributes = {}, parent) {
  const element = document.createElementNS(SVG_NS, name);
  Object.entries(attributes).forEach(([key, value]) => element.setAttribute(key, value));
  if (parent) parent.appendChild(element);
  return element;
}

function clampValue(value, minimum = 0, maximum = 1) {
  return Math.min(maximum, Math.max(minimum, value));
}

/* Method figure: isolate one stage of the pipeline */

const methodLayout = document.querySelector("[data-method]");

if (methodLayout) {
  const canvas = methodLayout.querySelector(".method-canvas");
  const stageButtons = [...methodLayout.querySelectorAll("[data-stage]")];
  let pinned = "";

  const show = (key) => {
    if (key) canvas.dataset.active = key;
    else delete canvas.dataset.active;
  };

  stageButtons.forEach((button) => {
    const key = button.dataset.stage;
    button.addEventListener("pointerenter", () => show(key));
    button.addEventListener("pointerleave", () => show(pinned));
    button.addEventListener("focus", () => show(key));
    button.addEventListener("blur", () => show(pinned));
    button.addEventListener("click", () => {
      pinned = pinned === key ? "" : key;
      stageButtons.forEach((other) => {
        other.setAttribute("aria-pressed", String(other.dataset.stage === pinned));
      });
      show(pinned || key);
    });
  });
}

/* Results: linked charts and tables */

const results = document.querySelector("[data-results]");

const efficiencyData = [
  { key: "geomoe", label: "GeoMoE-B", dmc: 0.885, r1: 62.39, ours: true, dx: 10, dy: -8, anchor: "start" },
  { key: "geomoe", label: "GeoMoE-G", dmc: 0.811, r1: 61.13, ours: true, dx: 10, dy: 16, anchor: "start" },
  { key: "saig", label: "SAIG-S", dmc: 6.291, r1: 36.69, dx: 0, dy: 20, anchor: "middle" },
  { key: "transgeo", label: "TransGeo", dmc: 16.384, r1: 39.6, dx: 10, dy: -6, anchor: "start" },
  { key: "sample4geo", label: "Sample4Geo", dmc: 16.777, r1: 52.14, dx: 10, dy: 4, anchor: "start" },
  { key: "singeo", label: "SinGeo", dmc: 16.777, r1: 59.27, dx: -10, dy: -8, anchor: "end", narrow: { dx: 0, dy: -12, anchor: "middle" } },
  { key: "epbev", label: "EP-BEV", dmc: 33.554, r1: 58.82, dx: 10, dy: 14, anchor: "start" },
  { key: "vimgeo", label: "VimGeo", dmc: 157.286, r1: 27.74, dx: 10, dy: 4, anchor: "start" },
  { key: "jzi", label: "Just Zoom In", dmc: 1789.49, r1: 35.13, dx: -10, dy: -10, anchor: "end" },
];

const resolutionLevels = ["L1", "L1.5", "L2", "L2.5", "L3", "L3.5"];
const resolutionData = [
  { key: "geomoe", label: "GeoMoE", ours: true, values: [79.22, 59.86, 79.2, 49.4, 63.01, 20.63] },
  { key: "mlj", label: "MLJ (Dense)", dashed: true, values: [48.11, 59.35, 71.43, 45.39, 51.67, 8.24] },
  { key: "singeo", label: "SinGeo", values: [1.61, 0.95, 1.89, 25.56, 59.27, 11.8] },
  { key: "epbev", label: "EP-BEV", values: [4.16, 2.83, 5.32, 26.4, 58.82, 18.61] },
  { key: "sample4geo", label: "Sample4Geo", values: [3.96, 2.8, 4.99, 23.99, 52.14, 10.0] },
  { key: "transgeo", label: "TransGeo", values: [8.47, 6.91, 7.37, 13.61, 39.6, 6.71] },
  { key: "saig", label: "SAIG-S", values: [3.31, 2.2, 3.38, 10.57, 36.69, 2.87] },
  { key: "vimgeo", label: "VimGeo", values: [7.7, 6.3, 7.3, 13.2, 27.74, 4.2] },
];

function addTooltip(container) {
  const tip = document.createElement("div");
  tip.className = "chart-tip";
  tip.hidden = true;
  container.appendChild(tip);
  return tip;
}

function placeTooltip(tip, container, svg, x, y, html) {
  const box = svg.getBoundingClientRect();
  const viewBox = svg.viewBox.baseVal;
  const left = (x - viewBox.x) / viewBox.width * box.width;
  const top = (y - viewBox.y) / viewBox.height * box.height;
  tip.innerHTML = html;
  tip.hidden = false;
  tip.style.left = `${clampValue(left, 70, box.width - 70)}px`;
  tip.style.top = `${top}px`;
}

function chartFrame(width) {
  const narrow = width < 480;
  return {
    narrow,
    height: Math.round(clampValue(width * 0.68, 270, 400)),
    left: narrow ? 42 : 52,
  };
}

function buildEfficiencyChart(container, onPick, width) {
  const frame = chartFrame(width);
  const height = frame.height;
  const margin = { top: 18, right: frame.narrow ? 14 : 24, bottom: 54, left: frame.left };
  const xDomain = [-1, 11];
  const yDomain = [25, 65];
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const xScale = (dmc) => margin.left + (Math.log2(dmc) - xDomain[0]) / (xDomain[1] - xDomain[0]) * plotWidth;
  const yScale = (value) => margin.top + (1 - (value - yDomain[0]) / (yDomain[1] - yDomain[0])) * plotHeight;

  const svg = svgElement("svg", {
    viewBox: `0 0 ${width} ${height}`,
    role: "img",
    "aria-label": "Scatter plot of VIGOR-M R@1 against descriptor-matching cost. GeoMoE reaches 62.39% at 0.885 MMAC per query; the closest exhaustive baselines need about 16.8 to 33.6 MMAC.",
  }, container);

  const axis = svgElement("g", { class: "axis" }, svg);
  [30, 40, 50, 60].forEach((value) => {
    svgElement("line", { x1: margin.left, x2: width - margin.right, y1: yScale(value), y2: yScale(value) }, axis);
    const label = svgElement("text", { class: "tick-label", x: margin.left - 8, y: yScale(value) + 4, "text-anchor": "end" }, axis);
    label.textContent = String(value);
  });
  (frame.narrow ? [0.5, 8, 128, 2048] : [0.5, 2, 8, 32, 128, 512, 2048]).forEach((value) => {
    const label = svgElement("text", { class: "tick-label", x: xScale(value), y: height - margin.bottom + 20, "text-anchor": "middle" }, axis);
    label.textContent = value < 1 ? "0.5" : value.toLocaleString("en-US");
  });
  svgElement("line", {
    class: "axis-base",
    x1: margin.left,
    x2: width - margin.right,
    y1: height - margin.bottom,
    y2: height - margin.bottom,
  }, axis);

  const xTitle = svgElement("text", { class: "axis-title", x: margin.left + plotWidth / 2, y: height - 10, "text-anchor": "middle" }, svg);
  xTitle.textContent = "DMC, MMAC per query (log scale)";
  const yTitle = svgElement("text", {
    class: "axis-title",
    x: -(margin.top + plotHeight / 2),
    y: 14,
    transform: "rotate(-90)",
    "text-anchor": "middle",
  }, svg);
  yTitle.textContent = "R@1 (%)";

  const tip = addTooltip(container);
  const groups = [];

  efficiencyData.forEach((point) => {
    const x = xScale(point.dmc);
    const y = yScale(point.r1);
    const group = svgElement("g", { class: `series${point.ours ? " is-ours" : ""}`, "data-key": point.key }, svg);
    svgElement("circle", { class: "mark", cx: x, cy: y, r: point.ours ? 6 : 5 }, group);
    const place = frame.narrow && point.narrow ? point.narrow : point;
    const label = svgElement("text", { class: "label", x: x + place.dx, y: y + place.dy, "text-anchor": place.anchor }, group);
    label.textContent = point.label;
    svgElement("circle", { cx: x, cy: y, r: 14, fill: "transparent" }, group);

    group.addEventListener("pointerenter", () => {
      placeTooltip(
        tip,
        container,
        svg,
        x,
        y,
        `${point.label}<br><span class="num">${point.r1.toFixed(2)}%</span> R@1 at <span class="num">${point.dmc}</span> MMAC`,
      );
    });
    group.addEventListener("pointerleave", () => {
      tip.hidden = true;
    });
    group.addEventListener("click", () => onPick(point.key));
    groups.push(group);
  });

  return {
    highlight(key) {
      groups.forEach((group) => group.classList.toggle("is-focus", group.dataset.key === key));
      return groups.some((group) => group.dataset.key === key);
    },
  };
}

function buildResolutionChart(container, onPick, width) {
  const frame = chartFrame(width);
  const height = frame.height;
  const margin = { top: 18, right: frame.narrow ? 78 : 100, bottom: 54, left: frame.left };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const step = plotWidth / resolutionLevels.length;
  const xScale = (index) => margin.left + step * (index + 0.5);
  const yScale = (value) => margin.top + (1 - value / 85) * plotHeight;

  const svg = svgElement("svg", {
    viewBox: `0 0 ${width} ${height}`,
    role: "img",
    "aria-label": "Line chart of R@1 on six VIGOR-M galleries. GeoMoE leads at every level, including the three half-step levels withheld from training.",
  }, container);

  const defs = svgElement("defs", {}, svg);
  const pattern = svgElement("pattern", { id: "hatch", width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, defs);
  svgElement("rect", { width: 6, height: 6, fill: "#f6f8f6" }, pattern);
  svgElement("line", { x1: 0, y1: 0, x2: 0, y2: 6, stroke: "#e0e7e2", "stroke-width": 2 }, pattern);

  resolutionLevels.forEach((level, index) => {
    const levelClass = { L1: "lvl-l1", L2: "lvl-l2", L3: "lvl-l3" }[level];
    if (!levelClass) return;
    svgElement("rect", {
      class: `level-mark ${levelClass}`,
      x: margin.left + step * index,
      y: margin.top,
      width: step,
      height: plotHeight,
    }, svg);
  });

  resolutionLevels.forEach((level, index) => {
    if (!level.includes(".5")) return;
    svgElement("rect", {
      class: "withheld",
      x: margin.left + step * index,
      y: margin.top,
      width: step,
      height: plotHeight,
    }, svg);
    if (frame.narrow) return;
    const withheldLabel = svgElement("text", {
      class: "withheld-label",
      x: xScale(index),
      y: margin.top + 14,
      "text-anchor": "middle",
    }, svg);
    withheldLabel.textContent = "withheld";
  });

  const axis = svgElement("g", { class: "axis" }, svg);
  [0, 20, 40, 60, 80].forEach((value) => {
    if (value > 0) {
      svgElement("line", { x1: margin.left, x2: width - margin.right, y1: yScale(value), y2: yScale(value) }, axis);
    }
    const label = svgElement("text", { class: "tick-label", x: margin.left - 8, y: yScale(value) + 4, "text-anchor": "end" }, axis);
    label.textContent = String(value);
  });
  resolutionLevels.forEach((level, index) => {
    const levelClass = { L1: " lvl-l1", L2: " lvl-l2", L3: " lvl-l3" }[level] || "";
    const label = svgElement("text", {
      class: `tick-label${levelClass}`,
      x: xScale(index),
      y: height - margin.bottom + 20,
      "text-anchor": "middle",
    }, axis);
    label.textContent = level;
  });
  svgElement("line", {
    class: "axis-base",
    x1: margin.left,
    x2: width - margin.right,
    y1: height - margin.bottom,
    y2: height - margin.bottom,
  }, axis);

  const xTitle = svgElement("text", { class: "axis-title", x: margin.left + plotWidth / 2, y: height - 10, "text-anchor": "middle" }, svg);
  xTitle.textContent = "Gallery level, coarse to fine";
  const yTitle = svgElement("text", {
    class: "axis-title",
    x: -(margin.top + plotHeight / 2),
    y: 14,
    transform: "rotate(-90)",
    "text-anchor": "middle",
  }, svg);
  yTitle.textContent = "R@1 (%)";

  const tip = addTooltip(container);
  const groups = [];

  [...resolutionData].reverse().forEach((series) => {
    const classes = ["series"];
    if (series.ours) classes.push("is-ours");
    if (series.dashed) classes.push("is-dashed");
    const group = svgElement("g", { class: classes.join(" "), "data-key": series.key }, svg);
    const points = series.values.map((value, index) => [xScale(index), yScale(value)]);
    svgElement("path", { class: "line", d: `M${points.map((point) => point.join(" ")).join(" L")}` }, group);
    svgElement("path", {
      d: `M${points.map((point) => point.join(" ")).join(" L")}`,
      fill: "none",
      stroke: "transparent",
      "stroke-width": 14,
    }, group);

    points.forEach(([x, y], index) => {
      svgElement("circle", { class: "mark", cx: x, cy: y, r: series.ours ? 4.5 : 3.5 }, group);
      if (frame.narrow) return;
      // Put the label below a dip so the lines into it never cross the number.
      const current = series.values[index];
      const previous = series.values[index - 1] ?? Infinity;
      const next = series.values[index + 1] ?? Infinity;
      const roomBelow = y + 19 <= height - margin.bottom - 4;
      const isDip = current < previous && current < next && roomBelow;
      const value = svgElement("text", {
        class: "value-label",
        x,
        y: isDip ? y + 19 : y - 10,
        "text-anchor": "middle",
      }, group);
      value.textContent = series.values[index].toFixed(2);
    });

    const last = points[points.length - 1];
    const label = svgElement("text", { class: "label", x: last[0] + 12, y: last[1] + 4, "text-anchor": "start" }, group);
    label.textContent = series.label;
    if (!series.ours && !series.dashed) label.style.visibility = "hidden";

    group.addEventListener("pointermove", (event) => {
      const box = svg.getBoundingClientRect();
      const localX = (event.clientX - box.left) / box.width * width;
      const index = clampValue(Math.round((localX - margin.left) / step - 0.5), 0, resolutionLevels.length - 1);
      placeTooltip(
        tip,
        container,
        svg,
        points[index][0],
        points[index][1],
        `${series.label}, ${resolutionLevels[index]}<br><span class="num">${series.values[index].toFixed(2)}%</span> R@1`,
      );
    });
    group.addEventListener("pointerleave", () => {
      tip.hidden = true;
    });
    group.addEventListener("click", () => onPick(series.key));
    groups.push({ group, label, pinned: Boolean(series.ours || series.dashed), baseY: last[1] + 4 });
  });

  const pinnedY = groups.filter(({ pinned }) => pinned).map(({ baseY }) => baseY);

  return {
    highlight(key) {
      groups.forEach(({ group, label, pinned, baseY }) => {
        const focused = group.dataset.key === key;
        group.classList.toggle("is-focus", focused);
        label.style.visibility = focused || pinned ? "visible" : "hidden";
        let y = baseY;
        if (focused && !pinned) {
          pinnedY.forEach((other) => {
            if (Math.abs(other - y) < 15) y = other + (y >= other ? 15 : -15);
          });
        }
        label.setAttribute("y", String(y));
        if (focused) group.parentNode.appendChild(group);
      });
      return groups.some(({ group }) => group.dataset.key === key);
    },
  };
}

function mountChart(container, build, onPick, nameOf) {
  let chart = null;
  let builtWidth = 0;
  let lastKey = null;
  const note = document.createElement("p");
  note.className = "absent-note";
  note.hidden = true;
  container.after(note);

  const apply = (key) => {
    const present = chart.highlight(key);
    container.classList.toggle("is-comparing", present && key !== "geomoe");
    note.hidden = present;
    if (!present) note.textContent = `${nameOf(key)} is not reported in this figure.`;
  };

  const render = () => {
    const width = Math.round(container.clientWidth);
    if (!width || Math.abs(width - builtWidth) < 24) return;
    builtWidth = width;
    container.replaceChildren();
    chart = build(container, onPick, clampValue(width, 300, 640));
    if (lastKey) apply(lastKey);
  };

  render();
  if ("ResizeObserver" in window) new ResizeObserver(render).observe(container);

  return {
    highlight(key) {
      lastKey = key;
      if (chart) apply(key);
    },
  };
}

if (results) {
  const pickerButtons = [...results.querySelectorAll("[data-method-key]")];
  const rows = [...results.querySelectorAll("tbody tr[data-method]")];
  const charts = [];

  const nameOf = (key) => {
    const button = pickerButtons.find((candidate) => candidate.dataset.methodKey === key);
    return button ? button.textContent.trim() : key;
  };

  const tableNotes = [...results.querySelectorAll(".table-panel")].map((panel) => {
    const note = document.createElement("p");
    note.className = "absent-note";
    note.hidden = true;
    panel.querySelector(".table-caption").after(note);
    return { panel, note };
  });

  const pick = (key) => {
    pickerButtons.forEach((button) => {
      button.setAttribute("aria-pressed", String(button.dataset.methodKey === key));
    });
    rows.forEach((row) => row.classList.toggle("is-focus", row.dataset.method === key));
    charts.forEach((chart) => chart.highlight(key));
    tableNotes.forEach(({ panel, note }) => {
      const methodRows = panel.querySelectorAll("tbody tr[data-method]");
      const present = [...methodRows].some((row) => row.dataset.method === key);
      note.hidden = present || key === "geomoe";
      if (!note.hidden) {
        note.textContent = methodRows.length
          ? `${nameOf(key)} is not reported in this table.`
          : `This ablation compares GeoMoE configurations only.`;
      }
    });
  };

  const efficiencyContainer = results.querySelector("[data-chart='efficiency']");
  const resolutionContainer = results.querySelector("[data-chart='resolution']");
  if (efficiencyContainer) charts.push(mountChart(efficiencyContainer, buildEfficiencyChart, pick, nameOf));
  if (resolutionContainer) charts.push(mountChart(resolutionContainer, buildResolutionChart, pick, nameOf));

  pickerButtons.forEach((button) => {
    button.addEventListener("click", () => pick(button.dataset.methodKey));
  });

  pick("geomoe");

  const tabs = [...results.querySelectorAll(".table-tabs [role='tab']")];
  const tabPanels = tabs.map((tab) => document.getElementById(tab.getAttribute("aria-controls")));

  const selectTab = (index, focus = false) => {
    tabs.forEach((tab, tabIndex) => {
      const selected = tabIndex === index;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
      tabPanels[tabIndex].hidden = !selected;
    });
    if (focus) tabs[index].focus();
  };

  const resolutionTable = document.getElementById("table-resolution");
  const setLevel = (level) => {
    [resolutionContainer, resolutionTable].forEach((element) => {
      if (!element) return;
      if (level) element.dataset.level = level;
      else delete element.dataset.level;
    });
  };

  document.addEventListener("geomoe:level", (event) => setLevel(event.detail.level));
  document.addEventListener("geomoe:show-level", (event) => {
    setLevel(event.detail.level);
    pick("geomoe");
    const tabIndex = tabs.findIndex((tab) => tab.id === "tab-resolution");
    if (tabIndex >= 0) selectTab(tabIndex);
    resolutionContainer.closest(".chart-figure").scrollIntoView({
      behavior: reducedMotion.matches ? "auto" : "smooth",
      block: "start",
    });
  });

  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => selectTab(index));
    tab.addEventListener("keydown", (event) => {
      const last = tabs.length - 1;
      const keys = {
        ArrowRight: index === last ? 0 : index + 1,
        ArrowLeft: index === 0 ? last : index - 1,
        Home: 0,
        End: last,
      };
      if (event.key in keys) {
        event.preventDefault();
        selectTab(keys[event.key], true);
      }
    });
  });
}

