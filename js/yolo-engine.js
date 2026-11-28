/**
 * YoloEngine - Lightweight, zero-dependency (beyond onnxruntime-web) YOLOv4-tiny
 * browser inference engine with multi-scale decoding and per-class NMS.
 *
 * Replaces deprecated onnxjs + TensorFlow.js (~1.5 MB + WebGL tensor leaks)
 * with ONNX Runtime Web (WASM SIMD / WebGL) and pure Float32Array post-processing.
 */
(function (global) {
  'use strict';

  const DEFAULT_INPUT_SIZE = 416;
  const DEFAULT_ORT_WASM_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/';

  // Standard YOLOv4-tiny anchors for 416x416 input
  // 13x13 head (stride 32): mask [3, 4, 5] -> [81,82], [135,169], [344,319]
  // 26x26 head (stride 16): mask [1, 2, 3] -> [23,27], [37,58], [81,82]
  const DEFAULT_ANCHORS_BY_GRID = {
    13: [[81, 82], [135, 169], [344, 319]],
    26: [[23, 27], [37, 58], [81, 82]],
  };

  const CLASS_COLORS = [
    '#ff3b30', '#ff9500', '#ffcc00', '#34c759', '#00c7be',
    '#30b0c7', '#007aff', '#5856d6', '#af52de', '#ff2d55',
    '#e67e22', '#2ecc71', '#1abc9c', '#3498db', '#9b59b6',
    '#e74c3c', '#f39c12', '#16a085', '#2980b9', '#d35400',
  ];

  function sigmoid(x) {
    return 1 / (1 + Math.exp(-x));
  }

  function clamp01(v) {
    return v < 0 ? 0 : v > 1 ? 1 : v;
  }

  function computeIoU(a, b) {
    const interX1 = a.x1 > b.x1 ? a.x1 : b.x1;
    const interY1 = a.y1 > b.y1 ? a.y1 : b.y1;
    const interX2 = a.x2 < b.x2 ? a.x2 : b.x2;
    const interY2 = a.y2 < b.y2 ? a.y2 : b.y2;

    const interW = interX2 - interX1;
    const interH = interY2 - interY1;
    if (interW <= 0 || interH <= 0) return 0;

    const interArea = interW * interH;
    const areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
    const areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
    const unionArea = areaA + areaB - interArea;
    return unionArea > 0 ? interArea / unionArea : 0;
  }

  function classAwareNMS(candidates, iouThreshold, maxDetections) {
    if (candidates.length === 0) return [];
    candidates.sort((a, b) => b.score - a.score);

    const kept = [];
    const suppressed = new Uint8Array(candidates.length);

    for (let i = 0; i < candidates.length && kept.length < maxDetections; i++) {
      if (suppressed[i]) continue;
      const boxA = candidates[i];
      kept.push(boxA);

      for (let j = i + 1; j < candidates.length; j++) {
        if (suppressed[j]) continue;
        const boxB = candidates[j];
        if (boxA.classId === boxB.classId && computeIoU(boxA, boxB) > iouThreshold) {
          suppressed[j] = 1;
        }
      }
    }
    return kept;
  }

  function getColorForClass(classId) {
    return CLASS_COLORS[classId % CLASS_COLORS.length];
  }

  async function fetchModelWithProgress(url, onProgress) {
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`Failed to fetch model (${response.status} ${response.statusText}): ${url}`);
    }

    const totalBytes = Number(response.headers.get('content-length')) || 0;
    if (!response.body || typeof response.body.getReader !== 'function') {
      const buf = new Uint8Array(await response.arrayBuffer());
      if (onProgress) onProgress(1, buf.byteLength, buf.byteLength);
      return buf;
    }

    const reader = response.body.getReader();
    const chunks = [];
    let received = 0;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;
      if (onProgress) {
        const ratio = totalBytes > 0 ? Math.min(1, received / totalBytes) : -1;
        onProgress(ratio, received, totalBytes);
      }
    }

    const merged = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.byteLength;
    }
    if (onProgress) onProgress(1, received, received);
    return merged;
  }

  class YoloEngine {
    constructor(options) {
      this.modelUrl = options.modelUrl;
      this.classes = options.classes || [];
      this.inputSize = options.inputSize || DEFAULT_INPUT_SIZE;
      this.anchorsByGrid = options.anchorsByGrid || DEFAULT_ANCHORS_BY_GRID;
      this.wasmPaths = options.wasmPaths || DEFAULT_ORT_WASM_CDN;
      this.preferredProviders = options.executionProviders || ['wasm', 'webgl'];

      this.session = null;
      this.backend = null;
      this.inputName = '0';
      this.outputNames = [];
      this.lastRawOutputs = null;
      this.lastInferenceMs = 0;

      // Pre-allocated input canvas and Float32Array to avoid per-frame allocations
      this._inputCanvas = document.createElement('canvas');
      this._inputCanvas.width = this.inputSize;
      this._inputCanvas.height = this.inputSize;
      this._inputCtx = this._inputCanvas.getContext('2d', { willReadFrequently: true });
      this._inputBuffer = new Float32Array(this.inputSize * this.inputSize * 4);
    }

    get isReady() {
      return this.session !== null;
    }

    async load(onProgress) {
      if (typeof ort === 'undefined') {
        throw new Error('ONNX Runtime Web (ort) is not loaded.');
      }

      ort.env.wasm.wasmPaths = this.wasmPaths;
      // Avoid multi-threaded SharedArrayBuffer worker errors when COOP/COEP headers are absent
      if (typeof self !== 'undefined' && !self.crossOriginIsolated) {
        ort.env.wasm.numThreads = 1;
      }

      const modelBytes = await fetchModelWithProgress(this.modelUrl, onProgress);

      let lastErr = null;
      for (const ep of this.preferredProviders) {
        try {
          this.session = await ort.InferenceSession.create(modelBytes, {
            executionProviders: [ep],
            graphOptimizationLevel: 'all',
          });
          this.backend = ep;
          break;
        } catch (err) {
          console.warn(`[YoloEngine] Execution provider "${ep}" failed, trying fallback...`, err);
          lastErr = err;
        }
      }

      if (!this.session) {
        throw lastErr || new Error('Failed to initialize ONNX Runtime session.');
      }

      this.inputName = this.session.inputNames[0];
      this.outputNames = this.session.outputNames.slice();
      return {
        backend: this.backend,
        inputName: this.inputName,
        outputNames: this.outputNames,
      };
    }

    /**
     * Run ONNX inference on any CanvasImageSource (HTMLImageElement, HTMLVideoElement, HTMLCanvasElement).
     */
    async detect(imageSource, options) {
      if (!this.session) {
        throw new Error('Model is not loaded yet.');
      }

      const opts = options || {};
      const confThreshold = opts.confThreshold ?? 0.4;
      const iouThreshold = opts.iouThreshold ?? 0.45;
      const maxDetections = opts.maxDetections ?? 20;

      const t0 = performance.now();

      // Resize source onto offscreen 416x416 canvas (white background for transparent PNGs)
      this._inputCtx.fillStyle = '#ffffff';
      this._inputCtx.fillRect(0, 0, this.inputSize, this.inputSize);
      this._inputCtx.drawImage(imageSource, 0, 0, this.inputSize, this.inputSize);
      const rgba = this._inputCtx.getImageData(0, 0, this.inputSize, this.inputSize).data;

      // Copy Uint8ClampedArray into pre-allocated Float32Array (model divides by 255 internally)
      const buf = this._inputBuffer;
      for (let i = 0, len = rgba.length; i < len; i++) {
        buf[i] = rgba[i];
      }

      const inputTensor = new ort.Tensor('float32', buf, [buf.length]);
      const feeds = { [this.inputName]: inputTensor };
      const results = await this.session.run(feeds);

      // Snapshot raw outputs so threshold sliders can re-decode in <1ms without re-running ONNX
      const rawOutputs = [];
      for (const name of this.outputNames) {
        const tensor = results[name];
        if (!tensor) continue;
        rawOutputs.push({
          name,
          dims: tensor.dims.slice(),
          data: new Float32Array(tensor.data),
        });
      }
      this.lastRawOutputs = rawOutputs;

      const detections = this.decodeOutputs(rawOutputs, confThreshold, iouThreshold, maxDetections);
      this.lastInferenceMs = performance.now() - t0;

      return {
        detections,
        inferenceMs: this.lastInferenceMs,
      };
    }

    /**
     * Re-decode cached raw outputs with updated thresholds (instantaneous).
     */
    redecode(confThreshold, iouThreshold, maxDetections) {
      if (!this.lastRawOutputs) return [];
      return this.decodeOutputs(
        this.lastRawOutputs,
        confThreshold ?? 0.4,
        iouThreshold ?? 0.45,
        maxDetections ?? 20
      );
    }

    decodeOutputs(rawOutputs, confThreshold, iouThreshold, maxDetections) {
      const numClasses = this.classes.length;
      const attrs = 5 + numClasses;
      const candidates = [];

      // Pre-compute logit threshold for fast early exit before calling Math.exp/sigmoid
      const eps = 1e-6;
      const clampedConf = Math.min(1 - eps, Math.max(eps, confThreshold));
      const objLogitThreshold = Math.log(clampedConf / (1 - clampedConf));

      for (const out of rawOutputs) {
        const dims = out.dims; // Expected: [1, numAnchors * attrs, gridH, gridW]
        if (dims.length !== 4) continue;

        const channels = dims[1];
        const gridH = dims[2];
        const gridW = dims[3];
        const anchors = this.anchorsByGrid[gridH] || this.anchorsByGrid[gridW];
        if (!anchors) continue;

        const numAnchors = anchors.length;
        if (channels !== numAnchors * attrs) continue;

        const data = out.data;
        const area = gridH * gridW;

        for (let a = 0; a < numAnchors; a++) {
          const anchorW = anchors[a][0];
          const anchorH = anchors[a][1];
          const baseChannel = a * attrs;

          const xOffset = (baseChannel + 0) * area;
          const yOffset = (baseChannel + 1) * area;
          const wOffset = (baseChannel + 2) * area;
          const hOffset = (baseChannel + 3) * area;
          const objOffset = (baseChannel + 4) * area;

          for (let gy = 0; gy < gridH; gy++) {
            const rowStart = gy * gridW;
            for (let gx = 0; gx < gridW; gx++) {
              const pos = rowStart + gx;
              const objLogit = data[objOffset + pos];

              // Early exit: if objectness alone cannot pass confThreshold, skip cell
              if (objLogit < objLogitThreshold) continue;
              const objConf = sigmoid(objLogit);

              // Find highest scoring class
              let bestClass = 0;
              let bestClassLogit = -Infinity;
              for (let c = 0; c < numClasses; c++) {
                const clsLogit = data[(baseChannel + 5 + c) * area + pos];
                if (clsLogit > bestClassLogit) {
                  bestClassLogit = clsLogit;
                  bestClass = c;
                }
              }

              const classConf = sigmoid(bestClassLogit);
              const score = objConf * classConf;
              if (score < confThreshold) continue;

              // Properly decode (cx, cy, bw, bh) in normalized [0, 1] coordinates
              // gx = column (X), gy = row (Y) -- fixes original grid_y = grid_x bug
              const cx = (gx + sigmoid(data[xOffset + pos])) / gridW;
              const cy = (gy + sigmoid(data[yOffset + pos])) / gridH;
              const bw = (Math.exp(data[wOffset + pos]) * anchorW) / this.inputSize;
              const bh = (Math.exp(data[hOffset + pos]) * anchorH) / this.inputSize;

              const x1 = clamp01(cx - bw * 0.5);
              const y1 = clamp01(cy - bh * 0.5);
              const x2 = clamp01(cx + bw * 0.5);
              const y2 = clamp01(cy + bh * 0.5);

              if (x2 <= x1 || y2 <= y1) continue;

              candidates.push({
                x1,
                y1,
                x2,
                y2,
                score,
                objConf,
                classConf,
                classId: bestClass,
                label: this.classes[bestClass] || `class_${bestClass}`,
                color: getColorForClass(bestClass),
                scale: gridH,
              });
            }
          }
        }
      }

      return classAwareNMS(candidates, iouThreshold, maxDetections);
    }

    /**
     * Draw an image source plus detection bounding boxes and crisp label pills onto a canvas.
     */
    static drawDetections(canvas, imageSource, detections) {
      const ctx = canvas.getContext('2d');
      const cw = canvas.width;
      const ch = canvas.height;
      ctx.clearRect(0, 0, cw, ch);

      if (imageSource) {
        ctx.drawImage(imageSource, 0, 0, cw, ch);
      }

      if (!detections || detections.length === 0) return;

      const lineWidth = Math.max(2, Math.round(cw / 160));
      const fontSize = Math.max(12, Math.round(cw / 30));
      ctx.font = `600 ${fontSize}px system-ui, -apple-system, "Segoe UI", sans-serif`;
      ctx.textBaseline = 'top';

      for (const det of detections) {
        const x = det.x1 * cw;
        const y = det.y1 * ch;
        const w = (det.x2 - det.x1) * cw;
        const h = (det.y2 - det.y1) * ch;

        // Soft fill highlight + crisp stroke
        ctx.save();
        ctx.fillStyle = det.color + '22';
        ctx.fillRect(x, y, w, h);

        ctx.strokeStyle = det.color;
        ctx.lineWidth = lineWidth;
        ctx.strokeRect(x, y, w, h);

        // Label badge
        const text = `${det.label} ${(det.score * 100).toFixed(1)}%`;
        const padX = 6;
        const padY = 3;
        const textWidth = ctx.measureText(text).width;
        const boxH = fontSize + padY * 2;
        const boxW = textWidth + padX * 2;
        const labelX = Math.min(Math.max(0, x), Math.max(0, cw - boxW));
        const labelY = y - boxH >= 0 ? y - boxH : Math.min(y + lineWidth, ch - boxH);

        ctx.fillStyle = det.color;
        ctx.fillRect(labelX, labelY, boxW, boxH);

        ctx.fillStyle = '#ffffff';
        ctx.fillText(text, labelX + padX, labelY + padY);
        ctx.restore();
      }
    }
  }

  YoloEngine.getColorForClass = getColorForClass;
  global.YoloEngine = YoloEngine;
})(window);
