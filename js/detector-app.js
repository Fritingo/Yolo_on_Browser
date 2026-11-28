/**
 * DetectorApp - Reusable UI & camera controller for YOLOv4-tiny browser apps
 * (shared between the Animal Detector and Pascal VOC Detector).
 */
(function (global) {
  'use strict';

  class DetectorApp {
    constructor(config) {
      this.config = config;
      this.engine = new YoloEngine({
        modelUrl: config.modelUrl,
        classes: config.classes,
        inputSize: config.inputSize || 416,
        anchorsByGrid: config.anchorsByGrid,
      });

      this.els = {
        video: document.getElementById(config.ids.video),
        canvas: document.getElementById(config.ids.canvas),
        videoSelect: document.getElementById(config.ids.videoSelect),
        fileInput: document.getElementById(config.ids.fileInput),
        dropZone: document.getElementById(config.ids.dropZone),
        cameraBtn: document.getElementById(config.ids.cameraBtn),
        liveBtn: document.getElementById(config.ids.liveBtn),
        inferBtn: document.getElementById(config.ids.inferBtn),
        statusText: document.getElementById(config.ids.statusText),
        detailsBox: document.getElementById(config.ids.detailsBox),
        progressBar: document.getElementById(config.ids.progressBar),
        progressWrap: document.getElementById(config.ids.progressWrap),
        backendBadge: document.getElementById(config.ids.backendBadge),
        confSlider: document.getElementById(config.ids.confSlider),
        confValue: document.getElementById(config.ids.confValue),
        iouSlider: document.getElementById(config.ids.iouSlider),
        iouValue: document.getElementById(config.ids.iouValue),
      };

      // Clean source canvas (always holds un-annotated current image for re-inference & slider updates)
      this.sourceCanvas = document.createElement('canvas');
      this.sourceCanvas.width = 416;
      this.sourceCanvas.height = 416;
      this.sourceCtx = this.sourceCanvas.getContext('2d');

      this.stream = null;
      this.hasImage = false;
      this.cameraActive = false;
      this.liveDetect = false;
      this.isInferring = false;
      this.rafId = null;
      this.lastDetections = [];
      this.confThreshold = config.defaultConf ?? 0.4;
      this.iouThreshold = config.defaultIou ?? 0.45;
    }

    init() {
      this._bindEvents();
      this._drawPlaceholder();
      this._enumerateCameras();
      this._loadModel();
    }

    _bindEvents() {
      const {
        fileInput, dropZone, videoSelect, cameraBtn, liveBtn,
        inferBtn, confSlider, confValue, iouSlider, iouValue,
      } = this.els;

      if (fileInput) {
        fileInput.addEventListener('change', (e) => {
          const file = e.target.files && e.target.files[0];
          if (file) this.loadImageFile(file);
        });
      }

      if (dropZone) {
        ['dragenter', 'dragover'].forEach((ev) => {
          dropZone.addEventListener(ev, (e) => {
            e.preventDefault();
            dropZone.classList.add('is-dragover');
          });
        });
        ['dragleave', 'drop'].forEach((ev) => {
          dropZone.addEventListener(ev, (e) => {
            e.preventDefault();
            dropZone.classList.remove('is-dragover');
          });
        });
        dropZone.addEventListener('drop', (e) => {
          const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
          if (file && file.type.startsWith('image/')) {
            this.loadImageFile(file);
          }
        });
      }

      if (videoSelect) {
        videoSelect.addEventListener('change', () => {
          if (this.cameraActive) this.startCamera();
        });
      }

      if (cameraBtn) {
        cameraBtn.addEventListener('click', () => {
          if (this.cameraActive) {
            this.stopCamera();
          } else {
            this.startCamera();
          }
        });
      }

      if (liveBtn) {
        liveBtn.addEventListener('click', () => this.toggleLiveDetect());
      }

      if (inferBtn) {
        inferBtn.addEventListener('click', () => this.runInference());
      }

      if (confSlider) {
        confSlider.value = String(this.confThreshold);
        if (confValue) confValue.textContent = `${Math.round(this.confThreshold * 100)}%`;
        confSlider.addEventListener('input', () => {
          this.confThreshold = parseFloat(confSlider.value);
          if (confValue) confValue.textContent = `${Math.round(this.confThreshold * 100)}%`;
          this._reapplyThresholds();
        });
      }

      if (iouSlider) {
        iouSlider.value = String(this.iouThreshold);
        if (iouValue) iouValue.textContent = `${Math.round(this.iouThreshold * 100)}%`;
        iouSlider.addEventListener('input', () => {
          this.iouThreshold = parseFloat(iouSlider.value);
          if (iouValue) iouValue.textContent = `${Math.round(this.iouThreshold * 100)}%`;
          this._reapplyThresholds();
        });
      }

      // Bind sample image buttons if present
      document.querySelectorAll('[data-sample-src]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const src = btn.getAttribute('data-sample-src');
          if (src) this.loadImageUrl(src, true);
        });
      });

      window.addEventListener('beforeunload', () => this.stopCamera());
    }

    async _loadModel() {
      this._setStatus('Loading YOLOv4-tiny model...');
      this._setActionButtonsEnabled(false);

      try {
        const info = await this.engine.load((ratio, loaded, total) => {
          if (this.els.progressWrap) this.els.progressWrap.hidden = false;
          if (ratio >= 0) {
            const pct = Math.round(ratio * 100);
            if (this.els.progressBar) this.els.progressBar.style.width = `${pct}%`;
            const mbLoaded = (loaded / 1048576).toFixed(1);
            const mbTotal = (total / 1048576).toFixed(1);
            this._setStatus(`Downloading model ${pct}% (${mbLoaded}/${mbTotal} MB)`);
          } else {
            const mbLoaded = (loaded / 1048576).toFixed(1);
            this._setStatus(`Downloading model (${mbLoaded} MB)...`);
          }
        });

        if (this.els.progressWrap) this.els.progressWrap.hidden = true;
        if (this.els.backendBadge) {
          this.els.backendBadge.textContent = `ORT ${info.backend.toUpperCase()}`;
          this.els.backendBadge.classList.add('is-ready');
        }
        this._setActionButtonsEnabled(true);
        this._setStatus('Model ready! Select a sample, upload a photo, or start camera.');

        // If user already loaded an image while the model was downloading, infer automatically
        if (this.hasImage && !this.cameraActive) {
          this.runInference();
        }
      } catch (err) {
        console.error('[DetectorApp] Model load failed:', err);
        if (this.els.progressWrap) this.els.progressWrap.hidden = true;
        if (this.els.backendBadge) {
          this.els.backendBadge.textContent = 'LOAD ERROR';
          this.els.backendBadge.classList.add('is-error');
        }
        this._setStatus(`Model load failed: ${err.message}`);
      }
    }

    _setActionButtonsEnabled(ready) {
      if (this.els.inferBtn) this.els.inferBtn.disabled = !ready;
      if (this.els.liveBtn) this.els.liveBtn.disabled = !ready;
    }

    _setStatus(text) {
      if (this.els.statusText) {
        this.els.statusText.textContent = text;
      }
    }

    _drawPlaceholder() {
      const canvas = this.els.canvas;
      if (!canvas) return;
      canvas.width = 416;
      canvas.height = 416;
      const ctx = canvas.getContext('2d');
      ctx.fillStyle = '#1b2420';
      ctx.fillRect(0, 0, 416, 416);

      ctx.strokeStyle = 'rgba(152, 203, 152, 0.35)';
      ctx.setLineDash([8, 6]);
      ctx.lineWidth = 2;
      ctx.strokeRect(20, 20, 376, 376);
      ctx.setLineDash([]);

      ctx.fillStyle = '#98cb98';
      ctx.font = '600 16px system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('Drop an image here', 208, 192);
      ctx.font = '400 13px system-ui, -apple-system, sans-serif';
      ctx.fillStyle = 'rgba(152, 203, 152, 0.75)';
      ctx.fillText('or click Sample / Upload / Camera', 208, 222);
      ctx.textAlign = 'start';
    }

    async _enumerateCameras() {
      const select = this.els.videoSelect;
      if (!select || !navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
        if (select) {
          select.innerHTML = '<option value="">Camera unavailable</option>';
        }
        return;
      }

      try {
        const prevValue = select.value;
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoDevices = devices.filter((d) => d.kind === 'videoinput');
        select.innerHTML = '';

        if (videoDevices.length === 0) {
          const opt = document.createElement('option');
          opt.value = '';
          opt.textContent = 'No camera detected';
          select.appendChild(opt);
          return;
        }

        videoDevices.forEach((device, idx) => {
          const opt = document.createElement('option');
          opt.value = device.deviceId;
          opt.textContent = device.label || `Camera ${idx + 1}`;
          select.appendChild(opt);
        });

        if (prevValue && videoDevices.some((d) => d.deviceId === prevValue)) {
          select.value = prevValue;
        }
      } catch (err) {
        console.warn('[DetectorApp] enumerateDevices error:', err);
      }
    }

    async startCamera() {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        this._setStatus('Camera API unavailable (requires HTTPS or localhost).');
        return;
      }

      this.stopCamera();

      const deviceId = this.els.videoSelect ? this.els.videoSelect.value : '';
      // Use flexible ideal constraints (fixes OverconstrainedError from min:416/max:416)
      const videoConstraints = {
        width: { ideal: 640 },
        height: { ideal: 480 },
      };
      if (deviceId) {
        videoConstraints.deviceId = { exact: deviceId };
      } else {
        videoConstraints.facingMode = { ideal: 'environment' };
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: videoConstraints,
        });
        this.stream = stream;
        this.cameraActive = true;
        this.hasImage = true;

        const video = this.els.video;
        video.srcObject = stream;
        await video.play();

        if (this.els.cameraBtn) {
          this.els.cameraBtn.textContent = 'Stop Camera';
          this.els.cameraBtn.classList.add('is-active');
        }
        this._setStatus('Camera active. Click Inference or toggle Live Detect.');
        this._enumerateCameras();
        this._startRenderLoop();
      } catch (err) {
        console.error('[DetectorApp] getUserMedia error:', err);
        this._setStatus(`Camera error: ${err.name || err.message}`);
      }
    }

    stopCamera() {
      this.liveDetect = false;
      this.cameraActive = false;

      if (this.rafId !== null) {
        cancelAnimationFrame(this.rafId);
        this.rafId = null;
      }
      if (this.stream) {
        this.stream.getTracks().forEach((t) => t.stop());
        this.stream = null;
      }
      if (this.els.video) {
        this.els.video.srcObject = null;
      }
      if (this.els.cameraBtn) {
        this.els.cameraBtn.textContent = 'Start Camera';
        this.els.cameraBtn.classList.remove('is-active');
      }
      if (this.els.liveBtn) {
        this.els.liveBtn.textContent = 'Live: OFF';
        this.els.liveBtn.classList.remove('is-active');
      }
    }

    toggleLiveDetect() {
      if (!this.engine.isReady) {
        this._setStatus('Model is still loading...');
        return;
      }
      if (!this.cameraActive) {
        this.liveDetect = true;
        if (this.els.liveBtn) {
          this.els.liveBtn.textContent = 'Live: ON';
          this.els.liveBtn.classList.add('is-active');
        }
        this.startCamera();
        return;
      }

      this.liveDetect = !this.liveDetect;
      if (this.els.liveBtn) {
        this.els.liveBtn.textContent = this.liveDetect ? 'Live: ON' : 'Live: OFF';
        this.els.liveBtn.classList.toggle('is-active', this.liveDetect);
      }
      if (!this.liveDetect) {
        this.lastDetections = [];
      }
    }

    _startRenderLoop() {
      const renderFrame = () => {
        if (!this.cameraActive) return;

        const video = this.els.video;
        if (video && video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0) {
          this._captureSourcePreserveAspect(video, video.videoWidth, video.videoHeight);
          YoloEngine.drawDetections(this.els.canvas, this.sourceCanvas, this.liveDetect ? this.lastDetections : []);

          if (this.liveDetect && this.engine.isReady && !this.isInferring) {
            this._runInferenceOnSource(true);
          }
        }
        this.rafId = requestAnimationFrame(renderFrame);
      };
      this.rafId = requestAnimationFrame(renderFrame);
    }

    _captureSourcePreserveAspect(source, srcW, srcH) {
      const maxCanvasSize = 416;
      const scale = Math.min(maxCanvasSize / srcW, maxCanvasSize / srcH);
      const targetW = Math.max(1, Math.round(srcW * scale));
      const targetH = Math.max(1, Math.round(srcH * scale));

      if (this.sourceCanvas.width !== targetW || this.sourceCanvas.height !== targetH) {
        this.sourceCanvas.width = targetW;
        this.sourceCanvas.height = targetH;
      }
      if (this.els.canvas.width !== targetW || this.els.canvas.height !== targetH) {
        this.els.canvas.width = targetW;
        this.els.canvas.height = targetH;
      }
      this.sourceCtx.fillStyle = '#ffffff';
      this.sourceCtx.fillRect(0, 0, targetW, targetH);
      this.sourceCtx.drawImage(source, 0, 0, targetW, targetH);
    }

    loadImageFile(file) {
      const objectUrl = URL.createObjectURL(file);
      this.loadImageUrl(objectUrl, true, () => URL.revokeObjectURL(objectUrl));
    }

    loadImageUrl(url, autoInfer, onSettled) {
      this.stopCamera();
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        this.hasImage = true;
        this.lastDetections = [];
        this.engine.lastRawOutputs = null;
        this._captureSourcePreserveAspect(img, img.naturalWidth, img.naturalHeight);
        YoloEngine.drawDetections(this.els.canvas, this.sourceCanvas, []);
        if (onSettled) onSettled();

        if (autoInfer && this.engine.isReady) {
          this.runInference();
        } else if (!this.engine.isReady) {
          this._setStatus('Image loaded — waiting for model to finish loading...');
        } else {
          this._setStatus('Image loaded. Click Inference to detect.');
        }
      };
      img.onerror = () => {
        if (onSettled) onSettled();
        this._setStatus('Failed to load image.');
      };
      img.src = url;
    }

    async runInference() {
      if (!this.engine.isReady) {
        this._setStatus('Model is still loading, please wait...');
        return;
      }
      if (!this.hasImage) {
        this._setStatus('Please upload an image, choose a sample, or start the camera first.');
        return;
      }
      if (this.cameraActive) {
        // Freeze current camera frame to display crisp results
        const video = this.els.video;
        if (video && video.videoWidth > 0) {
          this._captureSourcePreserveAspect(video, video.videoWidth, video.videoHeight);
        }
        this.stopCamera();
      }
      await this._runInferenceOnSource(false);
    }

    async _runInferenceOnSource(isLiveFrame) {
      if (this.isInferring) return;
      this.isInferring = true;

      if (!isLiveFrame) {
        this._setStatus('Running inference...');
      }

      try {
        const { detections, inferenceMs } = await this.engine.detect(this.sourceCanvas, {
          confThreshold: this.confThreshold,
          iouThreshold: this.iouThreshold,
        });
        this.lastDetections = detections;

        if (!isLiveFrame || !this.cameraActive) {
          YoloEngine.drawDetections(this.els.canvas, this.sourceCanvas, detections);
        }

        this._renderResults(detections, inferenceMs);

        if (typeof this.config.onDetections === 'function') {
          this.config.onDetections(detections, inferenceMs);
        }
      } catch (err) {
        console.error('[DetectorApp] Inference error:', err);
        this._setStatus(`Inference error: ${err.message}`);
      } finally {
        this.isInferring = false;
      }
    }

    _reapplyThresholds() {
      if (!this.hasImage || !this.engine.lastRawOutputs) return;
      const detections = this.engine.redecode(this.confThreshold, this.iouThreshold);
      this.lastDetections = detections;
      YoloEngine.drawDetections(this.els.canvas, this.sourceCanvas, detections);
      this._renderResults(detections, this.engine.lastInferenceMs);
    }

    _renderResults(detections, inferenceMs) {
      const msStr = `${inferenceMs.toFixed(0)} ms`;

      if (detections.length === 0) {
        this._setStatus(`No object detected (${msStr})`);
      } else {
        const top = detections[0];
        this._setStatus(
          `${top.label} (${(top.score * 100).toFixed(1)}%)${detections.length > 1 ? ` +${detections.length - 1} more` : ''}`
        );
      }

      const detailsBox = this.els.detailsBox;
      if (!detailsBox) return;

      if (typeof this.config.renderDetails === 'function') {
        this.config.renderDetails(detailsBox, detections, inferenceMs);
        return;
      }

      if (detections.length === 0) {
        detailsBox.innerHTML = `
          <div class="det-meta">Inference: <strong>${msStr}</strong></div>
          <div class="det-empty">No detections above ${Math.round(this.confThreshold * 100)}% confidence. Try lowering the confidence slider.</div>
        `;
        return;
      }

      const rows = detections.map((d) => {
        const pct = (d.score * 100).toFixed(1);
        return `
          <div class="det-item">
            <span class="det-dot" style="background:${d.color}"></span>
            <span class="det-name">${d.label}</span>
            <span class="det-score">${pct}%</span>
          </div>
        `;
      }).join('');

      detailsBox.innerHTML = `
        <div class="det-meta">Detected: <strong>${detections.length}</strong> &middot; ${msStr}</div>
        <div class="det-list">${rows}</div>
      `;
    }
  }

  global.DetectorApp = DetectorApp;
})(window);
