/**
 * Main entry point for the PokeAnimal Detector (19 animal classes, YOLOv4-tiny).
 */
(function () {
  'use strict';

  document.addEventListener('DOMContentLoaded', function () {
    const unlockedCountEl = document.getElementById('unlocked-count');

    function updateUnlockedBadge() {
      if (!unlockedCountEl || !window.PokedexSync) return;
      const count = window.PokedexSync.getUnlocked().length;
      unlockedCountEl.textContent = `${count} / ${window.ANIMAL_CLASSES.length}`;
    }

    updateUnlockedBadge();
    if (window.PokedexSync) {
      window.PokedexSync.subscribe(updateUnlockedBadge);
    }

    const app = new DetectorApp({
      modelUrl: './yolov4_tiny.onnx',
      classes: window.ANIMAL_CLASSES,
      inputSize: 416,
      defaultConf: 0.4,
      defaultIou: 0.45,
      ids: {
        video: 'video',
        canvas: 'canvas',
        videoSelect: 'videoSource',
        fileInput: 'fileElem',
        dropZone: 'screen-dropzone',
        cameraBtn: 'take-picture-btn',
        liveBtn: 'live-detect-btn',
        inferBtn: 'inference-btn',
        statusText: 'ans',
        detailsBox: 'about-screen',
        progressBar: 'model-progress-bar',
        progressWrap: 'model-progress-wrap',
        backendBadge: 'backend-badge',
        confSlider: 'conf-slider',
        confValue: 'conf-value',
        iouSlider: 'iou-slider',
        iouValue: 'iou-value',
      },
      onDetections: function (detections) {
        if (detections.length === 0) return;

        // Unlock all detected animals in local Pokédex + broadcast to open Pokédex tabs
        if (window.PokedexSync) {
          window.PokedexSync.unlockMany(detections.map((d) => d.label));
          updateUnlockedBadge();
        }

        // Notify IoTtalk if user enabled it
        if (window.IoTtalkBridge) {
          window.IoTtalkBridge.setPrediction(detections[0].label);
        }
      },
      renderDetails: function (container, detections, inferenceMs) {
        const msStr = `${inferenceMs.toFixed(0)} ms`;
        if (detections.length === 0) {
          container.innerHTML = `
            <div class="det-header">
              <span>Inference: ${msStr}</span>
              <span>0 found</span>
            </div>
            <p class="det-empty">No animal detected above ${Math.round(app.confThreshold * 100)}%. Try another photo or lower the confidence threshold.</p>
          `;
          return;
        }

        const itemsHtml = detections
          .map((det) => {
            const pct = (det.score * 100).toFixed(1);
            const slug = encodeURIComponent(det.label.toLowerCase());
            return `
              <a class="det-row" href="pokedex/details.html?animal=${slug}" title="View ${det.label} in Pokedex">
                <span class="det-swatch" style="background:${det.color}"></span>
                <span class="det-label">${det.label}</span>
                <span class="det-bar-wrap"><span class="det-bar" style="width:${pct}%;background:${det.color}"></span></span>
                <span class="det-pct">${pct}%</span>
              </a>
            `;
          })
          .join('');

        container.innerHTML = `
          <div class="det-header">
            <span>Detected: ${detections.length}</span>
            <span>${msStr}</span>
          </div>
          <div class="det-rows">${itemsHtml}</div>
          <div class="det-hint">Unlocked in Pokedex! Click an animal above to inspect its card.</div>
        `;
      },
    });

    app.init();

    // Optional IoTtalk toggle button
    const iotBtn = document.getElementById('iottalk-btn');
    if (iotBtn && window.IoTtalkBridge) {
      iotBtn.addEventListener('click', function () {
        if (window.IoTtalkBridge.isConnected()) {
          window.IoTtalkBridge.disconnect(function () {
            iotBtn.textContent = 'IoTtalk: OFF';
            iotBtn.classList.remove('is-active');
          });
        } else {
          window.IoTtalkBridge.connect(null, function (state) {
            if (state === 'connecting') {
              iotBtn.textContent = 'IoTtalk: ...';
            } else if (state === 'connected') {
              iotBtn.textContent = 'IoTtalk: ON';
              iotBtn.classList.add('is-active');
            } else {
              iotBtn.textContent = 'IoTtalk: Retry';
              iotBtn.classList.remove('is-active');
            }
          });
        }
      });
    }
  });
})();
