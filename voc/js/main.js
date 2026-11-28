/**
 * Entry point for the Pascal VOC Object Detector (20 classes, YOLOv4-tiny).
 * Shares ../js/yolo-engine.js and ../js/detector-app.js with the Animal Detector.
 */
(function () {
  'use strict';

  document.addEventListener('DOMContentLoaded', function () {
    const app = new DetectorApp({
      modelUrl: './yolov4_tiny.onnx',
      classes: window.VOC_CLASSES,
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
      renderDetails: function (container, detections, inferenceMs) {
        const msStr = `${inferenceMs.toFixed(0)} ms`;
        if (detections.length === 0) {
          container.innerHTML = `
            <div class="det-header">
              <span>Inference: ${msStr}</span>
              <span>0 found</span>
            </div>
            <p class="det-empty">No VOC object detected above ${Math.round(app.confThreshold * 100)}%. Try lowering the confidence slider or testing another sample.</p>
          `;
          return;
        }

        const itemsHtml = detections
          .map((det) => {
            const pct = (det.score * 100).toFixed(1);
            return `
              <div class="det-row">
                <span class="det-swatch" style="background:${det.color}"></span>
                <span class="det-label">${det.label}</span>
                <span class="det-bar-wrap"><span class="det-bar" style="width:${pct}%;background:${det.color}"></span></span>
                <span class="det-pct">${pct}%</span>
              </div>
            `;
          })
          .join('');

        container.innerHTML = `
          <div class="det-header">
            <span>Detected: ${detections.length}</span>
            <span>${msStr}</span>
          </div>
          <div class="det-rows">${itemsHtml}</div>
          <div class="det-hint">Pascal VOC 20-class YOLOv4-tiny (13x13 head, local browser inference).</div>
        `;
      },
    });

    app.init();
  });
})();
