# Yolo_on_Browser — PokeAnimal & Pascal VOC Detector

Run **YOLOv4-tiny** object detection 100% locally in your browser using **ONNX Runtime Web** (WASM SIMD / WebGL) with zero backend server required.

Live Demo: https://fritingo.github.io/Yolo_on_Browser/

## Features

- **PokeAnimal Detector (`index.html`)** — Detects 19 animal classes (`dog`, `cat`, `Tiger`, `Turkey`, `Zebra`, `Bear`, `Chicken`, `Duck`, `Fish`, `Fox`, `Horse`, `Panda`, `Rabbit`, `Pig`, `Snail`, `Lion`, `Monkey`, `Koala`, `Penguin`) using multi-scale `13×13` + `26×26` YOLOv4-tiny decoding and class-aware NMS.
- **Interactive Pokedex (`pokedex/index.html`)** — Collect and unlock all 19 animals automatically via `localStorage` + `BroadcastChannel` cross-tab sync (with optional IoTtalk cloud sync), live search, filter tabs, and rich animal detail cards (`pokedex/details.html`).
- **Pascal VOC Detector (`voc/index.html`)** — Detects 20 Pascal VOC object classes (`person`, `car`, `dog`, `cat`, `bicycle`, `bus`, etc.) sharing the same lightweight inference engine.
- **Fast, Zero-Leak Browser Inference** — Powered by `onnxruntime-web` with streaming download progress, reusable typed arrays, instant confidence/IoU re-filtering, drag-and-drop image upload, quick samples, and `requestAnimationFrame`-driven webcam live detection.

## Project Structure

```text
Yolo_on_Browser/
├── index.html                 # PokeAnimal Detector (19 animal classes)
├── yolov4_tiny.onnx           # Exported 19-class YOLOv4-tiny + SPP + PAN + CBAM model
├── css/demo_page.css          # Responsive Pokedex UI styles
├── js/
│   ├── yolo-engine.js         # Shared ONNX Runtime Web engine + pure-JS multi-scale decoder & NMS
│   ├── detector-app.js        # Shared camera, upload, sample, slider, and rendering controller
│   ├── pokedex-sync.js        # LocalStorage + BroadcastChannel cross-tab unlock sync
│   ├── labels.js              # 19 animal class names
│   └── main.js                # Animal Detector entry point
├── voc/
│   ├── index.html             # Pascal VOC 20-class Detector
│   ├── yolov4_tiny.onnx       # Exported 20-class VOC model
│   └── js/{labels,main}.js    # VOC class names & entry point
├── pokedex/
│   ├── index.html             # Interactive 19-animal Pokedex grid
│   ├── details.html           # Dynamic animal (and PokeAPI fallback) detail view
│   ├── js/ida.js              # Opt-in IoTtalk receiver
│   └── src/
│       ├── images/            # Optimized animal sprites & type icons
│       ├── scripts/           # animals.js, list.js, details.js
│       └── styles/            # global.css, header.css, index.css, details.css
├── iottalk/                   # Fetch-based IoTtalk client (csmapi, dan, dai, ida — no jQuery)
├── img/                       # Sample test images
├── yolov4_tiny/               # PyTorch YOLOv4-tiny model definitions & ONNX export script
└── yolov4/                    # PyTorch YOLOv4 reference implementation & export scripts
```

## Quick Start (Run Locally)

Because browsers restrict loading `.onnx` files via `file://`, serve the project root with any static HTTP server:

```bash
# Python 3
python -m http.server 8000

# or Node.js
npx serve .
```

Then open:
- Animal Detector: `http://localhost:8000/`
- Pokedex: `http://localhost:8000/pokedex/`
- VOC Detector: `http://localhost:8000/voc/`

> **Tip (IoTtalk Integration):** IoTtalk is opt-in so standalone usage produces zero failed network requests. Click **IoTtalk: OFF** in the UI or append `?iottalk=1` to the URL to connect.

## Re-exporting ONNX Weights (PyTorch)

```bash
cd yolov4_tiny
python to_onnx.py --weights animal.pth --output ../yolov4_tiny.onnx --classes 19 --opset 12
```

## Reference

- https://github.com/bubbliiiing/yolov4-tiny-pytorch
