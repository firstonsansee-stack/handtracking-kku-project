# Dual-Mode Hand Tracking & Touchless Interactive System (Stable Version)

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Tasks%20VIDEO%20API-orange)
![KKU AI](https://img.shields.io/badge/Portfolio-B.Sc.%20AI%20%40%20KKU-darkred)

![Dual Hand Tracking Demo](demo.png)

A real-time Computer Vision application built with **Google MediaPipe Tasks API (`RunningMode.VIDEO`)** and **OpenCV** to track both hands simultaneously (42 landmarks total). Features **FRAME Mode** (2-hand dynamic filter window) and **DRAW Mode** (multi-hand air canvas with smooth anti-aliased strokes).

> **Portfolio Project** for **B.Sc. in Artificial Intelligence, College of Computing, Khon Kaen University (TCAS70)**.

---

## Key Technical Highlights

- **VIDEO Mode Temporal Tracking:** Uses `detect_for_video()` with monotonic timestamps for faster and more stable tracking across frames.
- **Adaptive Smoothing + Deadzone (`smooth_point`):** Ignores micro-jitter under `2.0 px` while dynamically increasing responsiveness (`alpha` from `0.18` to `0.65`) during fast hand movements.
- **X-Axis Left/Right Sorting:** Sorts detected hands by middle-MCP X-coordinate to prevent left/right label flipping in 2-hand `FRAME` mode.
- **Palm-Normalized Gestures & Hysteresis:** Normalizes fist, pinky-fold, and pinch distances against palm size (wrist to middle MCP). Uses dual thresholds in `DRAW` mode (pinch `< 0.32`, release `> 0.45`) to eliminate broken strokes.
- **Anti-Flicker & Anti-Misfire Guards:** Holds filter frame up to `5` missed frames, requires `4` consecutive frames to trigger gestures, and keeps multi-hand wrist tracking IDs alive for up to `3` missed frames.
- **6 Real-Time Image Filters with Masking:** Composites real-time filters strictly inside the quadrilateral hand window.

---

## Controls & Modes

| Mode / Action | Input (Gesture / Key) | Behavior |
| :--- | :--- | :--- |
| **Switch Mode** | Press `F` | Toggle between `FRAME` and `DRAW` modes |
| **FRAME (2 Hands)** | Position both hands (index & thumb) | Forms a quadrilateral filter window (`area > 3000 px^2`) |
| **Switch Filter** | Hold both pinkies folded (`4` frames + `1.2s` cooldown) or press `V` | Cycles through 6 real-time filters |
| **DRAW (Air Canvas)** | Pinch index & thumb (`ratio < 0.32`, release `> 0.45`) | Draws smooth strokes independently with both hands |
| **Clear Canvas** | Hold a fist (`4` frames + `1.0s` cooldown) | Clears all drawings on the canvas |
| **Exit** | Press `Q` | Safely closes detector, camera, and windows |

### Supported Filters (`FRAME` Mode)
- `0` **Grayscale** | `1` **Invert** | `2` **Canny Edge** | `3` **Rainbow (HSV)** | `4` **Pixelate** | `5` **Sepia (3x3 Matrix)**

---

## Installation & Usage

```bash
git clone https://github.com/firstonsansee-stack/handtracking-kku-project.git
cd handtracking-kku-project
pip install -r requirements.txt
python hand_tracking.py
```

## Author
**Thitikorn Onsansee** — Applicant for B.Sc. in Artificial Intelligence, College of Computing, Khon Kaen University
