# LiveRunCam
> Teach a webcam classifier new categories on the fly — it learns from sparse human feedback, no offline retraining required.

![Python](https://img.shields.io/badge/python-3.13-blue)
 ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange) ![Flask](https://img.shields.io/badge/Flask-3.x-lightgrey) ![License](https://img.shields.io/badge/license-MIT-green)

## Overview
Most image classifiers need a labelled dataset and a training run before they can recognise anything new. This project keeps learning while it runs: a user shows an object to the webcam, names it, and gives correct/incorrect feedback. A policy-gradient agent updates a small classification head from that feedback, while a prioritized replay buffer re-trains on past examples. Frames are encoded by a pretrained ResNet-18 backbone, and the browser UI streams the annotated video from a Flask server.

## Features
- Add new categories at runtime and train them from a live webcam stream.
- Learn from sparse feedback: the policy is rewarded only after every 5 consecutive correct predictions.
- Replay past labelled examples with a SumTree-backed prioritized replay buffer.
- Predict "Unknown" below a confidence threshold, so the model abstains instead of guessing.
- Save and reload checkpoints, including category names and optimizer state.
- Control everything from the browser UI or keyboard shortcuts (1 Train, 2 Eval, Space Pause, C/X feedback, S Save).

## Tech Stack
| Layer | Tools |
|---|---|
| Learning | PyTorch (policy head, Adam), torchvision ResNet-18 features |
| Replay | Custom SumTree + prioritized replay buffer |
| Vision | OpenCV (capture, overlays) |
| Web | Flask (MJPEG stream + JSON API), vanilla JS/HTML UI |
| Tooling | uv, hatchling |

## Architecture
```mermaid
flowchart LR
    Cam[Webcam] --> FE[ResNet-18 features]
    FE --> Pol[Policy head<br/>adapter + MLP]
    Pol -->|prediction| UI[Flask UI]
    UI -->|feedback / mode / category| Agent[LiveLearningAgent]
    Agent -->|sparse reward| Pol
    Agent <--> RB[(Prioritized replay)]
```

Code layout:
- `src/live_run_cam/model.py`: feature extractor, policy network, replay buffer, learning agent, camera wrapper.
- `src/live_run_cam/app.py`: Flask server, video stream, REST endpoints.
- `src/live_run_cam/templates/index.html`: browser UI.
- `scripts/run_inference.py`: headless inference loop using a saved checkpoint.

## Getting Started
### Prerequisites
- Python 3.13
- [uv](https://docs.astral.sh/uv/)
- A webcam (device index 0)

### Installation
```bash
git clone https://github.com/RohanAgarkar/LiveRunCam.git
cd live_run_cam
uv sync
```

### Usage
Start the web app, then open http://localhost:5001:
```bash
uv run python -m live_run_cam.app
```

Run headless inference on a saved checkpoint (webcam required):
```bash
uv run python scripts/run_inference.py
```

Checkpoints are written to `rl_checkpoint.pth` in the working directory (created on first save; not tracked by git).

## Project Structure
```
live_run_cam/
├── src/live_run_cam/
│   ├── app.py            # Flask server and API routes
│   ├── model.py          # Policy network, replay buffer, RL agent
│   └── templates/        # Browser UI
├── scripts/
│   └── run_inference.py  # Headless inference on a checkpoint
├── pyproject.toml        # Dependencies and build config
└── uv.lock
```

## Results / Highlights
Training log from one recorded session (`loss_log.csv`, 256 online updates, 51 replay updates):
- Online loss: median 0.042, mean -0.007, range [-0.881, 0.668]; 159 positive vs 98 negative updates.
- Replay loss: median 0.368, mean 0.378; first 10 averaged 0.408, last 10 averaged 0.156, showing the replay loss falling over training.
- Online loss mean by phase: 0.216 (updates 0–49), -0.152 (50–99), -0.119 (100–149), 0.028 (150–199), -0.006 (200–256).

Not measured here: classification accuracy on a held-out live session. These are training-loss figures, not accuracy.
- Sparse-reward update: the policy changes only on every 5th consecutive correct prediction, which limits noisy updates from single lucky frames.
- Prioritized replay: sampling uses priority exponent `alpha=0.6` with an annealed importance-sampling beta (SumTree for O(log n) sampling).

## Roadmap
- [ ] Add a reproducible evaluation script with a labelled test clip.
- [ ] Add unit tests for the SumTree and replay buffer.
- [ ] Support saving and loading checkpoints from the UI file picker.

## License
MIT — see [LICENSE](LICENSE).

## Contact
Rohan Agarkar · [GitHub](<!-- TODO -->) · [LinkedIn](<!-- TODO -->)
