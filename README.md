# Depth Anything V2 Booster (GUI)

A robust, user-friendly Tkinter GUI for generating high-quality relative depth maps from images and videos using [Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) alongside custom fine-tuned LoRA adapters for boosted detail.

## Features

- **Tkinter GUI:** Full desktop application with background threading (no UI freezing during inference).
- **Image & Video Support:** Process single media files or run entire directories in batch. Supported files include `.png`, `.jpg`, `.mp4`, `.mkv`, and more.
- **Exact Video Framerates:** Powered by `OpenCV` and `FFmpeg` to pipe inferred depth frames directly into encoded `.mp4` outputs while preserving exact fractional/rational framerates.
- **Persistent Configuration:** Options (Device config, Colormap, FP16, and specific Booster tweaks) automatically save to a local `config.json` upon exit.
- **Temporal Anti-Flicker:** Integrated `EMAMinMaxScaler` allows you to define a temporal lookahead buffer size to smooth changing intensity values over multiple frames.
- **Map Dilation:** Morphological spatial smoothing parameter to stabilize noisy depth boundaries.

## Installation

Ensure you have Python 3.9+ installed.

1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/DepthAnythingV2Booster.git
   cd DepthAnythingV2Booster
   ```

2. Install the necessary Python packages:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: Ensure you have your desired version of PyTorch installed (e.g., CUDA 12.1 or 11.8). The `requirements.txt` points to `cu130` by default.*

3. **FFmpeg is required for video processing.**
   Make sure `ffmpeg` and `ffprobe` are installed and available in your system's PATH.

## Usage

Simply run the application script natively:

```bash
python app.py
```

### GUI Options

- **Input/Output Paths:** Browse for a specific file or a directory. The tool will auto-append `_depth.png` or `_depth.mp4` to output filenames if writing back to a folder.
- **Device:** Select between `auto`, `cuda`, `mps`, or `cpu`.
- **Colormap:** Visualization mapping for output gradients. `inferno` is default. Choose `gray` for raw luminance outputs.
- **Use FP16:** Reduces VRAM usage drastically and speeds up inference on modern GPUs.
- **Use LoRA Booster:** Toggle injection of fine-tuned PEFT/LoRA adapter layers over the base DINOv2 backbone.
- **Anti-Flicker (0=Off):** An EMA temporal stabilization factor (0.0 to 0.99) utilized when processing videos to combat depth flickering over time.
- **Lookahead Buffer:** Frame buffer length utilized by the Anti-Flicker setting.
- **Map Dilation:** Edge smoothing iterations (0 to 10).
- **Inference Res:** The internal width/height processor resolution. `518` is the base model's native training checkpoint dimension.

## Dependencies

- `transformers`
- `peft`
- `torch` & `torchvision` (CUDA heavily recommended)
- `opencv-python`
- `pillow`
- `numpy`
- `matplotlib`
