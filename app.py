import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, messagebox
import threading
import queue
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint as torch_checkpoint
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
import subprocess
import json

import depth_scaler
import dilation

try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError:
    OPENCV_AVAILABLE = False

try:
    from transformers import AutoModelForDepthEstimation, AutoImageProcessor
    from peft import PeftModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

try:
    import matplotlib
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

class TextHandler(logging.Handler):
    def __init__(self, log_queue):
        super().__init__()
        self.log_queue = log_queue

    def emit(self, record):
        try:
            msg = self.format(record)
            self.log_queue.put(msg)
        except Exception:
            self.handleError(record)


def get_device(requested_device: str) -> torch.device:
    if requested_device != "auto":
        return torch.device(requested_device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


class Metric3DProcessor:
    """
    Preprocessor for Metric3D that follows the official pipeline:
    - Preserves aspect ratio (no squishing)
    - Resizes to fit within the target input_size
    - Pads with ImageNet mean values to reach exact input dimensions
    - Stores padding info for un-padding the depth output
    """
    # Official Metric3D ViT input size (height, width)
    INPUT_SIZE = (616, 1064)
    MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    def __init__(self, inference_res):
        self.inference_res = inference_res
        self.pad_info = None

    def __call__(self, images, return_tensors="pt"):
        img_np = np.array(images).astype(np.float32)  # H, W, 3
        h, w = img_np.shape[:2]
        input_h, input_w = self.INPUT_SIZE

        # Aspect-ratio-preserving resize to fit within input_size
        scale = min(input_h / h, input_w / w)
        new_h, new_w = int(h * scale), int(w * scale)
        img_resized = np.array(
            images.resize((new_w, new_h), Image.Resampling.BILINEAR)
        ).astype(np.float32)

        # Pad to exact input_size with mean pixel values
        pad_h = input_h - new_h
        pad_w = input_w - new_w
        pad_h_half = pad_h // 2
        pad_w_half = pad_w // 2
        self.pad_info = [pad_h_half, pad_h - pad_h_half,
                         pad_w_half, pad_w - pad_w_half]

        img_padded = np.pad(
            img_resized,
            ((pad_h_half, pad_h - pad_h_half),
             (pad_w_half, pad_w - pad_w_half),
             (0, 0)),
            mode='constant',
            constant_values=0
        )
        # Fill padded regions with mean values
        for c in range(3):
            if pad_h_half > 0:
                img_padded[:pad_h_half, :, c] = self.MEAN[c]
            if self.pad_info[1] > 0:
                img_padded[-self.pad_info[1]:, :, c] = self.MEAN[c]
            if pad_w_half > 0:
                img_padded[:, :pad_w_half, c] = self.MEAN[c]
            if self.pad_info[3] > 0:
                img_padded[:, -self.pad_info[3]:, c] = self.MEAN[c]

        # Normalize
        img_norm = (img_padded - self.MEAN) / self.STD
        img_norm = np.transpose(img_norm, (2, 0, 1))
        tensor = torch.from_numpy(img_norm).unsqueeze(0)
        return {"pixel_values": tensor}

class Metric3DWrapper(nn.Module):
    def __init__(self, model, processor, use_fp16=False):
        super().__init__()
        self.model = model
        self.processor = processor
        self.use_fp16 = use_fp16
    
    @property
    def dtype(self):
        return torch.float16 if self.use_fp16 else torch.float32

    def forward(self, pixel_values, **kwargs):
        pixel_values = pixel_values.to(dtype=torch.float32)
        device = pixel_values.device
        with torch.amp.autocast(device_type=device.type, enabled=self.use_fp16):
            pred_canonical, _, _ = self.model({"input": pixel_values})
        # Metric3D returns [B, 1, H, W]; squeeze channel dim to match
        # Depth Anything V2's output shape [B, H, W]
        pred_canonical = pred_canonical.squeeze(1).float()

        # Un-pad the depth output to remove padding artifacts
        pad_info = self.processor.pad_info
        if pad_info is not None:
            top, bottom, left, right = pad_info
            h, w = pred_canonical.shape[-2], pred_canonical.shape[-1]
            bottom_idx = h - bottom if bottom > 0 else h
            right_idx = w - right if right > 0 else w
            pred_canonical = pred_canonical[..., top:bottom_idx, left:right_idx]

        # Convert metric depth to disparity (1/depth) for visualization:
        # - Metric3D outputs distance (close=small, far=large, sky clamped ~200)
        # - Disparity gives close=bright, far=dark (standard depth map convention)
        pred_canonical = 1.0 / pred_canonical.clamp(min=1e-6)
        class Output:
            def __init__(self, depth):
                self.predicted_depth = depth
        return Output(pred_canonical)
        
def enable_gradient_checkpointing(model):
    try:
        encoder = model.depth_model.encoder
    except AttributeError:
        encoder = model.base_model.model.depth_model.encoder

    class _CheckpointedBlock(nn.Module):
        def __init__(self, block):
            super().__init__()
            self.block = block
        def forward(self, x):
            return torch_checkpoint.checkpoint(self.block, x, use_reentrant=False)

    for blk_group in encoder.blocks:
        for key in list(blk_group._modules.keys()):
            blk_group._modules[key] = _CheckpointedBlock(blk_group._modules[key])


def load_models(model_type: str, device: torch.device, use_fp16: bool, use_lora: bool, inference_res: int, progress_callback=None):
    dtype = torch.float16 if use_fp16 and device.type != "cpu" else torch.float32
    
    if model_type == "Depth Anything V2":
        base_model_name = "depth-anything/Depth-Anything-V2-Large-hf"
        lora_model_name = "igzi/depth-anything-v2-large-lora-booster"
        
        if progress_callback: progress_callback("Loading processor...")
        logging.info(f"Loading processor: {base_model_name} at {inference_res}px")
        processor = AutoImageProcessor.from_pretrained(
            base_model_name,
            size={"height": inference_res, "width": inference_res},
        )

        if progress_callback: progress_callback("Loading base model...")
        logging.info(f"Loading base model: {base_model_name}")
        
        base = AutoModelForDepthEstimation.from_pretrained(
            base_model_name,
            torch_dtype=dtype,
        )

        if use_lora:
            if progress_callback: progress_callback("Applying LoRA adapter...")
            logging.info(f"Applying LoRA adapter: {lora_model_name}")
            model = PeftModel.from_pretrained(base, lora_model_name)
        else:
            model = base
        
        model = model.to(device)
        model.eval()
        
        return processor, model
        
    elif model_type == "Metric3D":
        lora_model_name = "igzi/metric3d-vit-giant2-lora-booster"
        
        if progress_callback: progress_callback("Loading base model...")
        logging.info("Loading base model: yvanyin/metric3d")
        
        model = torch.hub.load("yvanyin/metric3d", "metric3d_vit_giant2", pretrain=True, trust_repo=True)
        
        if use_lora:
            if progress_callback: progress_callback("Applying LoRA adapter...")
            logging.info(f"Applying LoRA adapter: {lora_model_name}")
            enable_gradient_checkpointing(model)
            model = PeftModel.from_pretrained(model, lora_model_name)
        
        model = model.to(device)
        model.eval()
        
        processor = Metric3DProcessor(inference_res)
        wrapper = Metric3DWrapper(model, processor, use_fp16=(dtype == torch.float16))
        
        return processor, wrapper
    
    raise ValueError(f"Unknown model type: {model_type}")


def process_image(image_path: Path, output_path: Path, processor, model, device: torch.device, colormap: str, dilation_iters: int = 0):
    logging.info(f"Processing: {image_path}")
    
    try:
        image = Image.open(image_path).convert("RGB")
    except UnidentifiedImageError:
        logging.warning(f"Skipping {image_path}: Not a valid image file.")
        return
    except Exception as e:
        logging.error(f"Error opening {image_path}: {e}")
        return

    original_width, original_height = image.size

    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    if model.dtype == torch.float16:
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)

    with torch.no_grad():
        outputs = model(**inputs)
        
    depth = outputs.predicted_depth
    
    depth = F.interpolate(
        depth.unsqueeze(1), 
        size=(original_height, original_width), 
        mode="bicubic", 
        align_corners=False
    )
    
    if dilation_iters > 0:
        depth = dilation.dilate_edge(depth, dilation_iters)
    
    depth = depth.squeeze().cpu().float().numpy()

    depth_min, depth_max = depth.min(), depth.max()
    if depth_max - depth_min > 0:
        depth_normalized = (depth - depth_min) / (depth_max - depth_min)
    else:
        depth_normalized = np.zeros_like(depth)

    if colormap.lower() != "gray" and MATPLOTLIB_AVAILABLE:
        cmap = matplotlib.colormaps.get_cmap(colormap)
        depth_colored = (cmap(depth_normalized)[:, :, :3] * 255).astype(np.uint8)
        img_out = Image.fromarray(depth_colored)
    else:
        if colormap.lower() != "gray" and not MATPLOTLIB_AVAILABLE:
            logging.warning("Matplotlib not installed. Falling back to grayscale visualization.")
        depth_gray = (depth_normalized * 255).astype(np.uint8)
        img_out = Image.fromarray(depth_gray, mode="L")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img_out.save(output_path)
    logging.debug(f"Saved depth map to: {output_path}")

def get_video_fps(video_path):
    cmd = [
        "ffprobe", "-v", "error", 
        "-select_streams", "v:0", 
        "-show_entries", "stream=r_frame_rate", 
        "-of", "default=noprint_wrappers=1:nokey=1", 
        str(video_path)
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except subprocess.CalledProcessError as e:
        logging.error(f"Error getting fps: {e}")
        return "30"

def process_video(
    video_path: Path,
    output_path: Path,
    processor,
    model,
    device: torch.device,
    colormap: str,
    anti_flicker: float = 0.0,
    anti_flicker_lookahead: int = 1,
    dilation_iters: int = 0,
    progress_callback=None
):
    logging.info(f"Processing video: {video_path}")
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logging.error(f"Cannot open video {video_path}")
        return
        
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    fps_str = get_video_fps(video_path)
    logging.info(f"Video resolution: {width}x{height}, Total frames: {total_frames}, FPS: {fps_str}")
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Setup FFmpeg process for writing
    ffmpeg_cmd = [
        'ffmpeg',
        '-y', 
        '-f', 'rawvideo',
        '-vcodec', 'rawvideo',
        '-s', f'{width}x{height}',
        '-pix_fmt', 'rgb24' if colormap.lower() != "gray" else 'gray',
        '-r', fps_str,
        '-i', '-',
        '-c:v', 'libx264',
        '-preset', 'fast',
        '-crf', '18',
        '-pix_fmt', 'yuv420p',
        str(output_path)
    ]
    
    process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    cmap = matplotlib.colormaps.get_cmap(colormap) if colormap.lower() != "gray" and MATPLOTLIB_AVAILABLE else None
    scaler = depth_scaler.EMAMinMaxScaler(decay=anti_flicker, buffer_size=anti_flicker_lookahead) if anti_flicker > 0 else None
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_idx += 1
        if progress_callback and frame_idx % 10 == 0:
            progress_callback(frame_idx, total_frames, f"Frame {frame_idx}/{total_frames}")
            
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame_rgb)
        
        inputs = processor(images=image, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        if model.dtype == torch.float16:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)
            
        with torch.no_grad():
            outputs = model(**inputs)
            
        depth = outputs.predicted_depth
        
        # Resize depth map
        depth = F.interpolate(
            depth.unsqueeze(1), 
            size=(height, width), 
            mode="bicubic", 
            align_corners=False
        )
        
        if dilation_iters > 0:
            depth = dilation.dilate_edge(depth, dilation_iters)
        
        if scaler is not None:
            depth_normalized_list = [scaler.update(depth)]
            if depth_normalized_list[0] is None:
                continue
            depth_normalized_list = [d.squeeze().cpu().float().numpy() for d in depth_normalized_list]
        else:
            depth = depth.squeeze().cpu().float().numpy()
            depth_min, depth_max = depth.min(), depth.max()
            if depth_max - depth_min > 0:
                depth_normalized = (depth - depth_min) / (depth_max - depth_min)
            else:
                depth_normalized = np.zeros_like(depth)
            depth_normalized_list = [depth_normalized]
            
        for d_norm in depth_normalized_list:
            if cmap:
                depth_colored = (cmap(d_norm)[:, :, :3] * 255).astype(np.uint8)
                process.stdin.write(depth_colored.tobytes())
            else:
                depth_gray = (d_norm * 255).astype(np.uint8)
                process.stdin.write(depth_gray.tobytes())
                
    if scaler is not None:
        flushed_frames = scaler.flush()
        for d_norm in flushed_frames:
            d_norm = d_norm.squeeze().cpu().float().numpy()
            if cmap:
                depth_colored = (cmap(d_norm)[:, :, :3] * 255).astype(np.uint8)
                process.stdin.write(depth_colored.tobytes())
            else:
                depth_gray = (d_norm * 255).astype(np.uint8)
                process.stdin.write(depth_gray.tobytes())
            
    cap.release()
    process.stdin.close()
    process.wait()
    logging.debug(f"Saved depth video to: {output_path}")


class DepthApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Depth Estimation GUI")
        self.geometry("800x650")
        
        self.log_queue = queue.Queue()
        self.is_processing = False
        
        self.setup_logging()
        self.create_widgets()
        self.load_config()
        self.check_dependencies()
        self.after(100, self.process_log_queue)
        
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

    def load_config(self):
        config_path = Path("config.json")
        if config_path.exists():
            try:
                with open(config_path, "r") as f:
                    config = json.load(f)
                
                self.input_var.set(config.get("input_var", ""))
                self.output_var.set(config.get("output_var", "output"))
                self.model_type_var.set(config.get("model_type_var", "Depth Anything V2"))
                self.device_var.set(config.get("device_var", "auto"))
                self.colormap_var.set(config.get("colormap_var", "inferno"))
                self.fp16_var.set(config.get("fp16_var", True))
                self.use_lora_var.set(config.get("use_lora_var", True))
                self.verbose_var.set(config.get("verbose_var", False))
                self.anti_flicker_var.set(config.get("anti_flicker_var", 0.0))
                self.anti_flicker_lookahead_var.set(config.get("anti_flicker_lookahead_var", 1))
                self.dilation_var.set(config.get("dilation_var", 0))
                self.inference_res_var.set(config.get("inference_res_var", 518))
                
                logging.debug("Loaded config.json successfully.")
            except Exception as e:
                logging.error(f"Failed to load config.json: {e}")

    def on_closing(self):
        config = {
            "input_var": self.input_var.get(),
            "output_var": self.output_var.get(),
            "model_type_var": self.model_type_var.get(),
            "device_var": self.device_var.get(),
            "colormap_var": self.colormap_var.get(),
            "fp16_var": self.fp16_var.get(),
            "use_lora_var": self.use_lora_var.get(),
            "verbose_var": self.verbose_var.get(),
            "anti_flicker_var": self.anti_flicker_var.get(),
            "anti_flicker_lookahead_var": self.anti_flicker_lookahead_var.get(),
            "dilation_var": self.dilation_var.get(),
            "inference_res_var": self.inference_res_var.get()
        }
        try:
            with open("config.json", "w") as f:
                json.dump(config, f, indent=4)
        except Exception as e:
            logging.error(f"Failed to save config.json: {e}")
            
        self.destroy()

    def setup_logging(self):
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
        
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
            
        handler = TextHandler(self.log_queue)
        handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s", datefmt="%H:%M:%S"))
        logger.addHandler(handler)

    def check_dependencies(self):
        if not TRANSFORMERS_AVAILABLE:
            messagebox.showerror("Missing Libraries", "Please install required libraries: pip install transformers peft torch torchvision pillow numpy")
            self.run_btn.config(state=tk.DISABLED)
        if not OPENCV_AVAILABLE:
            logging.warning("OpenCV (cv2) is not installed. Video processing will not work. Run: pip install opencv-python")

    def create_widgets(self):
        pad_options = {'padx': 5, 'pady': 5}
        
        file_frame = ttk.LabelFrame(self, text="Input / Output")
        file_frame.pack(fill=tk.X, **pad_options)
        
        ttk.Label(file_frame, text="Input Path:").grid(row=0, column=0, sticky=tk.W, **pad_options)
        self.input_var = tk.StringVar()
        ttk.Entry(file_frame, textvariable=self.input_var, width=50).grid(row=0, column=1, **pad_options)
        ttk.Button(file_frame, text="Browse File", command=self.browse_input_file).grid(row=0, column=2, **pad_options)
        ttk.Button(file_frame, text="Browse Dir", command=self.browse_input_dir).grid(row=0, column=3, **pad_options)
        
        ttk.Label(file_frame, text="Output Path:").grid(row=1, column=0, sticky=tk.W, **pad_options)
        self.output_var = tk.StringVar(value="output")
        ttk.Entry(file_frame, textvariable=self.output_var, width=50).grid(row=1, column=1, **pad_options)
        ttk.Button(file_frame, text="Browse File", command=self.browse_output_file).grid(row=1, column=2, **pad_options)
        ttk.Button(file_frame, text="Browse Dir", command=self.browse_output_dir).grid(row=1, column=3, **pad_options)
        
        settings_frame = ttk.LabelFrame(self, text="Settings")
        settings_frame.pack(fill=tk.X, **pad_options)
        
        ttk.Label(settings_frame, text="Model:").grid(row=0, column=0, sticky=tk.W, **pad_options)
        self.model_type_var = tk.StringVar(value="Depth Anything V2")
        model_cb = ttk.Combobox(settings_frame, textvariable=self.model_type_var, values=["Depth Anything V2", "Metric3D"], state="readonly", width=18)
        model_cb.grid(row=0, column=1, sticky=tk.W, **pad_options)
        
        ttk.Label(settings_frame, text="Device:").grid(row=0, column=2, sticky=tk.W, **pad_options)
        self.device_var = tk.StringVar(value="auto")
        device_cb = ttk.Combobox(settings_frame, textvariable=self.device_var, values=["auto", "cpu", "cuda", "mps"], state="readonly", width=15)
        device_cb.grid(row=0, column=3, sticky=tk.W, **pad_options)
        
        ttk.Label(settings_frame, text="Colormap:").grid(row=0, column=4, sticky=tk.W, **pad_options)
        self.colormap_var = tk.StringVar(value="inferno")
        color_cb = ttk.Combobox(settings_frame, textvariable=self.colormap_var, values=["inferno", "magma", "plasma", "viridis", "gray", "turbo"], width=15)
        color_cb.grid(row=0, column=5, sticky=tk.W, **pad_options)
        
        self.fp16_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(settings_frame, text="Use FP16", variable=self.fp16_var).grid(row=1, column=0, sticky=tk.W, **pad_options)
        
        self.use_lora_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(settings_frame, text="Use LoRA Booster", variable=self.use_lora_var).grid(row=1, column=1, sticky=tk.W, **pad_options)

        ttk.Label(settings_frame, text="Anti-Flicker (0=Off):").grid(row=1, column=2, sticky=tk.W, **pad_options)
        self.anti_flicker_var = tk.DoubleVar(value=0.0)
        ttk.Spinbox(settings_frame, from_=0.0, to=0.99, increment=0.05, textvariable=self.anti_flicker_var, width=10).grid(row=1, column=3, sticky=tk.W, **pad_options)

        ttk.Label(settings_frame, text="Lookahead Buffer:").grid(row=1, column=4, sticky=tk.W, **pad_options)
        self.anti_flicker_lookahead_var = tk.IntVar(value=1)
        ttk.Spinbox(settings_frame, from_=1, to=100, increment=1, textvariable=self.anti_flicker_lookahead_var, width=10).grid(row=1, column=5, sticky=tk.W, **pad_options)

        ttk.Label(settings_frame, text="Map Dilation:").grid(row=2, column=0, sticky=tk.W, **pad_options)
        self.dilation_var = tk.IntVar(value=0)
        ttk.Spinbox(settings_frame, from_=0, to=10, increment=1, textvariable=self.dilation_var, width=10).grid(row=2, column=1, sticky=tk.W, **pad_options)

        ttk.Label(settings_frame, text="Inference Res:").grid(row=2, column=2, sticky=tk.W, **pad_options)
        self.inference_res_var = tk.IntVar(value=518)
        ttk.Spinbox(settings_frame, from_=128, to=2048, increment=14, textvariable=self.inference_res_var, width=10).grid(row=2, column=3, sticky=tk.W, **pad_options)

        self.verbose_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(settings_frame, text="Verbose Logging", variable=self.verbose_var).grid(row=2, column=4, columnspan=2, sticky=tk.W, **pad_options)
        
        control_frame = ttk.Frame(self)
        control_frame.pack(fill=tk.X, **pad_options)
        
        self.run_btn = ttk.Button(control_frame, text="Run Processing", command=self.start_processing)
        self.run_btn.pack(side=tk.LEFT, **pad_options)
        
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(control_frame, textvariable=self.status_var).pack(side=tk.LEFT, padx=10)
        
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(control_frame, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(side=tk.RIGHT, fill=tk.X, expand=True, **pad_options)
        
        log_frame = ttk.LabelFrame(self, text="Log Output")
        log_frame.pack(fill=tk.BOTH, expand=True, **pad_options)
        
        self.log_text = scrolledtext.ScrolledText(log_frame, state='disabled', height=10)
        self.log_text.pack(fill=tk.BOTH, expand=True, **pad_options)

    def browse_input_file(self):
        path = filedialog.askopenfilename(title="Select Input Media", filetypes=[("Media Files", "*.png *.jpg *.jpeg *.webp *.bmp *.mp4 *.mkv *.avi *.mov *.webm"), ("Image Files", "*.png *.jpg *.jpeg *.webp *.bmp"), ("Video Files", "*.mp4 *.mkv *.avi *.mov *.webm"), ("All Files", "*.*")])
        if path:
            self.input_var.set(path)

    def browse_input_dir(self):
        path = filedialog.askdirectory(title="Select Input Directory")
        if path:
            self.input_var.set(path)

    def browse_output_file(self):
        path = filedialog.asksaveasfilename(title="Select Output File", defaultextension=".mp4", filetypes=[("MP4 Video", "*.mp4"), ("PNG Image", "*.png"), ("JPEG Image", "*.jpg"), ("All Files", "*.*")])
        if path:
            self.output_var.set(path)

    def browse_output_dir(self):
        path = filedialog.askdirectory(title="Select Output Directory")
        if path:
            self.output_var.set(path)

    def process_log_queue(self):
        while not self.log_queue.empty():
            msg = self.log_queue.get_nowait()
            self.log_text.config(state='normal')
            self.log_text.insert(tk.END, msg + "\n")
            self.log_text.see(tk.END)
            self.log_text.config(state='disabled')
        self.after(100, self.process_log_queue)

    def set_gui_state(self, state):
        new_state = tk.DISABLED if state == 'disabled' else tk.NORMAL
        for child in self.winfo_children():
            if isinstance(child, ttk.LabelFrame):
                for widget in child.winfo_children():
                    if isinstance(widget, (ttk.Button, ttk.Entry, ttk.Combobox, ttk.Checkbutton)):
                        widget.config(state=new_state)
            if isinstance(child, ttk.Frame):
                for widget in child.winfo_children():
                    if isinstance(widget, (ttk.Button,)):
                        widget.config(state=new_state)

    def start_processing(self):
        if not self.input_var.get():
            messagebox.showwarning("Missing Input", "Please select an input file or directory.")
            return
            
        logging.getLogger().setLevel(logging.DEBUG if self.verbose_var.get() else logging.INFO)
            
        self.is_processing = True
        self.set_gui_state('disabled')
        self.progress_var.set(0)
        
        thread = threading.Thread(target=self.processing_thread, daemon=True)
        thread.start()

    def update_progress(self, current, total, msg=None):
        if msg:
            self.status_var.set(msg)
        if total > 0:
            pct = (current / total) * 100
            self.progress_var.set(pct)

    def processing_thread(self):
        try:
            self.run_inference()
        except Exception as e:
            logging.error(f"Inference failed: {e}")
            self.status_var.set("Failed")
        finally:
            self.is_processing = False
            self.after(0, lambda: self.set_gui_state('normal'))
            if self.status_var.get() != "Failed":
                self.after(0, lambda: self.status_var.set("Complete"))

    def run_inference(self):
        input_path = Path(self.input_var.get())
        output_path = Path(self.output_var.get())
        
        if not input_path.exists():
            logging.error(f"Input path does not exist: {input_path}")
            return

        device = get_device(self.device_var.get())
        logging.info(f"Using device: {device}")
        
        self.after(0, lambda: self.status_var.set("Loading models..."))

        processor, model = load_models(
            model_type=self.model_type_var.get(),
            device=device,
            use_fp16=self.fp16_var.get(),
            use_lora=self.use_lora_var.get(),
            inference_res=self.inference_res_var.get(),
            progress_callback=lambda msg: self.after(0, lambda: self.status_var.set(msg))
        )

        files_to_process = []
        image_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        video_exts = {".mp4", ".mkv", ".avi", ".mov", ".webm"}
        all_exts = image_exts | video_exts
        
        if input_path.is_file():
            files_to_process = [input_path]
            if output_path.is_dir() or not output_path.suffix:
                output_path.mkdir(parents=True, exist_ok=True)
                ext = ".mp4" if input_path.suffix.lower() in video_exts else ".png"
                output_target = output_path / f"{input_path.stem}_depth{ext}"
            else:
                output_target = output_path
        elif input_path.is_dir():
            files_to_process = [p for p in input_path.iterdir() if p.suffix.lower() in all_exts]
            if not files_to_process:
                logging.error(f"No valid media found in directory: {input_path}")
                return
            output_path.mkdir(parents=True, exist_ok=True)
            logging.info(f"Found {len(files_to_process)} files in directory.")
            output_target = output_path 

        total = len(files_to_process)
        for idx, file_path in enumerate(files_to_process):
            is_video = file_path.suffix.lower() in video_exts
            
            if input_path.is_dir():
                ext = ".mp4" if is_video else ".png"
                target_out = output_path / f"{file_path.stem}_depth{ext}"
            else:
                target_out = output_target
                
            self.after(0, lambda i=idx, t=total: self.update_progress(i, t, f"Processing {i+1}/{t}"))
            
            if is_video:
                process_video(
                    video_path=file_path,
                    output_path=target_out,
                    processor=processor,
                    model=model,
                    device=device,
                    colormap=self.colormap_var.get(),
                    anti_flicker=self.anti_flicker_var.get(),
                    anti_flicker_lookahead=self.anti_flicker_lookahead_var.get(),
                    dilation_iters=self.dilation_var.get(),
                    progress_callback=lambda curr, tot, msg: self.after(0, lambda c=curr, t=tot, m=msg: self.update_progress(c, int(tot), m))
                )
            else:
                process_image(
                    image_path=file_path,
                    output_path=target_out,
                    processor=processor,
                    model=model,
                    device=device,
                    colormap=self.colormap_var.get(),
                    dilation_iters=self.dilation_var.get()
                )
            
        self.after(0, lambda: self.update_progress(1, 1, "Done"))
        logging.info("Processing complete!")

if __name__ == "__main__":
    app = DepthApp()
    app.mainloop()