# Project Structure — AI Image Colorizer

> A Pix2Pix GAN-based web application that automatically colorizes black & white images using deep learning in the CIE Lab color space.

---

## How to Run This Project

### Prerequisites

- **Python 3.9+** installed ([python.org](https://www.python.org/downloads/))
- **pip** (comes with Python)
- **Git** (optional, for cloning)
- **NVIDIA GPU + CUDA** (recommended for training; CPU works for inference)

### Step 1 — Clone / Download

```bash
git clone <your-repo-url>
cd "ML& DL-image_colorization"
```

### Step 2 — Create a Virtual Environment (recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Prepare Training Data

Place color RGB images (JPG, PNG, BMP, TIFF, WebP) into:

```
data/train/    ← training images (required)
data/val/      ← validation images (optional but recommended)
```

Recommended datasets: [ImageNet subset](https://image-net.org/), [COCO](https://cocodataset.org/), [Places365](http://places2.csail.mit.edu/)

### Step 5 — Train the Model

```bash
# Basic training
python train.py --data_dir data/train --val_dir data/val --epochs 100 --batch_size 16

# With mixed precision (faster, uses less GPU memory)
python train.py --data_dir data/train --val_dir data/val --epochs 100 --batch_size 16 --amp

# Custom settings
python train.py --data_dir data/train --epochs 200 --batch_size 8 --lr 1e-4 --save_every 5
```

Checkpoints will be saved to `checkpoints/` (including `netG_best.pth`).

### Step 6 — Run the Web Application

#### Windows
```
run_app.bat
```

#### Linux / macOS
```bash
chmod +x run_app.sh
./run_app.sh
```

#### Manual (any OS)
```bash
python -m uvicorn app:app --reload --host 0.0.0.0 --port 5500
```

Then open your browser and go to **http://localhost:5500**

The frontend loads automatically. Upload a black & white image and click **Colorize Image**.

### Step 7 — Docker (optional)

```bash
# Build
docker build -t image-colorizer .

# Run (CPU)
docker run -p 5500:5500 image-colorizer

# Run (GPU)
docker run --gpus all -p 5500:5500 image-colorizer
```

### Environment Variables (optional)

| Variable          | Default                    | Description                          |
|-------------------|----------------------------|--------------------------------------|
| `PORT`            | `5500`                     | Server port                          |
| `CHECKPOINT_PATH` | `checkpoints/netG_best.pth`| Path to generator weights file       |
| `ALLOWED_ORIGINS` | `*`                        | CORS allowed origins (comma-separated)|
| `MAX_FILE_SIZE_MB`| `10`                       | Max upload file size in MB           |

### Quick Test (no training needed)

You can start the server even without trained weights — it will run with random weights and show a warning. This is useful to verify the setup works:

```bash
python -m uvicorn app:app --reload --host 0.0.0.0 --port 5500
# Open http://localhost:5500 and upload any image
```

---

## Directory Tree

```
ML& DL-image_colorization/
│
├── app.py                  # FastAPI backend server
├── model.py                # Generator & Discriminator neural network definitions
├── train.py                # GAN training script
├── dataset.py              # PyTorch Dataset for Lab color space conversion
│
├── frontend/               # Browser-based UI
│   ├── index.html          # Main HTML page (Tailwind CSS dark theme)
│   ├── script.js           # Frontend logic (upload, validation, API calls)
│   └── style.css           # Custom CSS overrides
│
├── data/                   # Training & validation images
│   ├── train/              # Place training images here
│   └── val/                # Place validation images here
│
├── checkpoints/            # Saved model weights (.pth files)
├── test_data/              # Sample test images
│
├── requirements.txt        # Python dependencies
├── Dockerfile              # Docker container configuration
├── run_app.bat             # Windows launcher script
├── run_app.sh              # Linux/macOS launcher script
├── .gitignore              # Git ignore rules
├── README.md               # Project documentation
└── STRUCTURE.md            # This file
```

---

## File-by-File Details

### Core Python Modules

---

#### `app.py` — Backend API Server

| Property     | Value                              |
|--------------|------------------------------------|
| Lines        | ~141                               |
| Framework    | FastAPI                            |
| Role         | REST API + static file server      |

**What it does:**
The FastAPI backend server that powers the entire application. It loads the trained U-Net generator model at startup, serves the frontend static files (HTML/CSS/JS), and exposes a `/colorize` POST endpoint. When an image is uploaded, it extracts the L (lightness) channel, resizes to 256×256, runs inference through the generator to predict ab (color) channels, maps the result back to the original resolution, converts Lab → RGB, and returns a colorized PNG.

**Key endpoints:**

| Method | Path        | Description                                      |
|--------|-------------|--------------------------------------------------|
| GET    | `/`         | Redirects to `/frontend/index.html`              |
| POST   | `/colorize` | Accepts image upload, returns colorized PNG       |

**Key features:**
- Automatic model weight loading from `checkpoints/netG_best.pth` (configurable via `CHECKPOINT_PATH` env var)
- Input validation: content type check, file size limit (10 MB), corrupt image detection
- Proper HTTP error codes: 400 (bad input), 413 (too large), 500 (internal error)
- CORS configurable via `ALLOWED_ORIGINS` env var (defaults to `*` for development)
- Port configurable via `PORT` env var (defaults to `5500`)
- Frontend auto-served via FastAPI `StaticFiles` mount

**Dependencies:** `fastapi`, `uvicorn`, `torch`, `cv2`, `PIL`, `numpy`

---

#### `model.py` — Neural Network Architecture

| Property     | Value                               |
|--------------|-------------------------------------|
| Lines        | ~126                                |
| Framework    | PyTorch                             |
| Role         | Generator + Discriminator definitions|

**What it does:**
Defines the two neural networks used in the Pix2Pix GAN architecture for image colorization.

**Classes:**

| Class                | Input Shape      | Output Shape     | Description                                                          |
|----------------------|------------------|------------------|----------------------------------------------------------------------|
| `UNetGenerator`      | (N, 1, 256, 256) | (N, 2, 256, 256) | U-Net with ResNet-18 encoder; predicts ab channels from L channel    |
| `PatchDiscriminator` | (N, 3, H, W)     | (N, 1, H', W')   | PatchGAN (70×70 receptive field); classifies patches as real/fake    |

**Generator architecture (UNetGenerator):**
- **Encoder:** Pretrained ResNet-18 backbone with first conv layer replaced from 3→1 input channel (initialized by averaging pretrained RGB weights)
- **Bottleneck:** ResNet layer4 output (512 channels, 8×8)
- **Decoder:** 3 transposed-conv upsample stages with skip connections to encoder features, then 2 additional upsamples (no skip) to reach 256×256
- **Output:** `Tanh` activation producing ab values in [-1, 1]

**Discriminator architecture (PatchDiscriminator):**
- Input: concatenation of L (1 ch) + ab (2 ch) = 3 channels
- 4-layer ConvNet with LeakyReLU and BatchNorm
- Outputs a spatial map of real/fake predictions

**Dependencies:** `torch`, `torch.nn`, `torchvision.models`

---

#### `train.py` — Training Script

| Property     | Value                               |
|--------------|-------------------------------------|
| Lines        | ~175                                |
| Framework    | PyTorch                             |
| Role         | Full GAN training loop              |

**What it does:**
Implements the complete Pix2Pix training pipeline with alternating Generator/Discriminator updates. Supports validation with metrics, learning rate scheduling, mixed-precision training, and automatic checkpointing.

**Key functions:**

| Function        | Description                                                    |
|-----------------|----------------------------------------------------------------|
| `compute_psnr`  | Computes Peak Signal-to-Noise Ratio between predicted and target ab channels |
| `validate`      | Runs validation loop, returns average L1 loss and PSNR         |
| `train`         | Main training loop with Generator and Discriminator updates     |

**Training features:**
- **Loss:** Adversarial loss (BCEWithLogitsLoss) + L1 loss (weighted by `--lambda_L1`, default 100)
- **Optimizer:** Adam with betas (0.5, 0.999) for both G and D
- **LR Scheduler:** Linear decay to 0 over the second half of training epochs
- **Mixed Precision:** Optional AMP via `--amp` flag (CUDA only)
- **Checkpointing:** Saves every N epochs (`--save_every`), saves best model (lowest val L1), always saves final model
- **Validation:** Per-epoch L1 and PSNR evaluation on a separate validation set

**CLI arguments:**

| Argument       | Default        | Description                          |
|----------------|----------------|--------------------------------------|
| `--data_dir`   | `data/train`   | Path to training images              |
| `--val_dir`    | `data/val`     | Path to validation images            |
| `--epochs`     | `100`          | Number of training epochs            |
| `--batch_size` | `16`           | Batch size                           |
| `--lr`         | `2e-4`         | Learning rate                        |
| `--lambda_L1`  | `100.0`        | L1 loss weight                       |
| `--save_dir`   | `checkpoints`  | Checkpoint save directory            |
| `--save_every` | `10`           | Save every N epochs                  |
| `--amp`        | `False`        | Enable mixed-precision training      |

**Dependencies:** `torch`, `torch.optim`, `torch.cuda.amp`, `argparse`, `model`, `dataset`

---

#### `dataset.py` — Dataset & Data Loading

| Property     | Value                               |
|--------------|-------------------------------------|
| Lines        | ~105                                |
| Framework    | PyTorch                             |
| Role         | Image loading + Lab color conversion|

**What it does:**
Provides a PyTorch Dataset class that loads RGB images from a directory, converts them to CIE Lab color space using OpenCV, normalizes the channels, and returns them as tensors ready for training. Also provides a factory function for creating train/val dataset pairs.

**Classes & functions:**

| Name                      | Description                                                             |
|---------------------------|-------------------------------------------------------------------------|
| `ColorizationDataset`     | Dataset class; returns `{'L': (1,H,W), 'ab': (2,H,W)}` in [-1, 1]     |
| `get_train_val_datasets`  | Helper to create train + val datasets with appropriate transforms       |

**Supported image formats:** `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tiff`, `.tif`, `.webp`

**Normalization scheme:**
- L channel: `[0, 100] → [-1, 1]` via `(L / 50) - 1`
- ab channels: `[-110, 110] → [-1, 1]` via `ab / 110`

**Error handling:** Corrupt/unreadable images are skipped with a warning (falls back to the next valid index).

**Dependencies:** `torch`, `PIL`, `cv2`, `numpy`, `torchvision.transforms`

---

### Frontend

---

#### `frontend/index.html` — Main UI Page

| Property     | Value                               |
|--------------|-------------------------------------|
| Lines        | ~97                                 |
| Framework    | Tailwind CSS v3.4.1 (CDN)          |
| Role         | Application UI layout               |

**What it does:**
The single-page HTML interface for the AI Image Colorizer. Dark-themed design with a gradient hero title, drag-and-drop upload zone, side-by-side image comparison (original grayscale vs. colorized result), animated loading spinner, progress bar, and download button.

**Key UI elements:**

| Element ID              | Purpose                                            |
|-------------------------|----------------------------------------------------|
| `#drop-zone`            | Drag & drop / click file upload area               |
| `#file-info`            | Banner showing file name, dimensions, size          |
| `#comparison-container` | Two-column grid: grayscale source vs. colorized result |
| `#source-image`         | Original image displayed with CSS grayscale filter  |
| `#result-image`         | Colorized output image                             |
| `#colorize-btn`         | Triggers the colorization API call                 |
| `#progress-container`   | Progress bar container shown during processing     |
| `#progress-bar`         | Animated gradient progress indicator               |
| `#download-link`        | Download button for the colorized PNG              |
| `#loading-spinner`      | Spinning SVG animation next to "Colorized Result"  |

---

#### `frontend/script.js` — Frontend Logic

| Property     | Value                               |
|--------------|-------------------------------------|
| Lines        | ~175                                |
| Language     | Vanilla JavaScript (ES6+)           |
| Role         | Upload handling, API calls, UI state|

**What it does:**
Handles all client-side logic: file selection (drag-and-drop + click), input validation (type and 10 MB size limit), image preview with metadata display, a simulated multi-stage progress bar, the `fetch` call to the backend `/colorize` endpoint, result display, and download link creation.

**Key functions:**

| Function            | Description                                              |
|---------------------|----------------------------------------------------------|
| `handleFile(file)`  | Validates file, shows preview + info banner              |
| `formatFileSize()`  | Converts bytes to human-readable string (B/KB/MB)        |
| `simulateProgress()` | Animated progress bar with 4 stages (upload → preprocess → model → generate) |

**Configuration:**
- `API_BASE`: Auto-detects server URL from current page origin; falls back to `http://localhost:5500`
- `MAX_FILE_SIZE_MB`: `10` — client-side file size limit

**Warnings shown to user:**
- File type must be an image
- File size exceeds 10 MB
- Resolution > 2048×2048 triggers a quality warning (model runs at 256×256)
- Backend connection failure with helpful error message

---

#### `frontend/style.css` — Custom Styles

| Property     | Value                               |
|--------------|-------------------------------------|
| Lines        | ~23                                 |
| Role         | CSS overrides on top of Tailwind    |

**What it does:**
Minimal custom CSS that extends Tailwind with a dark background (`#121212`), the Inter font family, a `.grayscale` CSS filter class (used on the source image preview), and custom webkit scrollbar styling for the dark theme.

**Key styles:**
- `.grayscale` — `filter: grayscale(100%)` applied to source image
- Custom scrollbar — dark track (`#1a1a1a`) with gray thumb (`#404040`)

---

### Configuration & DevOps

---

#### `requirements.txt` — Python Dependencies

| Package             | Min Version | Purpose                        |
|---------------------|-------------|--------------------------------|
| `torch`             | 2.0.0       | Deep learning framework        |
| `torchvision`       | 0.15.0      | Vision models & transforms     |
| `fastapi`           | 0.100.0     | Web framework / REST API       |
| `uvicorn[standard]` | 0.23.0      | ASGI server                    |
| `python-multipart`  | 0.0.6       | File upload parsing for FastAPI|
| `opencv-python`     | 4.8.0       | Color space conversion (RGB ↔ Lab) |
| `Pillow`            | 10.0.0      | Image I/O                      |
| `numpy`             | 1.24.0      | Array operations               |

---

#### `Dockerfile` — Container Configuration

| Property     | Value                               |
|--------------|-------------------------------------|
| Base Image   | `python:3.11-slim`                  |
| Exposed Port | `5500`                              |

**What it does:**
Builds a Docker image for the application. Installs system-level OpenCV dependencies (`libgl1-mesa-glx`, `libglib2.0-0`), installs Python packages from `requirements.txt`, copies the application code, creates necessary directories (`checkpoints/`, `data/train/`, `data/val/`), and runs the Uvicorn server.

**Usage:**
```bash
docker build -t image-colorizer .
docker run -p 5500:5500 image-colorizer
docker run --gpus all -p 5500:5500 image-colorizer  # with GPU
```

---

#### `run_app.bat` — Windows Launcher

Starts the FastAPI server with Uvicorn, hot-reload enabled, on configurable `PORT` (defaults to `5500`).

```bat
@echo off
echo Starting Backend Server...
if "%PORT%"=="" set PORT=5500
python -m uvicorn app:app --reload --host 0.0.0.0 --port %PORT%
```

---

#### `run_app.sh` — Linux/macOS Launcher

Same as `run_app.bat` but for Unix systems:

```bash
#!/bin/bash
echo "Starting Backend Server..."
PORT=${PORT:-5500}
python -m uvicorn app:app --reload --host 0.0.0.0 --port "$PORT"
```

---

#### `.gitignore` — Git Ignore Rules

Excludes from version control:
- **Python:** `__pycache__/`, `*.pyc`, `*.egg-info/`, `dist/`, `build/`
- **Environments:** `venv/`, `env/`, `.env`
- **IDE:** `.vscode/`, `.idea/`, `*.swp`
- **Model weights:** `checkpoints/`, `*.pth`, `*.pt`
- **Training data:** `data/train/*`, `data/val/*` (large image files)
- **OS files:** `Thumbs.db`, `.DS_Store`
- **Logs:** `*.log`, `runs/`

---

### Data Directories

---

#### `data/train/` — Training Images

Place color RGB images here (JPG, PNG, JPEG, BMP, TIFF, WebP). The dataset automatically converts them to Lab color space during training. Recommended sources: ImageNet subset, COCO, Places365.

#### `data/val/` — Validation Images

Optional. Place a separate set of color images here for per-epoch validation. Used to compute L1 loss and PSNR metrics and to select the best model checkpoint.

#### `checkpoints/` — Saved Model Weights

Training script saves:
- `netG_epoch_N.pth` / `netD_epoch_N.pth` — periodic checkpoints
- `netG_best.pth` / `netD_best.pth` — best model (lowest validation L1)
- `netG_final.pth` / `netD_final.pth` — final epoch model

The backend (`app.py`) loads `checkpoints/netG_best.pth` by default.

#### `test_data/` — Sample Test Images

Contains sample images for quick testing (e.g., `B&W_kholi.png`, `test.jpg`).

---

## Data Flow

```
 User uploads image (browser)
         │
         ▼
 frontend/script.js ──POST /colorize──► app.py (FastAPI)
         │                                  │
         │                           Extract L channel
         │                           Resize to 256×256
         │                                  │
         │                                  ▼
         │                           model.py (UNetGenerator)
         │                           Predict ab channels
         │                                  │
         │                           Resize ab to original size
         │                           Merge L + ab → Lab → RGB
         │                                  │
         ◄──────── PNG response ◄───────────┘
         │
    Display result + download link
```

## Training Flow

```
 data/train/ images
         │
         ▼
 dataset.py (ColorizationDataset)
 RGB → Lab → normalize L, ab
         │
         ▼
 train.py (training loop)
 ┌──────────────────────────┐
 │  Generator: L → fake_ab  │
 │  Discriminator:           │
 │    real = (L, ab)         │
 │    fake = (L, fake_ab)    │
 │  Loss: GAN + λ·L1        │
 │  LR Scheduler + AMP      │
 └──────────────────────────┘
         │
         ▼
 checkpoints/ (netG_best.pth, etc.)
```
