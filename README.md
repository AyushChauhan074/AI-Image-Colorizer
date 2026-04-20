# AI Image Colorizer

A deep learning web application that automatically colorizes black & white images using a **Pix2Pix GAN** architecture (U-Net Generator + PatchGAN Discriminator) trained in the **Lab color space**.

## Architecture

| Component | Description |
|---|---|
| **Generator** | U-Net with ResNet-18 encoder backbone (pretrained on ImageNet) |
| **Discriminator** | PatchGAN (classifies 70×70 overlapping patches) |
| **Color Space** | CIE Lab — model predicts `ab` channels from `L` (lightness) input |
| **Backend** | FastAPI REST API |
| **Frontend** | Vanilla JS + Tailwind CSS drag-and-drop UI |

## Project Structure

```
├── app.py              # FastAPI backend server
├── model.py            # Generator (U-Net) & Discriminator definitions
├── train.py            # GAN training script
├── dataset.py          # Dataset class (RGB → Lab conversion)
├── run_app.bat         # Windows launcher
├── run_app.sh          # Linux/macOS launcher
├── requirements.txt    # Python dependencies
├── Dockerfile          # Container deployment
├── frontend/
│   ├── index.html      # Main UI page
│   ├── script.js       # Frontend logic
│   └── style.css       # Custom styles
├── data/
│   ├── train/          # Training images (add your own)
│   └── val/            # Validation images
├── checkpoints/        # Saved model weights
└── test_data/          # Sample test images
```

## Setup

### Prerequisites
- Python 3.9+
- CUDA-capable GPU (recommended for training)

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd image_colorization

# Create virtual environment
python -m venv venv
source venv/bin/activate   # Linux/macOS
venv\Scripts\activate      # Windows

# Install dependencies
pip install -r requirements.txt
```

### Prepare Training Data

Place color images (JPG, PNG, JPEG, BMP, TIFF, WEBP) in `data/train/`. The dataset will automatically convert them to Lab color space during training.

Optionally place validation images in `data/val/`.

Recommended datasets:
- [ImageNet subset](https://image-net.org/)
- [COCO](https://cocodataset.org/)
- [Places365](http://places2.csail.mit.edu/)

## Training

```bash
python train.py --data_dir data/train --val_dir data/val --epochs 100 --batch_size 16 --lr 2e-4

# With mixed precision (faster, less VRAM)
python train.py --data_dir data/train --epochs 100 --batch_size 16 --amp
```

### Training Arguments

| Argument | Default | Description |
|---|---|---|
| `--data_dir` | `data/train` | Path to training images |
| `--val_dir` | `data/val` | Path to validation images |
| `--epochs` | `100` | Number of training epochs |
| `--batch_size` | `16` | Batch size |
| `--lr` | `2e-4` | Learning rate |
| `--lambda_L1` | `100.0` | L1 loss weight |
| `--amp` | `False` | Enable mixed-precision training |
| `--save_dir` | `checkpoints` | Directory to save model weights |
| `--save_every` | `10` | Save checkpoint every N epochs |

Checkpoints are saved to `checkpoints/` directory.

## Running the App

### Windows
```
run_app.bat
```

### Linux/macOS
```bash
chmod +x run_app.sh
./run_app.sh
```

### Manual
```bash
# Set port (optional, default 5500)
export PORT=5500  # Linux/macOS
set PORT=5500     # Windows

python -m uvicorn app:app --reload --host 0.0.0.0 --port 5500
```

Then open `frontend/index.html` in your browser (or visit `http://localhost:5500` — the frontend is served automatically).

## API

### POST `/colorize`

Upload an image and receive the colorized version.

```bash
curl -X POST "http://localhost:5500/colorize" \
  -F "file=@path/to/grayscale.jpg" \
  --output colorized.png
```

**Request:** `multipart/form-data` with `file` field  
**Response:** `image/png`

## Docker

```bash
docker build -t image-colorizer .
docker run -p 5500:5500 image-colorizer

# With GPU
docker run --gpus all -p 5500:5500 image-colorizer
```

## Tech Stack

- **PyTorch** — Deep learning framework
- **FastAPI** — Backend API
- **OpenCV** — Color space conversions (RGB ↔ Lab)
- **Tailwind CSS** — Frontend styling
- **Pix2Pix GAN** — Adversarial training paradigm

## License

MIT
