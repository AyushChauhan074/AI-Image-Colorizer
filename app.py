import os
import io
import logging

import numpy as np
import cv2
import torch
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from model import UNetGenerator

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")
CHECKPOINT_PATH = os.getenv("CHECKPOINT_PATH", "checkpoints/netG_best.pth")
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "10"))
PORT = int(os.getenv("PORT", "5500"))

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/bmp", "image/tiff", "image/webp"}

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(title="AI Image Colorizer API")

# CORS — configurable via ALLOWED_ORIGINS env var (default: * for dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNetGenerator().to(device)
model.eval()

# Load trained weights if available
if os.path.isfile(CHECKPOINT_PATH):
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True))
    logger.info(f"Loaded model weights from {CHECKPOINT_PATH}")
else:
    logger.warning(
        f"No checkpoint found at '{CHECKPOINT_PATH}'. "
        "Serving with randomly-initialized weights. Train a model first or set CHECKPOINT_PATH."
    )

# ---------------------------------------------------------------------------
# Serve frontend static files
# ---------------------------------------------------------------------------
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "frontend")
if os.path.isdir(FRONTEND_DIR):
    # Mounted at /frontend — access via http://localhost:PORT/frontend/index.html
    # Also provide a root redirect for convenience
    app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    logger.info(f"Serving frontend from {FRONTEND_DIR}")

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/")
async def root():
    """Redirect root to the frontend UI."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/frontend/index.html")


@app.post("/colorize")
async def colorize(file: UploadFile = File(...)):
    """
    Accept an image upload, predict ab color channels, and return a colorized PNG.
    """
    # --- Input validation ---
    if file.content_type and file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file.content_type}'. Allowed: {', '.join(ALLOWED_CONTENT_TYPES)}",
        )

    contents = await file.read()

    # File size check
    if len(contents) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size is {MAX_FILE_SIZE_MB} MB.",
        )

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode image. File may be corrupt.")

    try:
        # --- Preprocess ---
        img = np.array(image)
        img_float = img.astype(np.float32) / 255.0
        img_lab = cv2.cvtColor(img_float, cv2.COLOR_RGB2Lab)

        # Normalize L channel to [-1, 1]
        L = img_lab[:, :, 0]
        L_tensor = (L / 50.0) - 1.0
        L_tensor = torch.from_numpy(L_tensor).unsqueeze(0).unsqueeze(0).float().to(device)

        # Resize for model (expects 256×256)
        L_resized = torch.nn.functional.interpolate(L_tensor, size=(256, 256), mode='bilinear', align_corners=True)

        # --- Inference ---
        with torch.no_grad():
            ab_predicted = model(L_resized)

        # Resize prediction back to original spatial size
        ab_predicted = torch.nn.functional.interpolate(
            ab_predicted, size=(img.shape[0], img.shape[1]), mode='bilinear', align_corners=True
        )

        # --- Postprocess ---
        ab_predicted = ab_predicted.squeeze(0).cpu().numpy().transpose(1, 2, 0)  # (H, W, 2)
        ab_denorm = ab_predicted * 110.0  # reverse normalization

        # Use original L for best structural detail
        Lab_final = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.float32)
        Lab_final[:, :, 0] = img_lab[:, :, 0]  # original L channel [0, 100]
        Lab_final[:, :, 1:] = ab_denorm

        rgb_final = cv2.cvtColor(Lab_final, cv2.COLOR_Lab2RGB)
        rgb_final = (rgb_final * 255).clip(0, 255).astype(np.uint8)

        # --- Return as PNG ---
        res_image = Image.fromarray(rgb_final)
        img_byte_arr = io.BytesIO()
        res_image.save(img_byte_arr, format='PNG')
        return Response(content=img_byte_arr.getvalue(), media_type="image/png")

    except Exception as e:
        logger.error(f"Colorization failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal error during colorization. Check server logs.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)
