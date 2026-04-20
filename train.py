import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import torchvision.transforms as transforms
from model import UNetGenerator, PatchDiscriminator
from dataset import get_train_val_datasets
import argparse
import os
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def compute_psnr(pred, target):
    """Peak Signal-to-Noise Ratio between predicted and target ab channels."""
    mse = torch.mean((pred - target) ** 2).item()
    if mse == 0:
        return float('inf')
    return 10 * torch.log10(torch.tensor(4.0 / mse)).item()  # max range is 2 ([-1,1])


@torch.no_grad()
def validate(netG, val_loader, criterion_L1, device):
    """Run validation and return average L1 loss and PSNR."""
    netG.eval()
    total_l1 = 0.0
    total_psnr = 0.0
    count = 0

    for data in val_loader:
        L = data['L'].to(device)
        ab = data['ab'].to(device)
        fake_ab = netG(L)
        total_l1 += criterion_L1(fake_ab, ab).item()
        total_psnr += compute_psnr(fake_ab, ab)
        count += 1

    netG.train()
    if count == 0:
        return 0.0, 0.0
    return total_l1 / count, total_psnr / count


def train(opt):
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Create checkpoint directory
    os.makedirs(opt.save_dir, exist_ok=True)

    # Dataset & Loader (augmentation is enabled by default via get_train_val_datasets)
    train_dir = opt.data_dir
    if not os.path.exists(train_dir):
        logger.warning(
            f"Data directory '{train_dir}' not found. Creating dummy data for demonstration. "
            "Train on a real dataset (ImageNet, COCO, Places365) for meaningful results."
        )
        os.makedirs(train_dir, exist_ok=True)
        from PIL import Image
        for i in range(10):
            Image.new('RGB', (256, 256), color=(i * 25, 100, 200 - i * 15)).save(
                os.path.join(train_dir, f"dummy_{i}.jpg")
            )

    train_dataset, val_dataset = get_train_val_datasets(
        train_dir, val_dir=opt.val_dir, image_size=256, augment=True
    )
    dataloader = DataLoader(train_dataset, batch_size=opt.batch_size, shuffle=True, num_workers=2, pin_memory=True)

    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(val_dataset, batch_size=opt.batch_size, shuffle=False, num_workers=2, pin_memory=True)
        logger.info(f"Validation set: {len(val_dataset)} images")

    logger.info(f"Training set: {len(train_dataset)} images | Batch size: {opt.batch_size} | Epochs: {opt.epochs}")

    # Models
    netG = UNetGenerator().to(device)
    netD = PatchDiscriminator().to(device)

    # Loss functions
    criterion_GAN = nn.BCEWithLogitsLoss()
    criterion_L1 = nn.L1Loss()

    # Optimizers
    optimizer_G = optim.Adam(netG.parameters(), lr=opt.lr, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(netD.parameters(), lr=opt.lr, betas=(0.5, 0.999))

    # Learning rate schedulers — linear decay to 0 over the second half of training
    def lambda_rule(epoch):
        decay_start = opt.epochs // 2
        if epoch < decay_start:
            return 1.0
        return 1.0 - (epoch - decay_start) / (opt.epochs - decay_start + 1)

    scheduler_G = optim.lr_scheduler.LambdaLR(optimizer_G, lr_lambda=lambda_rule)
    scheduler_D = optim.lr_scheduler.LambdaLR(optimizer_D, lr_lambda=lambda_rule)

    # Mixed precision scaler
    use_amp = opt.amp and device.type == "cuda"
    scaler = GradScaler(enabled=use_amp)
    if use_amp:
        logger.info("Mixed-precision training (AMP) enabled")

    # Training Loop
    logger.info("Starting Training Loop...")
    best_val_l1 = float('inf')

    for epoch in range(opt.epochs):
        netG.train()
        netD.train()
        epoch_loss_G = 0.0
        epoch_loss_D = 0.0

        for i, data in enumerate(dataloader):
            L = data['L'].to(device)    # (B, 1, 256, 256)
            ab = data['ab'].to(device)  # (B, 2, 256, 256)

            # ------------------
            #  Train Generator
            # ------------------
            optimizer_G.zero_grad()

            with autocast(enabled=use_amp):
                fake_ab = netG(L)

                # GAN Loss: D(L + fake_ab) -> Real (1)
                fake_img = torch.cat((L, fake_ab), 1)
                pred_fake = netD(fake_img)
                target_real = torch.ones_like(pred_fake)
                loss_GAN = criterion_GAN(pred_fake, target_real)

                # L1 Loss
                loss_L1 = criterion_L1(fake_ab, ab) * opt.lambda_L1

                loss_G = loss_GAN + loss_L1

            scaler.scale(loss_G).backward()
            scaler.step(optimizer_G)

            # ---------------------
            #  Train Discriminator
            # ---------------------
            optimizer_D.zero_grad()

            with autocast(enabled=use_amp):
                # Real loss
                real_img = torch.cat((L, ab), 1)
                pred_real = netD(real_img)
                target_real = torch.ones_like(pred_real)
                loss_real = criterion_GAN(pred_real, target_real)

                # Fake loss (detach to avoid backprop through G)
                fake_img = torch.cat((L, fake_ab.detach()), 1)
                pred_fake = netD(fake_img)
                target_fake = torch.zeros_like(pred_fake)
                loss_fake = criterion_GAN(pred_fake, target_fake)

                loss_D = (loss_real + loss_fake) * 0.5

            scaler.scale(loss_D).backward()
            scaler.step(optimizer_D)
            scaler.update()

            epoch_loss_G += loss_G.item()
            epoch_loss_D += loss_D.item()

            # Log every 10 batches
            if i % 10 == 0:
                logger.info(
                    f"[Epoch {epoch+1}/{opt.epochs}] [Batch {i}/{len(dataloader)}] "
                    f"[D: {loss_D.item():.4f}] [G: {loss_G.item():.4f}] "
                    f"[LR: {scheduler_G.get_last_lr()[0]:.6f}]"
                )

        # Step schedulers
        scheduler_G.step()
        scheduler_D.step()

        # Epoch summary
        avg_G = epoch_loss_G / max(len(dataloader), 1)
        avg_D = epoch_loss_D / max(len(dataloader), 1)
        logger.info(f"Epoch {epoch+1}/{opt.epochs} — Avg Loss G: {avg_G:.4f}, Avg Loss D: {avg_D:.4f}")

        # Validation
        if val_loader is not None:
            val_l1, val_psnr = validate(netG, val_loader, criterion_L1, device)
            logger.info(f"  Validation — L1: {val_l1:.4f}, PSNR: {val_psnr:.2f} dB")

            # Save best model
            if val_l1 < best_val_l1:
                best_val_l1 = val_l1
                torch.save(netG.state_dict(), os.path.join(opt.save_dir, "netG_best.pth"))
                torch.save(netD.state_dict(), os.path.join(opt.save_dir, "netD_best.pth"))
                logger.info(f"  Saved best model (val L1: {val_l1:.4f})")

        # Save periodic checkpoints
        if (epoch + 1) % opt.save_every == 0 or (epoch + 1) == opt.epochs:
            torch.save(netG.state_dict(), os.path.join(opt.save_dir, f"netG_epoch_{epoch+1}.pth"))
            torch.save(netD.state_dict(), os.path.join(opt.save_dir, f"netD_epoch_{epoch+1}.pth"))
            logger.info(f"  Checkpoint saved at epoch {epoch+1}")

    # Always save final model
    torch.save(netG.state_dict(), os.path.join(opt.save_dir, "netG_final.pth"))
    torch.save(netD.state_dict(), os.path.join(opt.save_dir, "netD_final.pth"))
    logger.info(f"Training complete. Final model saved to {opt.save_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Image Colorization GAN")
    parser.add_argument("--data_dir", type=str, default="data/train", help="Path to training images")
    parser.add_argument("--val_dir", type=str, default="data/val", help="Path to validation images")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--lambda_L1", type=float, default=100.0, help="Weight for L1 loss")
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--save_every", type=int, default=10, help="Save checkpoint every N epochs")
    parser.add_argument("--amp", action="store_true", help="Enable mixed-precision training (AMP)")
    opt = parser.parse_args()

    train(opt)
