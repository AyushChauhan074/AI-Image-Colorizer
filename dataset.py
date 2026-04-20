import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import cv2
import torch
import logging

logger = logging.getLogger(__name__)

# Supported image extensions
SUPPORTED_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp')


class ColorizationDataset(Dataset):
    """
    Dataset that loads RGB images, converts to CIE Lab color space,
    and returns normalized L and ab channels.

    L  is normalized to [-1,  1]  (from [0, 100])
    ab is normalized to [-1,  1]  (from ~[-110, 110])
    """

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = sorted([
            os.path.join(root_dir, x)
            for x in os.listdir(root_dir)
            if x.lower().endswith(SUPPORTED_EXTENSIONS)
        ])
        if len(self.image_paths) == 0:
            logger.warning(f"No images found in {root_dir} with extensions {SUPPORTED_EXTENSIONS}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]

        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            logger.warning(f"Skipping corrupt image {img_path}: {e}")
            # Return a random valid index instead of crashing
            return self.__getitem__((idx + 1) % len(self))

        if self.transform:
            img = self.transform(img)

        img = np.array(img)

        # Convert RGB to Lab using OpenCV
        # Ensure input is float32 in range [0, 1] for consistent Lab conversion
        img_float = img.astype(np.float32) / 255.0
        img_lab = cv2.cvtColor(img_float, cv2.COLOR_RGB2Lab)

        # L channel is roughly [0, 100], a and b are roughly [-128, 127]
        # Normalize to [-1, 1]
        L = img_lab[:, :, 0]
        ab = img_lab[:, :, 1:]

        L = (L / 50.0) - 1.0   # [0, 100] -> [-1, 1]
        ab = ab / 110.0         # ~[-110, 110] -> [-1, 1]

        # To Tensor: (H, W, C) -> (C, H, W)
        L = torch.from_numpy(L).unsqueeze(0).float()    # (1, H, W)
        ab = torch.from_numpy(ab).permute(2, 0, 1).float()  # (2, H, W)

        return {'L': L, 'ab': ab}


def get_train_val_datasets(train_dir, val_dir=None, image_size=256, augment=True):
    """
    Helper to create training and (optionally) validation datasets.

    If val_dir is not provided or doesn't exist, returns None for val_dataset.
    """
    train_transforms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        *([transforms.RandomHorizontalFlip()] if augment else []),
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
    ])

    train_dataset = ColorizationDataset(train_dir, transform=train_transforms)

    val_dataset = None
    if val_dir and os.path.isdir(val_dir):
        val_dataset = ColorizationDataset(val_dir, transform=val_transforms)
        if len(val_dataset) == 0:
            val_dataset = None

    return train_dataset, val_dataset


if __name__ == "__main__":
    # Test Dataset
    if not os.path.exists("test_data"):
        os.makedirs("test_data")
        dummy = Image.new('RGB', (256, 256), color='red')
        dummy.save("test_data/test.jpg")

    transform = transforms.Resize((256, 256))
    dataset = ColorizationDataset("test_data", transform=transform)
    item = dataset[0]

    print(f"L shape: {item['L'].shape}, Range: [{item['L'].min():.2f}, {item['L'].max():.2f}]")
    print(f"ab shape: {item['ab'].shape}, Range: [{item['ab'].min():.2f}, {item['ab'].max():.2f}]")
