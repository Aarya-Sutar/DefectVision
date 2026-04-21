import torch
from torch.utils.data import Dataset
import pandas as pd
import cv2
import numpy as np

from src.severstal_loader import rle_decode, build_mask

class SeverstalDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df
        self.img_dir = img_dir
        self.image_ids = df["ImageId"].unique()
        self.transform = transform

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]

        # Load image
        img_path = f"{self.img_dir}/{image_id}"
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Build mask
        mask = build_mask(image_id, self.df)

        image = cv2.resize(image, (512, 128))
        mask = cv2.resize(mask, (512, 128), interpolation=cv2.INTER_NEAREST)

        # Convert to tensor
        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0
        mask = torch.tensor(mask, dtype=torch.long)

        return image, mask