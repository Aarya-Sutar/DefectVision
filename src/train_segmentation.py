import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
import time
from src.unet import UNet
from src.severstal_dataset import SeverstalDataset
from src.losses import DiceLoss

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load data
df = pd.read_csv("data/severstal/train.csv")
df = df.iloc[:500]

dataset = SeverstalDataset(df, "data/severstal/train_images")

train_loader = DataLoader(dataset, batch_size=2, shuffle=True)

# Model
model = UNet(n_classes=5).to(device)

# Loss
ce_loss = nn.CrossEntropyLoss()
dice_loss = DiceLoss()

# Optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

EPOCHS = 3  # keep small for now

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    start_time = time.time()

    for i, (images, masks) in enumerate(train_loader):
        if i % 10 == 0:
            print(f"Epoch {epoch+1}, Batch {i}, Time: {time.time() - start_time:.2f}s")
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss_ce = ce_loss(outputs, masks)
        loss_dice = dice_loss(outputs, masks)

        loss = loss_ce + loss_dice

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")
torch.save(model.state_dict(), "model.pth")