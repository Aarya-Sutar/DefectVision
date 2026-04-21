import torch
import pandas as pd
import matplotlib.pyplot as plt
import cv2

from src.unet import UNet
from src.severstal_dataset import SeverstalDataset

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load data
df = pd.read_csv("data/severstal/train.csv")
df = df.iloc[:200]

dataset = SeverstalDataset(df, "data/severstal/train_images")

# Load model
model = UNet(n_classes=5)
model.load_state_dict(torch.load("model.pth"))  # we will fix this if needed
model.to(device)
model.eval()

# Get sample
image, mask = dataset[0]

with torch.no_grad():
    input_img = image.unsqueeze(0).to(device)
    output = model(input_img)

    pred = torch.argmax(output, dim=1).squeeze().cpu().numpy()

# Convert image for display
img_np = image.permute(1, 2, 0).numpy()

# Plot
plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.imshow(img_np)
plt.title("Image")

plt.subplot(1,3,2)
plt.imshow(mask)
plt.title("Ground Truth")

plt.subplot(1,3,3)
plt.imshow(pred)
plt.title("Prediction")

plt.show()