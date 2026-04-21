from src.unet import UNet
import torch

model = UNet(n_classes=5)

x = torch.randn(1, 3, 256, 1600)
y = model(x)
