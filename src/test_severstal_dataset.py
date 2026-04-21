import pandas as pd
from src.severstal_dataset import SeverstalDataset

df = pd.read_csv("data/severstal/train.csv")

dataset = SeverstalDataset(df, "data/severstal/train_images")

image, mask = dataset[0]

print("Image shape:", image.shape)
print("Mask shape:", mask.shape)
print("Unique mask values:", mask.unique())