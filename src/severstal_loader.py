import numpy as np

def rle_decode(mask_rle, shape=(256, 1600)):
    """
    mask_rle: string (start length)
    shape: (height, width)
    """
    s = mask_rle.split()
    starts, lengths = [np.asarray(x, dtype=int) for x in (s[0::2], s[1::2])]

    starts -= 1
    ends = starts + lengths

    img = np.zeros(shape[0]*shape[1], dtype=np.uint8)

    for start, end in zip(starts, ends):
        img[start:end] = 1

    return img.reshape(shape)  # transpose is important

import pandas as pd
import cv2
import matplotlib.pyplot as plt

df = pd.read_csv("data/severstal/train.csv")

# pick a row WITH mask
row = df[df["EncodedPixels"].notnull()].iloc[0]

image_id = row["ImageId"]
rle = row["EncodedPixels"]
class_id = row["ClassId"]

# load image
img = cv2.imread(f"data/severstal/train_images/{image_id}")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# decode mask
mask = rle_decode(rle)

# # show
# plt.figure(figsize=(10,5))

# plt.subplot(1,2,1)
# plt.imshow(img)
# plt.title("Image")

# plt.subplot(1,2,2)
# plt.imshow(mask, cmap='gray')
# plt.title("Mask")

# plt.show()
grouped = df.groupby("ImageId")
def build_mask(image_id, df):
    rows = df[df["ImageId"] == image_id]

    mask = np.zeros((256, 1600), dtype=np.uint8)

    for _, row in rows.iterrows():
        if pd.isna(row["EncodedPixels"]):
            continue

        class_id = int(row["ClassId"])
        rle = row["EncodedPixels"]

        decoded = rle_decode(rle)

        mask[decoded == 1] = class_id

    return mask

image_id = df["ImageId"].iloc[0]

img = cv2.imread(f"data/severstal/train_images/{image_id}")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

mask = build_mask(image_id, df)

plt.figure(figsize=(15,5))

plt.subplot(1,2,1)
plt.imshow(img)
plt.title("Image")

plt.subplot(1,2,2)
plt.imshow(mask)
plt.title("Multi-Class Mask")

plt.show()