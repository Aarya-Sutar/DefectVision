import os
import cv2
import matplotlib.pyplot as plt

DATA_DIR = "data/neu/images"

def load_sample_images():
    classes = os.listdir(DATA_DIR)
    
    for cls in classes:
        cls_path = os.path.join(DATA_DIR, cls)
        images = os.listdir(cls_path)
        
        img_path = os.path.join(cls_path, images[0])
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        plt.imshow(img)
        plt.title(cls)
        plt.axis('off')
        plt.show()

if __name__ == "__main__":
    load_sample_images()