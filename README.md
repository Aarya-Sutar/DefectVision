# DefectVision

A deep learning-based surface defect detection system using semantic segmentation with UNet architecture. This project detects and classifies various types of surface defects on steel and industrial surfaces.

## 📋 Overview

DefectVision leverages convolutional neural networks (CNN) to identify and segment surface defects including crazing, inclusions, patches, pitted surfaces, rolled-in scales, and scratches. The system supports multiple datasets and provides both segmentation maps and classification capabilities.

## ✨ Features

- **Multi-dataset support**: NEU and Severstal datasets
- **UNet-based architecture**: Deep learning model for semantic segmentation
- **Multiple defect types**: Detects 6+ different surface defect categories
- **Data preprocessing**: Automated image loading and augmentation
- **Model evaluation**: Comprehensive testing and visualization tools
- **Training pipeline**: End-to-end training framework with loss monitoring

## 📊 Supported Datasets

### NEU Dataset
- **Defect Types**: 
  - Crazing
  - Inclusion
  - Patches
  - Pitted Surface
  - Rolled-in Scale
  - Scratches
- **Format**: XML annotations with images
- **Structure**: Training and validation splits

### Severstal Dataset
- **Format**: CSV annotations with train/test images
- **Use Case**: Steel surface defect detection

## 🗂️ Project Structure

```
DefectVision/
├── app/                          # Application modules
├── data/                          # Data storage
│   ├── neu/                       # NEU dataset
│   │   └── images/
│   │       ├── crazing/
│   │       ├── inclusion/
│   │       ├── patches/
│   │       ├── pitted_surface/
│   │       ├── rolled-in_scale/
│   │       └── scratches/
│   └── severstal/                 # Severstal dataset
│       ├── train.csv
│       ├── train_images/
│       └── test_images/
├── dataset/                       # Raw datasets
│   ├── archive (1)/               # Severstal raw data
│   └── neu dataset/               # NEU raw data
├── models/                        # Trained models
│   └── best_model.pth
├── notebooks/                     # Jupyter notebooks
├── outputs/                       # Generated outputs
├── src/                           # Source code
│   ├── data_loader.py             # Data loading utilities
│   ├── losses.py                  # Custom loss functions
│   ├── preprocess.py              # Data preprocessing
│   ├── severstal_dataset.py       # Severstal dataset loader
│   ├── severstal_loader.py        # Severstal data handling
│   ├── test_severstal_dataset.py  # Dataset tests
│   ├── test_unet.py               # Model tests
│   ├── train_segmentation.py      # Segmentation training
│   ├── train.py                   # Main training script
│   ├── unet.py                    # UNet model architecture
│   └── visualize_predictions.py   # Prediction visualization
├── model.pth                      # Pre-trained model
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## 🚀 Installation

### Prerequisites
- Python 3.8+
- pip or conda

### Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd DefectVision
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate    # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 📦 Dependencies

Core dependencies (see `requirements.txt` for full list):
- PyTorch
- torchvision
- numpy
- pandas
- scikit-image
- scikit-learn
- matplotlib
- opencv-python

## 💻 Usage

### Training

#### NEU Dataset
```bash
python src/train.py --dataset neu --epochs 100 --batch-size 32
```

#### Severstal Dataset
```bash
python src/train_segmentation.py --dataset severstal --epochs 50
```

### Evaluation

```bash
python src/test_unet.py --model models/best_model.pth
```

### Prediction & Visualization

```bash
python src/visualize_predictions.py --model model.pth --image-path <path-to-image>
```

### Data Preprocessing

```bash
python src/preprocess.py --dataset neu --output-dir data/processed
```

## 🧠 Model Architecture

**UNet** - A fully convolutional network designed for semantic segmentation with:
- Encoder path: Contracts spatial dimensions while increasing features
- Decoder path: Restores spatial resolution with skip connections
- Output: Pixel-wise segmentation masks

**Key Features**:
- Skip connections for better gradient flow
- Symmetrical architecture
- Suitable for medical and industrial image segmentation

## 📈 Performance

*To be updated with actual results*

| Model | Dataset | Accuracy | IoU | Precision | Recall |
|-------|---------|----------|-----|-----------|--------|
| UNet | NEU | - | - | - | - |
| UNet | Severstal | - | - | - | - |

## 🔍 Defect Classes

1. **Crazing**: Surface cracks in a web-like pattern
2. **Inclusion**: Foreign material embedded in the surface
3. **Patches**: Unwanted surface patches or coatings
4. **Pitted Surface**: Small holes or pits in the surface
5. **Rolled-in Scale**: Scale that has been rolled into the surface
6. **Scratches**: Linear surface damage

## 🛠️ Development

### Running Tests

```bash
python -m pytest src/
```

### Data Exploration

Jupyter notebooks in the `notebooks/` directory provide detailed exploratory data analysis and model experimentation.

## 📝 Configuration

Key training parameters can be modified in the training scripts:
- `epochs`: Number of training epochs
- `batch_size`: Batch size for training
- `learning_rate`: Initial learning rate
- `optimizer`: Adam or SGD
- `loss_function`: CrossEntropyLoss or custom losses

## 🐛 Troubleshooting

### CUDA Out of Memory
- Reduce `batch_size`
- Use gradient accumulation
- Enable mixed precision training

### Poor Model Performance
- Check data preprocessing
- Verify class balance in datasets
- Increase training epochs
- Adjust learning rate

### Data Loading Issues
- Verify dataset paths in configuration
- Check image file formats (PNG, JPG supported)
- Ensure annotation files are properly formatted

## 📚 References

- [UNet Paper](https://arxiv.org/abs/1505.04597)
- [NEU Dataset](http://faculty.neu.edu.cn/yunhyan/NEU_surface_defect_database.html)
- [Severstal Dataset](https://www.kaggle.com/competitions/severstal-steel-defect-detection)
- PyTorch Documentation: https://pytorch.org/docs/

## 📄 License

*To be specified*

## 👥 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## ❓ FAQ

**Q: What are the minimum hardware requirements?**
A: GPU with at least 2GB VRAM is recommended. CPU training is possible but significantly slower.

**Q: Can I use my own dataset?**
A: Yes! See `src/data_loader.py` to implement a custom dataset loader.

**Q: How do I improve model accuracy?**
A: Try data augmentation, adjust hyperparameters, collect more data, or use ensemble methods.

## 📧 Contact

For questions or issues, please open an issue on the repository.

---

**Last Updated**: April 21, 2026
**Status**: Active Development
