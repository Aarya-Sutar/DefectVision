# DefectVision

Deep learning project for surface defect detection using semantic segmentation (UNet).

## 📌 Current Status

This repository currently contains the core codebase for training and evaluating a UNet-based segmentation model.
Datasets, trained models, and outputs are **not included** in this repo.

---

## 🗂️ Project Structure

```
DefectVision/
├── src/                     # Core source code
│   ├── data_loader.py
│   ├── losses.py
│   ├── preprocess.py
│   ├── severstal_dataset.py
│   ├── severstal_loader.py
│   ├── test_severstal_dataset.py
│   ├── test_unet.py
│   ├── train_segmentation.py
│   ├── train.py
│   ├── unet.py
│   └── visualize_predictions.py
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 🧠 Model

* Architecture: **UNet**
* Task: **Semantic Segmentation**
* Use case: Industrial surface defect detection

---

## ⚙️ Setup

```bash
git clone https://github.com/<your-username>/DefectVision.git
cd DefectVision

python -m venv venv
venv\Scripts\activate   # Windows

pip install -r requirements.txt
```

---

## 🚀 Usage

### Train model

```bash
python src/train.py
```

### Train (Severstal pipeline)

```bash
python src/train_segmentation.py
```

### Test model

```bash
python src/test_unet.py
```

### Visualize predictions

```bash
python src/visualize_predictions.py
```

---

## 📦 Datasets

Datasets are not included in this repository.

You are expected to:

* Download datasets manually (e.g. NEU, Severstal)
* Place them in a local `data/` directory
* Update paths inside scripts if needed

---

## 📌 Notes

* `data/`, `models/`, and `outputs/` are intentionally excluded via `.gitignore`
* Large files (datasets, `.pth` models) are not pushed to GitHub

---

## 📄 License

To be added.
