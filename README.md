# 🧠 U-Net Crack Segmentation using PyTorch

## 📌 Project Overview

This project implements a **U-Net Convolutional Neural Network** for **crack segmentation** using **PyTorch**. Unlike image classification or object detection, image segmentation predicts the exact pixel locations of cracks, making it suitable for industrial inspection, infrastructure monitoring, and automated defect analysis.

---

## 🎯 Objective

* Build a U-Net model from scratch using PyTorch.
* Train the model to segment crack regions from surface images.
* Generate binary masks indicating crack locations.
* Perform inference on unseen images using the trained model.

---

## 📂 Dataset Structure

```text
dataset/
│
├── train/
│   ├── images/
│   └── masks/
│
└── test/
    ├── images/
    └── masks/
```

Each image has a corresponding binary mask where:

* **White (1)** → Crack
* **Black (0)** → Background

---

## 🏗 Model Architecture

The U-Net architecture consists of:

### Encoder

* Double Convolution Blocks
* Max Pooling
* Feature Extraction

### Bottleneck

* Deep feature representation

### Decoder

* Transposed Convolution (Upsampling)
* Skip Connections
* Feature Concatenation
* Double Convolution Blocks

### Output Layer

* 1×1 Convolution
* Binary Segmentation Mask

---

## 🛠 Technologies Used

* Python
* PyTorch
* Torchvision
* Matplotlib
* PIL (Python Imaging Library)

---

## 📁 Project Files

```text
project-5_unet/

│── dataset/
│── dataset.py
│── train.py
│── predict.py
│── unet.py
│── README.md
│── requirements.txt
```

---

## 🚀 Training Details

* Framework: PyTorch
* Model: U-Net
* Loss Function: BCEWithLogitsLoss
* Optimizer: Adam
* Learning Rate: 0.0001
* Batch Size: 4
* Image Size: 224 × 224

---

## 📊 Workflow

```text
Input Image
      │
      ▼
Data Preprocessing
      │
      ▼
U-Net Encoder
      │
      ▼
Bottleneck
      │
      ▼
U-Net Decoder
      │
      ▼
Predicted Segmentation Mask
```

---

## 📷 Prediction Pipeline

The prediction script:

1. Loads the trained U-Net model.
2. Reads an input crack image.
3. Performs segmentation.
4. Generates a binary crack mask.
5. Displays the original image and predicted mask.

---

## 📈 Learning Outcomes

During this project, I learned:

* Image Segmentation
* U-Net Architecture
* Skip Connections
* Encoder–Decoder Networks
* Binary Segmentation
* Custom PyTorch Dataset Creation
* DataLoader Implementation
* Model Training
* Model Saving and Loading
* Inference on New Images

---

## 🔮 Future Improvements

* Train for more epochs to improve segmentation accuracy.
* Implement Dice Loss and IoU metrics.
* Apply data augmentation techniques.
* Deploy the model as a web application using Streamlit or Flask.
* Extend the model for multi-class segmentation tasks.

---

## 👨‍💻 Author

**Veluru Rohitha**

Final Year B.Tech – Electronics and Communication Engineering (VLSI)

Deep Learning | Computer Vision | PyTorch | AI/ML
