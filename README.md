#  Leaf Disease Classification using CNN

This project implements a **Convolutional Neural Network (CNN)** using **TensorFlow and Keras** to automatically classify plant leaf diseases from images. The model is trained to identify three common diseases affecting crops, helping in early detection and better crop management.

---

##  Diseases Classified
The model classifies leaf images into the following three categories:
- **Corn (Maize) – Common Rust**
- **Potato – Early Blight**
- **Tomato – Bacterial Spot**

---

## Model Overview
- Input Image Size: `256 × 256 × 3`
- Architecture: Custom CNN
- Loss Function: `Sparse Categorical Crossentropy`
- Optimizer: `Adam`
- Output Layer: `Softmax (3 classes)`

---

##  Performance
After training for **15 epochs**, the model achieved:
- **Training Accuracy:** 100%
- **Validation Accuracy:** 98.33%
- <img width="444" height="71" alt="image" src="https://github.com/user-attachments/assets/bb6c94fe-355f-4a3f-89d6-0ece2d1f6dcc" />

- <img width="460" height="387" alt="image" src="https://github.com/user-attachments/assets/27968d8f-6d90-4f66-b7a5-d350cca17dbe" />


These results indicate strong learning and good generalization on unseen data.

---


> ⚠️ **Note:** Dataset images are not included in this repository due to size limitations.



