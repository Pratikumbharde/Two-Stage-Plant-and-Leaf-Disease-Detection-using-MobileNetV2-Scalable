🌿 Leaf Disease Detection using Deep Learning Two-Stage CNN Pipeline (Plant → Disease)

📌 Project Overview

This project implements a two-stage deep learning pipeline for automatic leaf disease detection using images captured via upload or webcam.

Instead of using a single large model, the system is designed in a modular and scalable way:

Stage-1: Identifies the plant species from a leaf image

Stage-2: Performs crop-specific disease classification (currently implemented for Apple)

The project is deployed as a Streamlit web application supporting both image upload and webcam capture.

🎯 Motivation

Single-stage disease classifiers often suffer from:

Inter-crop confusion

Poor scalability when adding new plants

Large, hard-to-maintain class spaces

This project solves those issues by adopting a system-level ML design, similar to real-world AI pipelines.

🧠 System Architecture
Input Image
     ↓
Stage-1 CNN (Plant Classifier)
     ↓
If Plant == Apple
     ↓
Stage-2 CNN (Apple Disease Classifier)
     ↓
Final Prediction + Confidence

🧪 Models Used
🔹 Backbone

MobileNetV2 (pretrained on ImageNet)

Chosen for:

Lightweight architecture

Fast inference

Good performance on small datasets

🔹 Learning Strategy

Transfer Learning

Two-phase training

Phase 1: Feature extraction (base model frozen)

Phase 2: Fine-tuning top layers with low learning rate

📂 Dataset Structure
Stage-1: Plant Classification

All disease variants of a crop are merged into one plant folder.

Dataset/stage1/
├── train/
│   ├── Apple/
│   ├── Grape/
│   ├── Tomato/
│   └── Corn/
├── val/
│   ├── Apple/
│   ├── Grape/
│   ├── Peach/
│   └── Raspberry/

Stage-2: Apple Disease Classification
Dataset/stage2/
├── train/
│   ├── Apple_leaf/
│   ├── Apple_rust_leaf/
│   └── Apple_Scab_Leaf/
├── val/
│   ├── Apple_leaf/
│   ├── Apple_rust_leaf/
│   └── Apple_Scab_Leaf/

📊 Results
✅ Stage-1: Plant Classification

Training Accuracy: ~80%

Validation Accuracy: ~71%

✅ Stage-2: Apple Disease Classification

Training Accuracy: ~89%

Validation Accuracy: ~72–75%

Performance is realistic given the limited real-world dataset size.

📈 Evaluation Techniques

Accuracy & loss curves

Confusion matrix for disease classification

Manual error analysis on misclassified samples

Most misclassifications occur between visually similar diseases (e.g., rust vs scab).

🌐 Web Application (Streamlit)
Features:

📤 Image upload

📸 Webcam capture

🌿 Plant prediction with confidence

🍎 Disease prediction (Apple only)

🧠 Two-stage inference logic

Run Locally:
pip install -r requirements.txt
streamlit run app.py

🛠️ Tech Stack

Python

TensorFlow / Keras

MobileNetV2

OpenCV

Streamlit

NumPy, Matplotlib, Scikit-learn

🎓 Key Learnings

Importance of correct preprocessing (RGB, preprocess_input)

Why class order consistency matters in deep learning

Practical use of two-stage ML pipelines

Debugging real ML issues beyond just accuracy

Building demo-ready ML applications

🚀 Future Improvements

Add disease classifiers for other crops

Confidence thresholding for predictions

Cloud deployment (Streamlit Cloud / Docker)


Larger and more diverse datasets

👤 Author

Pratik Kumbharde
B.Tech Computer Engineering


⭐ Final Note

This project focuses not just on model accuracy, but on clean system design, scalability, and real-world usability, making it suitable for academic evaluation as well as industry interviews.#

