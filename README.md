# 🩺 Melanoma Detection System using CNN (ResNet18)

## 📌 Overview
This project is a deep learning-based system designed to detect melanoma (skin cancer) from images. It uses Convolutional Neural Networks (CNN) with Transfer Learning (ResNet18) to classify images as benign or malignant.

---

## 🎯 Objectives
- Build an accurate melanoma detection model
- Use CNN for image classification
- Implement transfer learning for improved performance
- Provide real-time prediction using a user interface
- Add explainability using Grad-CAM

---

## 🧠 Methodology

### 1. Data Preprocessing
- Images resized to 224x224
- Converted to tensor format
- Dataset structured into train and test folders

### 2. Model Used
- ResNet18 (pretrained on ImageNet)
- Final fully connected layer modified for binary classification

### 3. Training
- Loss Function: CrossEntropyLoss
- Optimizer: Adam
- Epochs: 5
- Frozen pretrained layers to reduce training time

### 4. Evaluation
- Accuracy score
- Confusion matrix
- Classification report (Precision, Recall, F1-score)

### 5. Prediction
- Single image prediction
- Confidence score using Softmax

### 6. Explainability
- Grad-CAM used to visualize important regions in image

---

## 🗂️ Project Structure
melanoma_detection/
│
├── data/
├── models/
├── outputs/
├── src/
├── app/
├── requirements.txt
└── README.md


---

## 🚀 How to Run

### Step 1: Install dependencies

pip install -r requirements.txt


### Step 2: Train the model

python src/train.py


### Step 3: Evaluate the model

python src/test.py


### Step 4: Run the application

streamlit run app/app.py


---

## 📊 Results
- Model achieves good classification performance
- Confusion matrix used for evaluation
- Grad-CAM highlights important regions in the image

---

## 💡 Features
- CNN-based classification
- Transfer learning using ResNet18
- Confidence score output
- Explainable AI (Grad-CAM)
- Interactive UI using Streamlit

---

## 🔮 Future Enhancements
- Deploy using FastAPI
- Add multi-class classification
- Improve accuracy using ResNet50
- Integrate medical report generation

---

## 👨‍💻 Technologies Used
- Python
- PyTorch
- Streamlit
- OpenCV
- Scikit-learn


