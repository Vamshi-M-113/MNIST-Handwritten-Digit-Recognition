# 🔢 MNIST Handwritten Digit Recognition

A Machine Learning and Deep Learning project that recognizes handwritten digits from 0 to 9 using the MNIST dataset. The project implements K-Nearest Neighbors (KNN) and Convolutional Neural Network (CNN) models to classify handwritten digit images.

## 🚀 Project Demo

👉 https://mnist-handwritten-digit-recognition-hevglkl5w8q8ke6xasoy7j.streamlit.app/

## 📌 Project Overview

This project focuses on building a Handwritten Digit Recognition system using Machine Learning and Deep Learning techniques.

The MNIST dataset contains grayscale images of handwritten digits from 0 to 9. The models learn patterns from these images and predict the digit represented in a new image.

The project covers an end-to-end image classification workflow:

Dataset Loading → Data Understanding → Image Preprocessing → KNN Model → CNN Model → Model Evaluation → Digit Prediction → Streamlit Deployment

## 🎯 Objective

The main objective is to develop a system that can recognize handwritten digits and classify each image into one of the following classes:

0️⃣ Zero  
1️⃣ One  
2️⃣ Two  
3️⃣ Three  
4️⃣ Four  
5️⃣ Five  
6️⃣ Six  
7️⃣ Seven  
8️⃣ Eight  
9️⃣ Nine

The project will also test the models using custom handwritten digit images with different writing styles.

## 🛠️ Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- TensorFlow / Keras
- OpenCV
- Jupyter Notebook
- Streamlit

## 🖼️ MNIST Dataset

The MNIST dataset is used to train and evaluate the handwritten digit recognition models.

### Dataset Information

- Total Images: 70,000
- Training Images: 60,000
- Testing Images: 10,000
- Image Size: 28 × 28 pixels
- Image Type: Grayscale
- Number of Classes: 10 (Digits 0–9)

Each image contains a handwritten digit represented by pixel intensity values.

## 🧹 Image Preprocessing

The images are preprocessed before being passed to the Machine Learning models.

### Preprocessing Steps

- Understand the image dimensions and pixel values
- Normalize pixel values
- Reshape images according to model requirements
- Flatten images for KNN
- Prepare image tensors for CNN
- Process custom handwritten images for prediction

## 🤖 Machine Learning Model – KNN

K-Nearest Neighbors (KNN) is the first classification algorithm implemented in this project.

KNN predicts a digit by comparing a new image with previously learned training images and identifying its nearest neighbors.

### KNN Workflow

- Prepare and flatten the training images
- Train the KNN classifier
- Predict handwritten digits
- Evaluate model performance
- Test with custom handwritten images

## 🧠 Deep Learning Model – CNN

Convolutional Neural Network (CNN) is implemented to improve handwritten digit recognition by learning important image features.

CNN automatically learns patterns such as edges, curves, shapes, and other visual features from handwritten digit images.

### CNN Architecture

- Convolutional Layer
- ReLU Activation
- Max Pooling Layer
- Flatten Layer
- Fully Connected Dense Layers
- Output Layer with 10 classes

The CNN model predicts the probability of each digit from 0 to 9.

## 📊 Model Evaluation

Both KNN and CNN models will be evaluated using appropriate classification metrics.

Evaluation Metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

The performance of KNN and CNN will be compared to understand which model performs better on handwritten digit recognition.

## 🔍 Custom Image Prediction

The trained models will also be tested using our own handwritten digit images.

Users will be able to provide handwritten digit images, and the system will predict the corresponding digit.

The image preprocessing pipeline will handle image resizing, grayscale conversion, pixel normalization, and other necessary transformations.

## 🌐 Streamlit Application

A Streamlit web application will be developed to provide an interactive interface for handwritten digit recognition.

### Users will be able to:

- Upload handwritten digit images
- Preview the uploaded image
- Predict the handwritten digit
- View the model prediction
- Test different handwritten digit images

### Application Workflow

User uploads handwritten digit image  
↓  
Image preprocessing  
↓  
Image resizing and normalization  
↓  
Trained KNN / CNN model  
↓  
Digit prediction  
↓  
Predicted digit (0–9)

## 📁 Project Structure

```text
MNIST-Handwritten-Digit-Recognition/
│
├── MNIST_Digit_Recognition.ipynb
├── app.py
├── requirements.txt
│
├── models/
│   ├── knn_model.pkl
│   └── cnn_model.keras
│
├── test_images/
│
├── README.md
└── .gitignore
```

## ⚙️ Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Move into the project directory:

```bash
cd MNIST-Handwritten-Digit-Recognition
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Project

Open Jupyter Notebook:

```bash
jupyter notebook
```

Open `MNIST_Digit_Recognition.ipynb` and execute the notebook cells step by step.

To run the Streamlit application after development:

```bash
streamlit run app.py
```

## 📊 Project Features

- 🔢 Recognition of handwritten digits from 0 to 9
- 📚 MNIST dataset exploration
- 🤖 KNN classification
- 🧠 CNN-based image classification
- 📈 Model performance evaluation
- 🖼️ Custom handwritten image prediction
- 🌐 Interactive Streamlit application

## 🔮 Future Improvements

- Improve prediction accuracy
- Compare KNN and CNN performance
- Handle different handwriting styles
- Improve prediction on images with different backgrounds
- Add support for recognizing multiple digits in a single image
- Improve the Streamlit user interface
- Deploy the application publicly

## 👨‍💻 Author

Machapathri Vamshi

B.Tech Information Technology Graduate | Data Science & Machine Learning

## 🔗 Links

LINKEDIN : https://www.linkedin.com/in/vamshi-machapathri/

Live Application: https://mnist-handwritten-digit-recognition-hevglkl5w8q8ke6xasoy7j.streamlit.app/

---

