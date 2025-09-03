from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import List
import os
import shutil
import json
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
import tensorflow as tf
from tensorflow.keras import models, layers
from tensorflow.keras.datasets import fashion_mnist
from PIL import Image

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR = os.path.join(os.path.dirname(__file__), '../data')
LABELS = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

MODEL_PATH = "./backend/fashion_model.h5"
if not os.path.exists(MODEL_PATH):
    (X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()
    X_train, X_test = X_train / 255.0, X_test / 255.0

    model = models.Sequential([
        layers.Reshape((28, 28, 1), input_shape=(28, 28)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax")
    ])

    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(X_train, y_train, epochs=3, batch_size=64, validation_split=0.1, verbose=2)
    model.save(MODEL_PATH)

model = tf.keras.models.load_model(MODEL_PATH)

@app.get("/api/labels")
def get_labels():
    return {"labels": LABELS}

@app.get("/api/images")
def get_images():
    files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    return {"images": files}

@app.post("/api/upload_testset")
def upload_testset(files: List[UploadFile] = File(...)):
    img_files = []
    gt_json = None
    for file in files:
        if file.filename.endswith('.json'):
            gt_json = file
        else:
            img_files.append(file)
    for img in img_files:
        with open(os.path.join(DATA_DIR, img.filename), "wb") as buffer:
            shutil.copyfileobj(img.file, buffer)
    if gt_json:
        with open(os.path.join(DATA_DIR, gt_json.filename), "wb") as buffer:
            shutil.copyfileobj(gt_json.file, buffer)
    return {"status": "success", "images": [img.filename for img in img_files], "ground_truth": gt_json.filename if gt_json else None}

@app.post("/api/evaluate")
def evaluate(predictions: UploadFile = File(...)):
    gt_path = os.path.join(DATA_DIR, 'ground_truth.json')
    if not os.path.exists(gt_path):
        return JSONResponse(status_code=400, content={"error": "ground_truth.json not found"})
    with open(gt_path, 'r') as f:
        ground_truth = json.load(f)
    preds = json.load(predictions.file)
    y_true = ground_truth["labels"]
    y_pred = preds["labels"]
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average=None, labels=list(range(10)))
    recall = recall_score(y_true, y_pred, average=None, labels=list(range(10)))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    return {
        "accuracy": acc,
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "confusion_matrix": cm.tolist(),
        "labels": LABELS
    }

@app.post("/api/classify")
def classify_image(file: UploadFile = File(...)):
    img = Image.open(file.file).convert("L") 
    img = img.resize((28, 28))
    img_array = np.array(img) / 255.0 
    img_array = img_array.reshape(1, 28, 28, 1) 

    predictions = model.predict(img_array)[0]
    predicted_label = LABELS[np.argmax(predictions)]
    probabilities = {label: float(predictions[i]) for i, label in enumerate(LABELS)}

    return {"predicted_label": predicted_label, "probabilities": probabilities}

@app.post("/api/predict")
def predict_image(file: UploadFile = File(...)):
    return classify_image(file)
