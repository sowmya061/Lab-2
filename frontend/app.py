import streamlit as st
import requests
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

API_URL = "http://localhost:8000/api"
PREDICT_URL = "http://localhost:8000/api/predict"
DATA_DIR = os.path.join(os.path.dirname(__file__), '../data')

st.title("Fashion-MNIST Evaluation App")

# Upload test images and ground_truth.json
st.header("Upload Test Images & ground_truth.json")
uploaded_imgs = st.file_uploader("Upload 10 images", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
gt_json = st.file_uploader("Upload ground_truth.json", type=["json"])

if st.button("Upload Testset"):
    files = []
    if uploaded_imgs:
        for img in uploaded_imgs:
            files.append(("files", (img.name, img, img.type)))
    if gt_json:
        files.append(("files", (gt_json.name, gt_json, gt_json.type)))
    resp = requests.post(f"{API_URL}/upload_testset", files=files)
    st.write(resp.json())

# Show uploaded images
def get_uploaded_images():
    resp = requests.get(f"{API_URL}/images")
    return resp.json().get("images", [])

st.header("Uploaded Images")
img_files = get_uploaded_images()
cols = st.columns(5)
for i, img_name in enumerate(img_files):
    img_path = os.path.join(DATA_DIR, img_name)
    if os.path.exists(img_path):
        img = Image.open(img_path)
        cols[i % 5].image(img, caption=img_name, use_column_width=True)

# Upload predictions.json and evaluate
st.header("Upload predictions.json & Evaluate")
pred_json = st.file_uploader("Upload predictions.json", type=["json"])
if st.button("Evaluate Predictions") and pred_json:
    files = {"predictions": (pred_json.name, pred_json, pred_json.type)}
    resp = requests.post(f"{API_URL}/evaluate", files=files)
    result = resp.json()
    if "accuracy" in result:
        st.subheader("Accuracy")
        st.write(f"{result['accuracy']:.2%}")
        st.subheader("Classification Report")
        df = pd.DataFrame({
            "Label": result["labels"],
            "Precision": result["precision"],
            "Recall": result["recall"]
        })
        st.dataframe(df)
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots(figsize=(7,5))
        sns.heatmap(np.array(result["confusion_matrix"]), annot=True, fmt="d", cmap="Blues", xticklabels=result["labels"], yticklabels=result["labels"])
        st.pyplot(fig)
    else:
        st.error(result.get("error", "Evaluation failed"))

# Image classification
st.header("Single Image Classification")
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png"], key="imageUploader", accept_multiple_files=False)

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)

    if st.button("Classify Image"):
        files = {"file": uploaded_file.getvalue()}
        response = requests.post(PREDICT_URL, files=files)

        if response.status_code == 200:
            result = response.json()
            st.markdown(f"### Predicted Label: **{result['predicted_label']}**")

            probabilities = result["probabilities"]
            labels = list(probabilities.keys())
            values = list(probabilities.values())

            fig, ax = plt.subplots()
            ax.barh(labels, values, color="skyblue")
            ax.set_xlabel("Probability")
            ax.set_title("Class Probabilities")
            st.pyplot(fig)
        else:
            st.error("Error in prediction API.")
