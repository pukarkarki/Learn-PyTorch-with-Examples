import streamlit as st
import torch 
import torchvision.models as models
from PIL import Image 
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="ImageNet Classifier",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠PyTorch ImageNet Image Classifier")
st.write("Upload an image to classify it using pretrained ResNet50 model.")

# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

st.sidebar.header("Model Information")
st.sidebar.success(f"Device: {device}")
st.sidebar.info("Dataset: ImageNet(1000 classes)")

# Load pretrained model
@st.cache_resource
def load_model():
    weights = models.ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)
    model.eval()

    model.to(device)

    preprocess = weights.transforms()
    categories = weights.meta["categories"]

    return model, preprocess, categories

model, preprocess, categories = load_model()

# Image upload
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Input Image")
        st.image(image, width="stretch")

    # Preprocessing
    input_tensor = preprocess(image).unsqueeze(0).to(device)

    # Prediction
    with torch.inference_mode():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)

        top_probs, top_indices = torch.topk(probabilities, 5, dim=1)

    top_probs = top_probs[0].cpu().tolist()
    top_indices = top_indices[0].cpu().tolist()

    with col2:
        st.subheader("Classificaton Results")

        best_class = categories[top_indices[0]]
        confidence = top_probs[0]*100

        st.metric("Predicted Class", best_class, f"{confidence:2f}% confidence")

        st.subheader("Top-5 Predictions")

        results = pd.DataFrame({
            "Class": [
                categories[index]
                for index in top_indices
            ],
            "Confidence(%)":[
                probability*100
                for probability in top_probs
            ]
        })

        st.dataframe(
            results.style.format({
                "Confidence(%)":"{:.2f}%"
            }),
            width="stretch",
            hide_index=True
        )

        st.subheader("Confidence Distribution")

        chart_data = results.set_index("Class")
        st.bar_chart(chart_data)

else:
    st.info("Please upload an image to start classification")