import streamlit as st
from PIL import Image
from transformers import ViTForImageClassification, AutoImageProcessor
import torch
import torchvision.transforms as transforms

st.set_page_config(
    page_title="EuroSAT Land Use Classifier",
    page_icon="🌍",
    layout="centered"
)

# EuroSAT label mapping
id2label = {
    0: "AnnualCrop",
    1: "Forest",
    2: "HerbaceousVegetation",
    3: "Highway",
    4: "Industrial",
    5: "Pasture",
    6: "PermanentCrop",
    7: "Residential",
    8: "River",
    9: "SeaLake"
}

@st.cache_resource
def load_model():
    model = ViTForImageClassification.from_pretrained("google/vit-base-patch16-224-in21k", num_labels=10)
    processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")
    return model, processor

model, processor = load_model()
model.eval()

transform = transforms.Compose([
    transforms.Resize((processor.size["height"], processor.size["width"])),
    transforms.ToTensor(),
    transforms.Normalize(mean=processor.image_mean, std=processor.image_std)
])

st.title("EuroSAT Land Use Classifier")
st.markdown("### Upload a satellite image to classify its land-use type")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Analyzing image..."):
        try:
            input_tensor = transform(image).unsqueeze(0)
            with torch.no_grad():
                outputs = model(input_tensor)
                probs = torch.nn.functional.softmax(outputs.logits, dim=1)
                confidence, pred_class = torch.max(probs, 1)

            pred_label = id2label.get(pred_class.item(), f"Label {pred_class.item()}")
            st.success(f"Prediction: **{pred_label}**")
            st.info(f"Confidence: {confidence.item() * 100:.1f}%")

            # Show all class probabilities
            st.markdown("#### All Class Probabilities:")
            for idx, prob in enumerate(probs[0]):
                st.progress(prob.item(), text=f"{id2label[idx]}: {prob.item() * 100:.1f}%")

        except Exception as e:
            st.error(f"Error during prediction: {e}")

with st.sidebar:
    st.markdown("## About")
    st.markdown("""
    This app uses a **Vision Transformer (ViT)** model from Hugging Face.
    
    - **Model**: ViT-base (patch size 16, 224x224)
    - **Dataset**: EuroSAT (10 land use classes from Sentinel-2 imagery)
    """)
    st.markdown("## Tips")
    st.markdown("""
    - Upload a clear satellite image
    - Supported formats: JPG, PNG
    - Best suited for land-use classification
    """)
