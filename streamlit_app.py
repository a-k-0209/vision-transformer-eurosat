import streamlit as st
from PIL import Image
from transformers import ViTForImageClassification
import torch
import torchvision.transforms as transforms

st.set_page_config(
    page_title="EuroSAT Land Use Classifier",
    page_icon="🌍",
    layout="centered"
)

@st.cache_resource
def load_model():
    model = ViTForImageClassification.from_pretrained("cm93/vit-base-patch16-224-eurosat")
    processor = {
        "size": 224,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5]
    }
    return model, processor

model, processor = load_model()
model.eval()

transform = transforms.Compose([
    transforms.Resize((processor["size"], processor["size"])),
    transforms.ToTensor(),
    transforms.Normalize(mean=processor["image_mean"], std=processor["image_std"])
])

st.title("EuroSAT Land Use Classifier")
st.markdown("### Upload a satellite image to classify its land-use type")

uploaded_file = st.file_uploader(
    "Choose an image...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Analyzing image..."):
        try:
            input_tensor = transform(image).unsqueeze(0)
            with torch.no_grad():
                outputs = model(input_tensor)
                probs = torch.nn.functional.softmax(outputs.logits, dim=1)
                confidence, predicted_class = torch.max(probs, 1)

            all_probs = probs[0].numpy()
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

            idx = predicted_class.item()
            predicted_label = id2label.get(idx, f"Unknown class ({idx})")
            confidence_pct = confidence.item() * 100

            st.success(f"### Prediction: **{predicted_label}**")
            st.info(f"**Confidence: {confidence_pct:.1f}%**")

            st.markdown("#### All Class Probabilities:")
            prob_data = []
            for i in id2label.keys():
                prob = all_probs[i] * 100
                prob_data.append((id2label[i], prob))
            prob_data.sort(key=lambda x: x[1], reverse=True)
            for label, prob in prob_data:
                st.progress(float(prob) / 100, text=f"{label}: {prob:.1f}%")

        except Exception as e:
            st.error(f"Error during prediction: {e}")

with st.sidebar:
    st.markdown("## About")
    st.markdown("""
    This app uses a **Vision Transformer (ViT)** model fine-tuned on the EuroSAT dataset.
    
    - **Model**: ViT-base (patch size 16, 224x224)
    - **Dataset**: EuroSAT (10 land use classes from Sentinel-2)
    """)
    st.markdown("## Tips")
    st.markdown("""
    - Upload a clear satellite image
    - Supported formats: JPG, PNG
    - Best for land-use type scenes
    """)
