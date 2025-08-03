# Vision Transformer Eurosat 🚀

A state-of-the-art satellite image classification app leveraging a Vision Transformer (ViT) model fine-tuned on the EuroSAT dataset. This Streamlit-based web app enables fast and accurate land use categorization for satellite and aerial images.

---

## Features

* Fine-tuned ViT model for classifying satellite imagery into 10 land use classes
* Intuitive web interface built with Streamlit for easy image upload and instant prediction
* Real-time display of predicted land use category with confidence scores
* Detailed class-wise probability visualization for transparent model insights
* Supports common image formats: JPG, JPEG, PNG
* Lightweight and fast inference optimized for quick results

---

## Supported Classes

* AnnualCrop
* Forest
* HerbaceousVegetation
* Highway
* Industrial
* Pasture
* PermanentCrop
* Residential
* River
* SeaLake

---

## Demo

Access the live demo here: [**Demo Link**](https://huggingface.co/spaces/ak020904/EuroSAT_Vit)

---

Screenshot
Below are screenshots of the EuroSAT Vision Transformer Land Use Classifier in action:
<img width="1366" height="768" alt="Screenshot (65)" src="https://github.com/user-attachments/assets/d5871dae-5796-4238-81ae-7b40024156b8" />
<img width="1366" height="768" alt="Screenshot (66)" src="https://github.com/user-attachments/assets/4aeb0d27-22d4-450d-8596-1bf52a92a69b" />
<img width="1366" height="768" alt="Screenshot (67)" src="https://github.com/user-attachments/assets/86136717-a457-48cf-baaf-c49b490e9a97" />

---

## Installation & Setup

**Prerequisites:** Python 3.7 or higher

1. Clone this repository:

```bash
git clone https://github.com/a-k-0209/vision-transformer-eurosat.git
cd vision-transformer-eurosat
```

2. Install required packages:

```bash
pip install -r requirements.txt
```

3. Run the Streamlit app locally:

```bash
streamlit run streamlit_app.py
```

4. Open your browser and go to:
   `http://localhost:8501`

---

## Usage

* Upload a satellite or aerial image (JPG/PNG format) through the app interface
* View the predicted land use class and confidence
* Explore detailed probabilities for all classes

---

## Repository Structure

* `streamlit_app.py` – Main Streamlit app
* `requirements.txt` – Python dependencies
* `README.md` – Project documentation
* `.streamlit/` – Streamlit configuration files (if any)

---

## Technologies Used

* Python 3.7+
* [Transformers](https://huggingface.co/docs/transformers/) by Hugging Face
* [PyTorch](https://pytorch.org/)
* [Streamlit](https://streamlit.io/)
* Pillow for image processing

---

## Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](https://github.com/a-k-0209/vision-transformer-eurosat/issues).

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Author

Anika K – [GitHub Profile](https://github.com/a-k-0209)
Feel free to connect and collaborate!
