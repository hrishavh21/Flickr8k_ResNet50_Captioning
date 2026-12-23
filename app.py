
import streamlit as st
import torch
import json
from PIL import Image
from pathlib import Path
from torchvision import transforms

from models.image_caption_model import ImageCaptionModel as OriginalModel
from models.image_caption_model_finetune import ImageCaptionModel as FineTunedModel


PROJECT_ROOT = Path(__file__).resolve().parent

VOCAB_PATH = PROJECT_ROOT / "data" / "processed" / "full" / "vocabulary.json"

ORIGINAL_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "best_model.pth"

FINETUNED_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "best_model_finetuned.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


st.set_page_config(
    page_title="AI Image Caption Generator",
    page_icon="📸",
    layout="wide"
)



st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

.title {
    text-align: center;
    font-size: 38px;
    font-weight: bold;
    color: #1e293b;
}

.subtitle {
    text-align: center;
    font-size: 17px;
    color: #64748b;
}

.caption-box {
    background-color: #e8f0fe;
    padding: 22px;
    border-radius: 12px;
    border-left: 5px solid #2563eb;
    font-size: 20px;
    color: #1e293b;
}

</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_vocabulary():

    with open(VOCAB_PATH, "r", encoding="utf-8") as file:
        vocab = json.load(file)

    word_to_index = vocab["word_to_index"]

    index_to_word = {
        int(index): word
        for word, index in word_to_index.items()
    }

    return word_to_index, index_to_word



image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])




@st.cache_resource
def load_model(model_type, vocab_size):

    if model_type == "Original ResNet50 + LSTM":

        model = OriginalModel(vocab_size)

        checkpoint_path = ORIGINAL_CHECKPOINT

    else:

        model = FineTunedModel(vocab_size)

        checkpoint_path = FINETUNED_CHECKPOINT

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(DEVICE)

    model.eval()

    return model


def generate_caption(model, image, index_to_word):

    image_tensor = image_transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        features = model.encoder(image_tensor)

        hidden = torch.tanh(
            model.decoder.feature_to_hidden(features)
        ).unsqueeze(0)

        cell = torch.tanh(
            model.decoder.feature_to_cell(features)
        ).unsqueeze(0)

        current_word = torch.tensor(
            [[word_to_index["startseq"]]],
            device=DEVICE
        )

        generated_words = []

        for _ in range(30):

            embeddings = model.decoder.embedding(current_word)

            output, (hidden, cell) = model.decoder.lstm(
                embeddings,
                (hidden, cell)
            )

            predictions = model.decoder.fc(output[:, -1, :])

            predicted_id = predictions.argmax(dim=1).item()

            predicted_word = index_to_word.get(
                predicted_id, "<unk>"
            )

            if predicted_word == "endseq":
                break

            if predicted_word not in ["<pad>", "startseq", "<unk>"]:
                generated_words.append(predicted_word)

            current_word = torch.tensor(
                [[predicted_id]],
                device=DEVICE
            )

    return " ".join(generated_words)



st.markdown(
    '<div class="title">📸 AI Image Caption Generator</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Deep Learning Project | CNN + LSTM Architecture</div>',
    unsafe_allow_html=True
)

st.divider()

word_to_index, index_to_word = load_vocabulary()


globals()["word_to_index"] = word_to_index


col1, col2 = st.columns([1, 1])

with col1:

    st.subheader("Upload Your Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    model_type = st.selectbox(
        "Select Model",
        [
            "Original ResNet50 + LSTM",
            "Fine-tuned ResNet50 + LSTM"
        ]
    )

    generate_button = st.button(
        "✨ Generate Caption",
        use_container_width=True
    )


with col2:

    st.subheader("Image Preview")

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

    else:

        st.info("Upload an image to see the preview.")


if generate_button:

    if uploaded_file is None:

        st.warning("Please upload an image first.")

    else:

        try:

            with st.spinner("Analyzing image and generating caption..."):

                model = load_model(model_type, len(word_to_index))
                
                caption = generate_caption(
                    model,
                    image,
                    index_to_word
                )

            st.divider()

            st.subheader("Generated Caption")

            st.markdown(
                f'<div class="caption-box">{caption}</div>',
                unsafe_allow_html=True
            )

            st.success("Caption generated successfully!")

            st.caption(f"Model: {model_type}")

            st.caption(f"Device: {DEVICE}")

        except Exception as error:

            st.error(f"Error generating caption: {error}")


st.divider()

st.markdown(
    "<center>Built using Python | PyTorch | ResNet50 | LSTM | Streamlit</center>",
    unsafe_allow_html=True
)
