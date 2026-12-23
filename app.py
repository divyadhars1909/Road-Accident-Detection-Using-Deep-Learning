from pathlib import Path
import tempfile

import streamlit as st
import torch

from src.predict_video import (
    CNNLSTM,
    extract_frames,
    MODEL_PATH,
    DEVICE,
    ACCIDENT_THRESHOLD,
)


# -----------------------------
# Streamlit page setup
# -----------------------------
st.set_page_config(
    page_title="Road Accident Detection",
    page_icon="🚦",
    layout="centered",
)

st.title("🚦 Road Accident Detection from CCTV")
st.write(
    "Upload a video clip to classify it as Accident or Normal "
    "using the experimental CNN-LSTM model."
)

st.warning(
    "Research prototype only. Predictions may be incorrect. "
    "Do not use this app for real-world safety monitoring."
)


@st.cache_resource(show_spinner=False)
def load_model(model_path_str: str) -> CNNLSTM:
    """Load and cache the trained CNN-LSTM checkpoint once per session."""
    model = CNNLSTM().to(DEVICE)
    checkpoint = torch.load(
        model_path_str,
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(checkpoint)
    model.eval()
    return model


# -----------------------------
# Video upload
# -----------------------------
uploaded_video = st.file_uploader(
    "Choose a video file",
    type=["mp4", "avi", "mov", "mkv"],
)

if uploaded_video is not None:
    st.video(uploaded_video)

    if st.button("Analyze Video", type="primary"):
        model_path = Path(MODEL_PATH)

        if not model_path.exists():
            st.error(
                f"Model file not found: {model_path}\n\n"
                "Check that outputs/cnn_lstm_best.pth exists."
            )
        else:
            temp_path = None

            try:
                # Save uploaded video temporarily for OpenCV processing
                suffix = Path(uploaded_video.name).suffix or ".mp4"

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix,
                ) as temp_file:
                    temp_file.write(uploaded_video.getvalue())
                    temp_path = Path(temp_file.name)

                with st.spinner("Analyzing video..."):
                    # Load cached trained model
                    model = load_model(str(model_path))

                    # Extract frames and prepare batch dimension
                    video_tensor = extract_frames(str(temp_path))
                    video_tensor = video_tensor.to(DEVICE)

                    if video_tensor.ndim == 4:
                        video_tensor = video_tensor.unsqueeze(0)

                    # Predict
                    with torch.no_grad():
                        logits = model(video_tensor)
                        probabilities = torch.softmax(logits, dim=1)[0]

                    normal_probability = probabilities[0].item()
                    accident_probability = probabilities[1].item()

                    if accident_probability >= ACCIDENT_THRESHOLD:
                        prediction = "Accident"
                    else:
                        prediction = "Normal"

                st.subheader("Prediction")
                if prediction == "Accident":
                    st.error(f"Result: {prediction}")
                else:
                    st.success(f"Result: {prediction}")

                st.write(
                    f"**Accident probability:** "
                    f"{accident_probability * 100:.2f}%"
                )
                st.write(
                    f"**Normal probability:** "
                    f"{normal_probability * 100:.2f}%"
                )
                st.write(
                    f"**Decision threshold:** {ACCIDENT_THRESHOLD:.2f}"
                )

                st.caption(
                    "Probabilities are model outputs, not guaranteed "
                    "confidence or proof that an accident occurred."
                )

            except Exception as error:
                st.error(f"Could not analyze this video: {error}")

            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)