import streamlit as st
from PIL import Image
import os
from face_predict import predict_face
# Import your audio prediction function
from audio_predict import predict_audio

st.set_page_config(
    page_title="Multimodal Emotion Recognition",
    page_icon="🎭",
    layout="centered"
)

st.title("Multimodal Emotion Recognition System")
st.write("Facial Emotion Recognition + Speech Emotion Recognition")

st.divider()

# --------------------------
# FACIAL EMOTION SECTION
# --------------------------

st.header("Facial Emotion Recognition")

image_file = st.file_uploader(
    "Upload a face image",
    type=["jpg", "jpeg", "png"],
    key="image"
)

if image_file:

    image = Image.open(image_file)

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    emotion = predict_face(image)

    st.success(f"Predicted Emotion: {emotion}")


st.divider()

# --------------------------
# AUDIO SECTION
# --------------------------

st.header("Speech Emotion Recognition")

audio_file = st.file_uploader(
    "Upload a WAV file",
    type=["wav"],
    key="audio"
)

if audio_file:

    temp_path = "temp_audio.wav"

    with open(temp_path, "wb") as f:
        f.write(audio_file.read())

    emotion = predict_audio(temp_path)

    st.success(f"Predicted Emotion: {emotion}")

    os.remove(temp_path)


st.divider()

# --------------------------
# WEBCAM SECTION
# --------------------------

st.header("Live Webcam Emotion Detection")

st.code(
    "python webcam_emotion.py",
    language="bash"
)

st.write(
    "Run the above command locally to use real-time "
    "webcam emotion detection."
)