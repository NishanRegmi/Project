import streamlit as st
import sounddevice as sd
import numpy as np
import whisper
import tempfile
import os
import scipy.io.wavfile as wav

st.set_page_config(page_title="Real-time Subtitler", layout="wide")

# Load Whisper model (tiny/base/small/medium/large)
@st.cache_resource
def load_model():
    return whisper.load_model("base")

model = load_model()

st.title("🎙️ Real-time Subtitler")
st.write("Speak into your microphone and see captions appear.")

# Recording duration
duration = st.slider("Recording duration (seconds)", 3, 15, 5)

if st.button("Start Recording"):
    st.info("Recording... please speak clearly 🎤")
    fs = 16000  # sample rate
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype="float32")
    sd.wait()

    # Save properly as WAV file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        wav.write(tmp.name, fs, (audio * 32767).astype(np.int16))
        wav_path = tmp.name

    # Run Whisper
    st.info("Transcribing...")
    result = model.transcribe(wav_path)

    # Show captions
    st.success("Here’s what I heard 👇")
    st.write(result["text"])

    # Clean up
    os.remove(wav_path)
