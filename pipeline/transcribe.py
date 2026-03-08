import whisper
import time

model = whisper.load_model("base")

def transcribe_audio(audio_path):
    """
    Transcribes audio and measures latency
    """

    start_time = time.time()

    result = model.transcribe(audio_path)

    latency = time.time() - start_time

    return {
        "text": result["text"].strip(),
        "latency": latency
    }
