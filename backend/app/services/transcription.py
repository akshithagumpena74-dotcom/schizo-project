import whisper
import librosa
from app.schemas import TranscribeResponse

class TranscriptionService:
    def __init__(self, model_size="base"):
        print("Loading Whisper model...")
        self.model = whisper.load_model(model_size)

    def transcribe(self, audio_path: str) -> TranscribeResponse:
        # Get duration
        y, sr = librosa.load(audio_path, sr=None)
        duration = librosa.get_duration(y=y, sr=sr)

        # Transcribe
        result = self.model.transcribe(audio_path, language="en")
        transcript = result["text"].strip()

        return TranscribeResponse(
            transcript=transcript,
            duration_seconds=round(duration, 2)
        )