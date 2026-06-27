from fastapi import APIRouter, UploadFile, File, HTTPException
from app.schemas import TranscribeResponse
from app.services.transcription import TranscriptionService
import tempfile, os

router = APIRouter()
transcriber = TranscriptionService()

ALLOWED_AUDIO_TYPES = {".mp3", ".wav", ".m4a", ".ogg", ".webm", ".flac"}

@router.post("/transcribe", response_model=TranscribeResponse)
async def transcribe_audio(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        result = transcriber.transcribe(tmp_path)
    finally:
        os.unlink(tmp_path)
    return result