from fastapi import APIRouter, HTTPException
from app.schemas import AnalyzeRequest, AnalyzeResponse
from app.services.model_inference import InferenceService

router = APIRouter()
inference = InferenceService()

@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_transcript(request: AnalyzeRequest):
    if len(request.transcript.strip()) < 20:
        raise HTTPException(status_code=400, detail="Transcript too short.")
    result = inference.predict(request.transcript)
    return result