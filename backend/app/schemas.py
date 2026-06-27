from pydantic import BaseModel
from typing import Optional

class AnalyzeRequest(BaseModel):
    transcript: str

class AnalyzeResponse(BaseModel):
    severity_score: float          # raw predicted BPRS score
    severity_label: str            # "Mild" / "Moderate" / "Severe"
    confidence_note: str
    linguistic_features: dict      # for FE visualization

class TranscribeResponse(BaseModel):
    transcript: str
    duration_seconds: float