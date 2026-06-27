import torch
import os
from app.models.fusion_model import FusionModel
from app.services.feature_extractor import FeatureExtractor
from app.schemas import AnalyzeResponse
import textstat

DEVICE = torch.device(os.getenv("DEVICE", "cpu"))

def score_to_label(score: float) -> str:
    if score < 30:
        return "Mild"
    elif score < 50:
        return "Moderate"
    else:
        return "Severe"

class InferenceService:
    def __init__(self):
        self.extractor = FeatureExtractor()
        self.model = FusionModel(ssl_dim=768, ling_dim=13).to(DEVICE)

        ckpt_path = os.getenv("MODEL_CHECKPOINT", "checkpoints/best_model.pt")
        if os.path.exists(ckpt_path):
            self.model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
            print(f"Model loaded from {ckpt_path}")
        else:
            print("WARNING: No checkpoint found. Model is untrained.")

        self.model.eval()

    def predict(self, transcript: str) -> AnalyzeResponse:
        ssl_feat = self.extractor.get_ssl_features(transcript).unsqueeze(0).to(DEVICE)
        ling_feat = self.extractor.get_linguistic_features(transcript).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            score = self.model(ssl_feat, ling_feat).item()

        score = max(18.0, min(score, 126.0))
        words = transcript.split()
        sentences = transcript.split('.')

        return AnalyzeResponse(
            severity_score=round(score, 2),
            severity_label=score_to_label(score),
            confidence_note="This is a research tool and not a clinical diagnosis.",
            linguistic_features={
                "word_count": len(words),
                "sentence_count": len([s for s in sentences if s.strip()]),
                "type_token_ratio": round(len(set(words)) / (len(words) + 1e-6), 3),
                "avg_sentence_length": round(len(words) / (len(sentences) + 1e-6), 2),
                "readability_score": round(textstat.flesch_reading_ease(transcript), 2),
            }
        )