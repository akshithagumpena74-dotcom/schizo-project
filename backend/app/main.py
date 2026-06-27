from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import analyze, transcribe

app = FastAPI(title="Schizo Project API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(analyze.router, prefix="/api")
app.include_router(transcribe.router, prefix="/api")

@app.get("/")
def root():
    return {"status": "Backend is running"}