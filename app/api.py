"""FastAPI backend. Run: uvicorn app.api:app --reload"""

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from app import db
from app.pipeline import get_client, process_call, transcribe
from app.schemas import CallResult

app = FastAPI(
    title="CallSense API",
    description="Speech + LLM analysis of loan collection calls",
    version="1.0.0",
)

AUDIO_TYPES = {".mp3", ".wav", ".m4a", ".ogg", ".webm", ".flac"}


class TranscriptIn(BaseModel):
    filename: str = "manual_transcript"
    transcript: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze/audio", response_model=CallResult)
async def analyze_audio(file: UploadFile = File(...)):
    ext = "." + file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in AUDIO_TYPES:
        raise HTTPException(400, f"Unsupported file type. Use one of {sorted(AUDIO_TYPES)}")
    client = get_client()
    audio = await file.read()
    transcript = transcribe(audio, file.filename, client)
    analysis, flags = process_call(transcript, client)
    result = CallResult(
        filename=file.filename, transcript=transcript, analysis=analysis, keyword_flags=flags
    )
    result.id = db.save(result)
    return result


@app.post("/analyze/text", response_model=CallResult)
def analyze_text(body: TranscriptIn):
    if not body.transcript.strip():
        raise HTTPException(400, "Transcript is empty")
    client = get_client()
    analysis, flags = process_call(body.transcript, client)
    result = CallResult(
        filename=body.filename, transcript=body.transcript, analysis=analysis, keyword_flags=flags
    )
    result.id = db.save(result)
    return result


@app.get("/calls", response_model=list[CallResult])
def list_calls():
    return db.list_calls()


@app.get("/calls/{call_id}", response_model=CallResult)
def get_call(call_id: int):
    call = db.get_call(call_id)
    if not call:
        raise HTTPException(404, "Call not found")
    return call
