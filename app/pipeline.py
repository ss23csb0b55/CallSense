"""Core pipeline: audio -> transcript -> structured analysis."""

import json
import re
from datetime import date
from typing import Optional

from groq import Groq

from app import config
from app.schemas import CallAnalysis

# Phrases that should never come from a collections agent (RBI fair-practice code).
# This rule-based check runs alongside the LLM as a cheap, explainable safety net.
ABUSIVE_PATTERNS = [
    r"\bpolice\b",
    r"\bjail\b",
    r"\barrest\b",
    r"\bshame\b",
    r"\bidiot\b",
    r"\buseless\b",
    r"\bwe know where you live\b",
    r"\btell your (family|neighbou?rs|office|boss)\b",
    r"\bcome to your (house|home|office)\b",
    r"\bsharam\b",
    r"\bbewakoof\b",
]

SYSTEM_PROMPT = """You are a quality analyst for loan collection calls in India.
Read the transcript of a call between a collections AGENT and a BORROWER and return
ONLY a JSON object with these keys:

- intent: one of "will_pay", "dispute", "hardship", "refuses", "other"
    will_pay  = borrower agrees to pay (fully or partially) by some date
    dispute   = borrower says the amount/loan is wrong or already paid
    hardship  = borrower wants to pay but cannot due to job loss, illness, etc.
    refuses   = borrower clearly refuses to pay
- sentiment: one of "positive", "neutral", "negative" (borrower's tone)
- promised_date: the date the borrower promised to pay, as YYYY-MM-DD, else null.
    Resolve relative dates ("next Friday", "15th") using the call date given.
- promised_amount: amount in INR the borrower promised, as a number, else null
- compliance_flag: true ONLY if the AGENT threatens, abuses, shames or harasses
    the borrower (e.g. threatens police/jail, insults, contacts family/employer)
- compliance_reason: short reason if compliance_flag is true, else null
- summary: 2-3 sentence neutral summary of the call

Transcripts may mix Hindi and English (Hinglish). Do not invent facts."""


def get_client(api_key: Optional[str] = None) -> Groq:
    key = api_key or config.GROQ_API_KEY
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")
    return Groq(api_key=key)


def transcribe(audio_bytes: bytes, filename: str, client: Groq) -> str:
    """Speech-to-text with Whisper (hosted on Groq)."""
    result = client.audio.transcriptions.create(
        file=(filename, audio_bytes),
        model=config.STT_MODEL,
        response_format="text",
    )
    return result if isinstance(result, str) else result.text


def keyword_flags(transcript: str) -> list[str]:
    """Return abusive phrases found in the transcript (rule-based check)."""
    text = transcript.lower()
    return [p.replace(r"\b", "") for p in ABUSIVE_PATTERNS if re.search(p, text)]


def _parse_json(raw: str) -> dict:
    raw = raw.strip()
    # Some models wrap JSON in ```json fences; strip them.
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    return json.loads(raw)


def analyze(transcript: str, client: Groq, call_date: Optional[date] = None) -> CallAnalysis:
    """Extract intent, sentiment, promise-to-pay and compliance info with an LLM."""
    call_date = call_date or date.today()
    response = client.chat.completions.create(
        model=config.LLM_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Call date: {call_date.isoformat()}\n\nTranscript:\n{transcript}",
            },
        ],
    )
    data = _parse_json(response.choices[0].message.content)
    return CallAnalysis(**data)


def process_call(
    transcript: str, client: Groq, call_date: Optional[date] = None
) -> tuple[CallAnalysis, list[str]]:
    """Run LLM analysis plus rule-based check; either one can raise the compliance flag."""
    analysis = analyze(transcript, client, call_date)
    flags = keyword_flags(transcript)
    if flags and not analysis.compliance_flag:
        analysis.compliance_flag = True
        analysis.compliance_reason = f"Keyword match: {', '.join(flags)}"
    return analysis, flags
