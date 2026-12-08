# 📞 CallSense — AI Analyzer for Loan Collection Calls

CallSense turns recorded loan-collection calls into structured, actionable data.
It transcribes the call with **Whisper**, then uses an **LLM (Llama 3.3 70B)** to extract the
borrower's intent, sentiment and promise-to-pay details, and flags calls where the agent
breaks fair-practice rules (threats, abuse, contacting family or employer).

Built to explore how speech AI and LLMs can automate quality checks and insights in
lending and collections.

## Features

- 🎙️ **Speech-to-text** for English and Hinglish calls (Whisper large-v3)
- 🧠 **LLM extraction** into a validated Pydantic schema:
  intent (`will_pay` / `dispute` / `hardship` / `refuses`), sentiment, promised date and amount, summary
- ⚠️ **Compliance flagging** using a hybrid of LLM judgement + rule-based keyword checks
  (English and Hindi phrases), so one can catch what the other misses
- 📊 **Streamlit dashboard** with promise-to-pay rate, total amount promised, intent and sentiment charts, and a list of flagged calls
- 🔌 **FastAPI backend** with Swagger docs, results stored in **SQLite**
- 🧪 **Evaluation script** that scores the pipeline against hand-labelled calls, plus unit tests

## Architecture

```
 Audio (.mp3/.wav)
        │
        ▼
 ┌──────────────┐    transcript    ┌─────────────────────┐
 │ Whisper STT  │ ───────────────▶ │ LLM extraction       │──┐
 │ (Groq API)   │                  │ JSON → Pydantic      │  │
 └──────────────┘                  └─────────────────────┘  │   ┌────────────┐
                                   ┌─────────────────────┐  ├──▶│  SQLite    │
                                   │ Rule-based keyword  │──┘   └─────┬──────┘
                                   │ compliance check    │            │
                                   └─────────────────────┘    ┌───────┴────────┐
                                                              │ FastAPI        │
                                                              │ Streamlit UI   │
                                                              └────────────────┘
```

## Tech stack

Python · Whisper · Llama 3.3 (via Groq) · Pydantic · FastAPI · Streamlit · SQLite · Pandas · pytest

## Quick start

```bash
git clone https://github.com/<your-username>/callsense.git
cd callsense
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env            # then paste your free key from https://console.groq.com
```

**Dashboard**

```bash
streamlit run dashboard.py
```

**API** (docs at http://127.0.0.1:8000/docs)

```bash
uvicorn app.api:app --reload
```

| Method | Endpoint | Description |
|---|---|---|
| POST | `/analyze/audio` | Upload a call recording, get the transcript and analysis |
| POST | `/analyze/text` | Send a transcript, get the analysis |
| GET | `/calls` | All analyzed calls |
| GET | `/calls/{id}` | One call |

## Sample data & evaluation

`data/sample_calls.json` has 12 synthetic collection calls (English + Hinglish) with
hand-written labels, covering every intent and including calls with abusive agents.
All names and amounts are fictional.

```bash
python scripts/make_audio.py    # optional: generate .mp3 versions for the speech pipeline
python scripts/evaluate.py      # scores the pipeline, writes results/eval_report.md
pytest -q                       # unit tests (no API key needed)
```

### Results

<!-- Fill in after running scripts/evaluate.py -->
| Metric | Score |
|---|---|
| Intent accuracy | _run evaluate.py_ |
| Promise date accuracy | _run evaluate.py_ |
| Compliance recall | _run evaluate.py_ |
| Avg. latency per call | _run evaluate.py_ |

## Project structure

```
callsense/
├── app/
│   ├── api.py          # FastAPI endpoints
│   ├── pipeline.py     # Whisper + LLM + keyword compliance check
│   ├── schemas.py      # Pydantic models
│   ├── db.py           # SQLite storage
│   └── config.py
├── dashboard.py        # Streamlit UI
├── data/sample_calls.json
├── scripts/
│   ├── make_audio.py   # transcripts → audio (gTTS)
│   └── evaluate.py     # accuracy against labels
└── tests/
```

## Future work

- Speaker diarization to separate agent and borrower audio automatically
- Real-time analysis on live calls via streaming STT
- Fine-tuning a small model on labelled calls to reduce cost and latency
- Support for more Indian languages (Telugu, Tamil, Bengali)
