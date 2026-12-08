"""Streamlit dashboard. Run: streamlit run dashboard.py"""

import pandas as pd
import streamlit as st

from app import db
from app.pipeline import get_client, process_call, transcribe
from app.schemas import CallResult

st.set_page_config(page_title="CallSense", page_icon="📞", layout="wide")
st.title("📞 CallSense")
st.caption("AI analysis of loan collection calls: speech-to-text, intent, promise-to-pay and compliance")

# API key: from .env, Streamlit secrets, or typed in the sidebar
with st.sidebar:
    st.header("Settings")
    try:
        default_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:  # no secrets.toml locally
        default_key = ""
    api_key = st.text_input("Groq API key", value=default_key, type="password",
                            help="Free key from console.groq.com")


def run(transcript: str, filename: str):
    client = get_client(api_key or None)
    with st.spinner("Analyzing with LLM..."):
        analysis, flags = process_call(transcript, client)
    result = CallResult(filename=filename, transcript=transcript,
                        analysis=analysis, keyword_flags=flags)
    result.id = db.save(result)
    return result


def show_result(r: CallResult):
    a = r.analysis
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Intent", a.intent.value.replace("_", " ").title())
    c2.metric("Sentiment", a.sentiment.value.title())
    c3.metric("Promised date", a.promised_date or "—")
    c4.metric("Promised amount", f"₹{a.promised_amount:,.0f}" if a.promised_amount else "—")
    if a.compliance_flag:
        st.error(f"⚠️ Compliance issue: {a.compliance_reason}")
    else:
        st.success("✅ No compliance issues detected")
    st.markdown(f"**Summary:** {a.summary}")
    with st.expander("Transcript"):
        st.text(r.transcript)


tab_analyze, tab_dashboard = st.tabs(["Analyze a call", "Dashboard"])

with tab_analyze:
    mode = st.radio("Input", ["Upload audio", "Paste transcript"], horizontal=True)
    try:
        if mode == "Upload audio":
            audio = st.file_uploader("Call recording", type=["mp3", "wav", "m4a", "ogg", "flac"])
            if audio and st.button("Analyze", type="primary"):
                st.audio(audio)
                with st.spinner("Transcribing with Whisper..."):
                    transcript = transcribe(audio.getvalue(), audio.name, get_client(api_key or None))
                show_result(run(transcript, audio.name))
        else:
            text = st.text_area("Transcript", height=220,
                                placeholder="Agent: Hello, this is regarding your EMI...\nBorrower: ...")
            if text and st.button("Analyze", type="primary"):
                show_result(run(text, "pasted_transcript"))
    except RuntimeError as e:
        st.warning(str(e))

with tab_dashboard:
    calls = db.list_calls()
    if not calls:
        st.info("No calls analyzed yet.")
    else:
        df = pd.DataFrame([{
            "id": c.id,
            "file": c.filename,
            "intent": c.analysis.intent.value,
            "sentiment": c.analysis.sentiment.value,
            "promised_date": c.analysis.promised_date,
            "promised_amount": c.analysis.promised_amount,
            "compliance_flag": c.analysis.compliance_flag,
        } for c in calls])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Calls analyzed", len(df))
        m2.metric("Promise-to-pay rate", f"{(df.intent == 'will_pay').mean():.0%}")
        m3.metric("Amount promised", f"₹{df.promised_amount.fillna(0).sum():,.0f}")
        m4.metric("Compliance flags", int(df.compliance_flag.sum()))

        left, right = st.columns(2)
        left.subheader("Intent breakdown")
        left.bar_chart(df.intent.value_counts())
        right.subheader("Sentiment breakdown")
        right.bar_chart(df.sentiment.value_counts())

        st.subheader("All calls")
        st.dataframe(df, use_container_width=True, hide_index=True)

        flagged = [c for c in calls if c.analysis.compliance_flag]
        if flagged:
            st.subheader("Flagged calls")
            for c in flagged:
                with st.expander(f"#{c.id} · {c.filename}"):
                    show_result(c)
