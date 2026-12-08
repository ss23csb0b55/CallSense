"""Turn the sample transcripts into audio files so the full speech pipeline can be tested.

Usage: python scripts/make_audio.py
Output: data/audio/call_XX.mp3

Uses gTTS (Google Text-to-Speech, needs internet). Agent and borrower lines are
read with different English accents so the two speakers sound different.
For a stronger demo, record a few calls yourself with a friend instead.
"""

import io
import json
from pathlib import Path

from gtts import gTTS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "audio"


def speak(text: str, tld: str) -> bytes:
    buf = io.BytesIO()
    gTTS(text=text, lang="en", tld=tld).write_to_fp(buf)
    return buf.getvalue()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    calls = json.loads((ROOT / "data" / "sample_calls.json").read_text(encoding="utf-8"))
    for call in calls:
        audio = b""
        for line in call["transcript"].splitlines():
            speaker, _, text = line.partition(":")
            if not text.strip():
                continue
            tld = "co.in" if speaker.strip().lower() == "agent" else "com"
            audio += speak(text.strip(), tld)
        path = OUT / f"{call['id']}.mp3"
        path.write_bytes(audio)
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
