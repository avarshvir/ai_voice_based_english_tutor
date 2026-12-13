# Speech-to-Text (STT) and Text-to-Speech (TTS) module

from __future__ import annotations

import asyncio
import io
import os
import tempfile
from typing import Optional

import edge_tts
import speech_recognition as sr
from gtts import gTTS

VOICE_MAP = {
    "en-IN": "en-IN-NeerjaNeural",  
    "hi-IN": "hi-IN-SwaraNeural",   
}

STT_TIMEOUT_SECONDS = 15.0
TTS_TIMEOUT_SECONDS = 12.0


def _transcribe_wav_sync(audio_bytes: bytes, primary_lang: str = "en-IN") -> str:
    """Synchronous STT worker executed in a background thread."""
    recognizer = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
        audio_data = recognizer.record(source)

    fallback_lang = "hi-IN" if primary_lang == "en-IN" else "en-IN"
    last_error: Optional[Exception] = None

    for lang in (primary_lang, fallback_lang):
        try:
            text = recognizer.recognize_google(audio_data, language=lang)
            if text and text.strip():
                return text.strip()
        except sr.UnknownValueError as exc:
            last_error = exc
            continue
        except sr.RequestError as exc:
            raise RuntimeError(f"Speech-to-text service error: {exc}") from exc

    raise ValueError(
        "Could not understand the audio clearly. Please speak closer to the mic and try again."
    ) from last_error


async def transcribe_audio(audio_bytes: bytes, stt_language: str = "en-IN") -> str:
    """Convert recorded WAV audio bytes into text before sending to the LLM."""
    if not audio_bytes or len(audio_bytes) < 1024:
        raise ValueError("Audio clip is too short or empty. Please speak a bit longer.")

    try:
        return await asyncio.wait_for(
            asyncio.to_thread(_transcribe_wav_sync, audio_bytes, stt_language),
            timeout=STT_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as exc:
        raise TimeoutError("Speech-to-text timed out. Please try a shorter recording.") from exc


async def _synthesize_edge_tts(text: str, voice: str, out_path: str) -> None:
    communicate = edge_tts.Communicate(text=text, voice=voice, rate="+5%")
    await communicate.save(out_path)


def _synthesize_gtts_sync(text: str, lang_code: str, out_path: str) -> None:
    lang = "hi" if lang_code == "hi-IN" else "en"
    tts = gTTS(text=text, lang=lang, tld="co.in")
    tts.save(out_path)


async def synthesize_speech(text: str, reply_language: str = "en-IN") -> Optional[str]:
    """Convert tutor reply text into a temporary MP3 file path.

    Returns None if TTS fails so the UI can still show the text reply gracefully.
    """
    clean_text = text.strip()
    if not clean_text:
        return None

    fd, out_path = tempfile.mkstemp(prefix="tutor_reply_", suffix=".mp3")
    os.close(fd)

    voice = VOICE_MAP.get(reply_language, VOICE_MAP["en-IN"])
    try:
        await asyncio.wait_for(
            _synthesize_edge_tts(clean_text, voice, out_path),
            timeout=TTS_TIMEOUT_SECONDS,
        )
        if os.path.getsize(out_path) > 0:
            return out_path
    except asyncio.CancelledError:
        _safe_remove(out_path)
        raise
    except Exception:
        pass

    try:
        await asyncio.wait_for(
            asyncio.to_thread(_synthesize_gtts_sync, clean_text, reply_language, out_path),
            timeout=TTS_TIMEOUT_SECONDS,
        )
        if os.path.getsize(out_path) > 0:
            return out_path
    except asyncio.CancelledError:
        _safe_remove(out_path)
        raise
    except Exception:
        _safe_remove(out_path)
        return None

    _safe_remove(out_path)
    return None


def _safe_remove(path: str) -> None:
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass
