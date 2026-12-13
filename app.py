"""Non-blocking Streamlit UI for AI Voice-Based English Tutor.

3-stage async pipeline:
  1. Speech-to-Text (`speech.transcribe_audio`)
  2. Gemini Text LLM (`tutor.TutorEngine`)
  3. Text-to-Speech (`speech.synthesize_speech`)

Non-blocking interruption design:
- `AsyncRunner.submit()` schedules turns on a background `asyncio` event loop and returns
  a `Future` immediately so Streamlit never blocks while STT/LLM/TTS are running.
- A lightweight `@st.fragment(run_every=0.25)` polls the active `Future` for completion.
- While a turn is processing OR while tutor audio is playing, the learner can click
  **Stop / Interrupt** or submit a new message/recording to immediately cancel the
  in-flight `asyncio.Task` and increment `generation_id`.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import threading
from pathlib import Path
from typing import Coroutine, Optional, TypeVar

import streamlit as st
from dotenv import load_dotenv

from state import SessionState, SessionSummary, TOPICS
from tutor import TutorEngine, TurnResult

load_dotenv()

T = TypeVar("T")

STT_LANG_OPTIONS = {
    "English / Hinglish (en-IN)": "en-IN",
    "Hindi (hi-IN)": "hi-IN",
}


class AsyncRunner:
    """Runs async coroutines on a single persistent background event loop thread."""

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

    def run(self, coro: Coroutine[object, object, T]) -> T:
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    def submit(self, coro: Coroutine[object, object, T]) -> concurrent.futures.Future[T]:
        """Schedule a coroutine without blocking the Streamlit UI thread."""
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    def cancel_engine(self, engine: TutorEngine) -> None:
        self._loop.call_soon_threadsafe(engine.cancel_inflight)


@st.cache_resource
def get_runner() -> AsyncRunner:
    return AsyncRunner()


@st.cache_resource
def get_engine() -> Optional[TutorEngine]:
    try:
        return TutorEngine()
    except ValueError:
        return None


def _init_session_state() -> None:
    defaults = {
        "tutor_state": SessionState(),
        "messages": [],
        "last_audio_bytes": None,
        "last_result": None,
        "last_audio_hash": None,
        "pending_future": None,  # active concurrent.futures.Future during non-blocking turn
        "pending_label": "",
        "summary": None,
        "notice": "",
        "audio_widget_key": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _load_audio_bytes(path: Optional[str]) -> Optional[bytes]:
    if not path:
        return None
    p = Path(path)
    if p.exists() and p.stat().st_size > 0:
        data = p.read_bytes()
        try:
            p.unlink()
        except OSError:
            pass
        return data
    return None


def _cancel_active_work(engine: TutorEngine, runner: AsyncRunner, notice: str = "") -> None:
    """Cancel any in-flight backend task and stop any currently playing tutor audio."""
    runner.cancel_engine(engine)
    fut = st.session_state.pending_future
    if fut is not None and not fut.done():
        fut.cancel()
    st.session_state.pending_future = None
    st.session_state.pending_label = ""
    st.session_state.last_audio_bytes = None
    if notice:
        st.session_state.notice = notice


def _submit_turn(
    engine: TutorEngine,
    runner: AsyncRunner,
    *,
    audio_bytes: Optional[bytes] = None,
    stt_language: str = "en-IN",
    text_input: Optional[str] = None,
) -> None:
    """Start a turn asynchronously without blocking the Streamlit UI."""
    state: SessionState = st.session_state.tutor_state
    _cancel_active_work(engine, runner)
    st.session_state.notice = ""

    st.session_state.pending_label = (
        "Transcribing speech & thinking..." if audio_bytes else "AI is thinking..."
    )
    st.session_state.pending_future = runner.submit(
        engine.handle_turn(
            state,
            audio_bytes=audio_bytes,
            stt_language=stt_language,
            text_input=text_input,
        )
    )


def _render_summary(summary: SessionSummary) -> None:
    with st.container(border=True):
        st.subheader("Session Summary")
        st.markdown(f"**Progress Assessment:** {summary.progress_assessment}")

        st.markdown("**Mistakes & Corrections**")
        if summary.mistakes_overview:
            for idx, m in enumerate(summary.mistakes_overview, 1):
                st.markdown(
                    f"{idx}. ~~{m.original}~~ → **{m.natural_alternative}**  \n"
                    f"   *Hindi:* {m.hindi_explanation}"
                )
        else:
            st.markdown("- No major grammar or vocabulary mistakes were recorded.")

        st.markdown("**3 Things to Practise Next**")
        for idx, item in enumerate(summary.practice_areas[:3], 1):
            st.markdown(f"{idx}. {item}")


@st.fragment(run_every=0.25)
def _poll_pending_turn() -> None:
    """Check every 250ms if the background turn finished; trigger full rerun once done."""
    fut: Optional[concurrent.futures.Future] = st.session_state.pending_future
    if fut is None:
        return
    if not fut.done():
        return

    st.session_state.pending_future = None
    st.session_state.pending_label = ""

    try:
        result: Optional[TurnResult] = fut.result()
    except (concurrent.futures.CancelledError, asyncio.CancelledError):
        st.session_state.notice = "Interrupted — previous turn cancelled cleanly."
        st.rerun(scope="app")
        return
    except (ValueError, TimeoutError, RuntimeError) as exc:
        st.session_state.notice = f"Error: {exc}"
        st.rerun(scope="app")
        return
    except Exception as exc:
        st.session_state.notice = f"Unexpected error: {exc}"
        st.rerun(scope="app")
        return

    if result is None:
        # Superseded by a newer interruption (stale response dropped)
        st.rerun(scope="app")
        return

    c = result.output.to_correction()
    tip = {"better": c.natural_alternative, "hindi": c.hindi_explanation} if c else None

    st.session_state.messages.append({"role": "user", "content": result.user_transcript})
    st.session_state.messages.append(
        {"role": "assistant", "content": result.output.tutor_reply, "tip": tip}
    )
    st.session_state.last_result = result
    st.session_state.last_audio_bytes = _load_audio_bytes(result.audio_path)
    st.rerun(scope="app")


def main() -> None:
    st.set_page_config(page_title="AI English Tutor", layout="centered")
    _init_session_state()

    engine = get_engine()
    runner = get_runner()
    state: SessionState = st.session_state.tutor_state

    if engine is None:
        st.error("`GEMINI_API_KEY` is missing. Add it to `.env` and restart Streamlit.")
        st.stop()

    # --- Minimal Sidebar ---
    with st.sidebar:
        st.header("Session")
        selected_topic = st.selectbox(
            "Topic",
            TOPICS,
            index=TOPICS.index(state.topic) if state.topic in TOPICS else 0,
        )
        stt_label = st.selectbox("Speech Input Language", list(STT_LANG_OPTIONS.keys()))
        stt_lang = STT_LANG_OPTIONS[stt_label]

        if st.button("Start / Reset Session", type="primary", use_container_width=True):
            _cancel_active_work(engine, runner)
            state.reset(selected_topic)
            st.session_state.messages = []
            st.session_state.last_result = None
            st.session_state.summary = None
            st.session_state.notice = ""
            st.session_state.audio_widget_key += 1

            with st.spinner("Starting session..."):
                try:
                    greeting, audio_path = runner.run(engine.start_session_greeting(state))
                    if greeting:
                        st.session_state.messages.append({"role": "assistant", "content": greeting})
                        st.session_state.last_audio_bytes = _load_audio_bytes(audio_path)
                except Exception as exc:
                    st.session_state.notice = f"Could not start session: {exc}"
            st.rerun()

        if st.button("End Session & Summary", use_container_width=True):
            _cancel_active_work(engine, runner)
            with st.spinner("Generating summary..."):
                try:
                    st.session_state.summary = runner.run(engine.generate_summary(state))
                except Exception as exc:
                    st.session_state.notice = f"Could not generate summary: {exc}"
            st.rerun()

        st.divider()
        turns_done = sum(1 for t in state.turns if t.turn_number > 0)
        st.metric("Level", state.proficiency_level, f"{state.proficiency_score}/10")
        st.caption(f"Turns: {turns_done} • Topic: {state.topic}")

        with st.expander("Pipeline Latency & Adaptation Log"):
            last_res: Optional[TurnResult] = st.session_state.last_result
            if last_res:
                st.caption(
                    f"Total: {last_res.total_latency_ms} ms "
                    f"(STT: {last_res.stt_latency_ms} ms | LLM: {last_res.llm_latency_ms} ms | "
                    f"TTS: {last_res.tts_latency_ms} ms)"
                )
            if state.adaptation_log:
                for ev in state.adaptation_log[-5:]:
                    st.caption(f"• {ev}")
            else:
                st.caption("No level shifts yet.")

    # --- Clean Main View ---
    st.title("AI English Tutor")
    st.caption(f"**{state.topic}** • {state.proficiency_level} ({state.proficiency_score}/10)")

    if st.session_state.notice:
        st.warning(st.session_state.notice)

    if not st.session_state.messages:
        st.info("Pick a topic in the sidebar and click **Start / Reset Session** to begin.")
    else:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("tip"):
                    st.caption(
                        f"**Better:** {msg['tip']['better']}  \n"
                        f"**Hindi:** {msg['tip']['hindi']}"
                    )

    # Live non-blocking processing bar with clickable Stop / Interrupt button
    if st.session_state.pending_future is not None:
        status_col, cancel_col = st.columns([4, 1])
        with status_col:
            st.info(st.session_state.pending_label or "AI is thinking...")
        with cancel_col:
            if st.button("Stop / Interrupt", key="interrupt_processing", use_container_width=True):
                _cancel_active_work(
                    engine,
                    runner,
                    notice="Interrupted while processing — speak or type your new question.",
                )
                st.rerun()
        _poll_pending_turn()

    # Tutor audio playback bar with clickable Stop / Interrupt button
    elif st.session_state.last_audio_bytes:
        audio_col, stop_col = st.columns([4, 1])
        with audio_col:
            st.audio(st.session_state.last_audio_bytes, format="audio/mp3", autoplay=True)
        with stop_col:
            if st.button("Stop / Interrupt", key="interrupt_audio", use_container_width=True):
                _cancel_active_work(
                    engine,
                    runner,
                    notice="Interrupted tutor audio — speak or type whenever you're ready.",
                )
                st.rerun()

    # Voice & Text inputs stay active even while processing (sending a new turn cancels the old one)
    recorded_audio = st.audio_input(
        "Speak in English, Hinglish, or Hindi",
        key=f"mic_{st.session_state.audio_widget_key}",
    )
    if recorded_audio is not None:
        raw_bytes = recorded_audio.getvalue()
        audio_hash = hashlib.md5(raw_bytes).hexdigest()
        if audio_hash != st.session_state.last_audio_hash:
            st.session_state.last_audio_hash = audio_hash
            st.session_state.audio_widget_key += 1
            _submit_turn(engine, runner, audio_bytes=raw_bytes, stt_language=stt_lang)
            st.rerun()

    typed_msg = st.chat_input("Or type a message (sending mid-turn cancels the previous request)...")
    if typed_msg:
        _submit_turn(engine, runner, text_input=typed_msg)
        st.rerun()

    if st.session_state.summary is not None:
        _render_summary(st.session_state.summary)


if __name__ == "__main__":
    main()
