# Core async 3-stage AI Tutor engine: STT -> Gemini LLM -> TTS.


from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass
from typing import Optional

from google import genai
from google.genai import types

from speech import synthesize_speech, transcribe_audio
from state import SessionState, SessionSummary, TurnRecord, TutorTurnOutput

DEFAULT_MODEL = "gemini-3.5-flash-lite"
LLM_TIMEOUT_SECONDS = 30.0


@dataclass
class TurnResult:
    """Result returned to the UI or evaluation harness for a completed turn."""

    user_transcript: str
    output: TutorTurnOutput
    audio_path: Optional[str]
    stt_latency_ms: int
    llm_latency_ms: int
    tts_latency_ms: int
    total_latency_ms: int
    adaptation_event: Optional[str] = None


def _difficulty_guidelines(level: str) -> str:
    if level == "Beginner":
        return (
            "Learner level: BEGINNER. Use very short, simple English sentences (6-10 words), "
            "everyday vocabulary, and warm Hindi support whenever needed. Ask easy one-step questions."
        )
    if level == "Intermediate":
        return (
            "Learner level: INTERMEDIATE. Use natural conversational English with moderate vocabulary. "
            "Keep explanations of mistakes brief in Hindi/Hinglish, and ask open-ended follow-up questions."
        )
    return (
        "Learner level: ADVANCED. Use natural idioms, nuanced phrasing, and follow-up probes "
        "(e.g., asking for reasons, examples, or professional tone). Use Hindi only if the learner asks."
    )


def build_system_instruction(state: SessionState) -> str:
    """Build the dynamic system prompt reflecting topic, proficiency, and recent memory."""
    recent_mistakes = (
        "; ".join(f"'{m.original}' -> '{m.natural_alternative}'" for m in state.mistakes[-5:])
        or "None yet."
    )
    return f"""You are AI English Tutor, a warm, encouraging spoken-English tutor for Hindi-speaking learners.

CURRENT ROLEPLAY TOPIC: {state.topic}
{_difficulty_guidelines(state.proficiency_level)} (Score: {state.proficiency_score}/10)

CONVERSATION MEMORY (earlier turns):
{state.format_recent_history()}

RECENT MISTAKES TO KEEP IN MIND (do not repeat old lectures):
{recent_mistakes}

RULES:
1. Understand Hindi, Hinglish, and English accurately. Copy the learner's text into `user_transcript`.
2. Sustain a natural, engaging conversation about the current topic. Remember facts the learner shared earlier.
3. If the learner asks to change the topic or asks a side question, follow their lead immediately and set `topic_changed_to` to the new topic (otherwise empty string "").
4. GRAMMAR & VOCABULARY CORRECTION:
   - Only set `has_meaningful_mistake = true` for clear grammar or awkward word-choice errors.
   - Ignore tiny slips or natural filler words so the conversation flows smoothly.
   - When correcting: fill `mistake_original`, `natural_alternative`, and `hindi_explanation`, briefly explain in simple Hindi/Hinglish inside `tutor_reply`, give the natural English phrasing, and smoothly continue the conversation with a follow-up question.
   - When NOT correcting: set `mistake_original`, `natural_alternative`, and `hindi_explanation` to empty strings "".
5. CONFUSION HANDLING:
   - If the learner says they didn't understand or seems stuck, set `learner_confused = true`, explain the idea simply in Hindi (set `reply_language = "hi-IN"` if mostly Hindi), and give an easy prompt they can try repeating.
6. KEEP SPOKEN REPLIES SHORT: 2 to 4 natural sentences maximum (no markdown bullets or emojis in `tutor_reply`) so voice playback feels fast and conversational.
"""


class TutorEngine:
    """Orchestrates the async STT -> LLM -> TTS pipeline with interruption safety."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        enable_tts: bool = True,
    ) -> None:
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Copy .env.example to .env and add your Gemini API key."
            )
        self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
        self.client = genai.Client(api_key=key)
        self.enable_tts = enable_tts

        # Interruption & stale-response control
        self._generation_id: int = 0
        self._active_task: Optional[asyncio.Task] = None

    @property
    def current_generation_id(self) -> int:
        return self._generation_id

    def cancel_inflight(self) -> int:
        """Invalidate any in-flight turn immediately and cancel its asyncio Task."""
        self._generation_id += 1
        if self._active_task and not self._active_task.done():
            self._active_task.cancel()
        return self._generation_id

    async def start_session_greeting(self, state: SessionState) -> tuple[str, Optional[str]]:
        """Generate a dynamic opening prompt for the chosen topic (never hardcoded)."""
        gen_id = self.cancel_inflight()
        prompt = (
            f"Start a friendly roleplay session on the topic '{state.topic}' for a Hindi-speaking "
            "English learner. Greet them warmly in 2 short English sentences (with a tiny Hindi welcome "
            "like 'Namaste!') and ask your first easy opening question. Plain spoken text only."
        )
        try:
            response = await asyncio.wait_for(
                self.client.aio.models.generate_content(
                    model=self.model,
                    contents=prompt,
                ),
                timeout=LLM_TIMEOUT_SECONDS,
            )
            greeting = (response.text or "").strip()
        except asyncio.TimeoutError as exc:
            raise TimeoutError("Gemini took too long to start the session. Please try again.") from exc
        except Exception as exc:
            raise RuntimeError(f"Could not start session with Gemini API: {exc}") from exc

        if gen_id != self._generation_id:
            return "", None

        audio_path = await synthesize_speech(greeting, "en-IN") if self.enable_tts else None
        if gen_id != self._generation_id:
            return "", None

        state.turns.append(
            TurnRecord(
                turn_number=0,
                user_text="[Session started]",
                tutor_text=greeting,
                detected_language="English",
                proficiency_after=state.proficiency_score,
            )
        )
        return greeting, audio_path

    async def handle_turn(
        self,
        state: SessionState,
        *,
        audio_bytes: Optional[bytes] = None,
        stt_language: str = "en-IN",
        text_input: Optional[str] = None,
    ) -> Optional[TurnResult]:
        """Run STT -> LLM -> TTS with automatic cancellation of any previous in-flight turn.

        Returns None if this turn was superseded/cancelled by a newer learner interruption.
        """
        my_gen_id = self.cancel_inflight()

        task = asyncio.create_task(
            self._run_turn_pipeline(
                state=state,
                gen_id=my_gen_id,
                audio_bytes=audio_bytes,
                stt_language=stt_language,
                text_input=text_input,
            )
        )
        self._active_task = task
        try:
            return await task
        except asyncio.CancelledError:
            return None

    async def _run_turn_pipeline(
        self,
        state: SessionState,
        gen_id: int,
        audio_bytes: Optional[bytes],
        stt_language: str,
        text_input: Optional[str],
    ) -> Optional[TurnResult]:
        t0 = time.perf_counter()

        # --- Stage 1: Dedicated Speech-to-Text (audio -> text) ---
        stt_ms = 0
        if audio_bytes is not None:
            t_stt = time.perf_counter()
            user_text = await transcribe_audio(audio_bytes, stt_language=stt_language)
            stt_ms = int((time.perf_counter() - t_stt) * 1000)
        elif text_input and text_input.strip():
            user_text = text_input.strip()
        else:
            raise ValueError("Please record your voice or type a message.")

        # Stale guard #1 (after STT)
        if gen_id != self._generation_id:
            return None

        # --- Stage 2: Dedicated Text LLM Call (transcribed text -> structured JSON) ---
        t_llm = time.perf_counter()
        try:
            response = await asyncio.wait_for(
                self.client.aio.models.generate_content(
                    model=self.model,
                    contents=f"Learner said: {user_text}",
                    config=types.GenerateContentConfig(
                        system_instruction=build_system_instruction(state),
                        response_mime_type="application/json",
                        response_schema=TutorTurnOutput,
                        temperature=0.6,
                    ),
                ),
                timeout=LLM_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError as exc:
            raise TimeoutError(
                f"Gemini timed out after {int(LLM_TIMEOUT_SECONDS)}s. Please try again."
            ) from exc
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Gemini API error: {exc}") from exc

        llm_ms = int((time.perf_counter() - t_llm) * 1000)

        # Stale guard #2 (after LLM)
        if gen_id != self._generation_id:
            return None

        output = TutorTurnOutput.model_validate_json(response.text)
        output.user_transcript = user_text

        # --- Stage 3: Dedicated Text-to-Speech (tutor reply -> MP3 audio) ---
        t_tts = time.perf_counter()
        reply_audio: Optional[str] = None
        if self.enable_tts:
            reply_audio = await synthesize_speech(output.tutor_reply, output.reply_language)
        tts_ms = int((time.perf_counter() - t_tts) * 1000)

        # Stale guard #3 (after TTS, before mutating session state)
        if gen_id != self._generation_id:
            return None

        # Atomic state commit (only reached if this turn is still the active generation)
        if output.topic_changed_to and output.topic_changed_to.strip():
            state.topic = output.topic_changed_to.strip()

        adaptation_event = state.update_proficiency(
            delta=output.proficiency_delta,
            confused=output.learner_confused,
            note=output.proficiency_note,
        )

        correction = output.to_correction()
        if correction:
            state.mistakes.append(correction)

        total_ms = int((time.perf_counter() - t0) * 1000)
        user_turn_num = sum(1 for t in state.turns if t.turn_number > 0) + 1
        state.turns.append(
            TurnRecord(
                turn_number=user_turn_num,
                user_text=user_text,
                tutor_text=output.tutor_reply,
                detected_language=output.detected_language,
                correction=correction,
                proficiency_after=state.proficiency_score,
                latency_ms=total_ms,
            )
        )

        return TurnResult(
            user_transcript=user_text,
            output=output,
            audio_path=reply_audio,
            stt_latency_ms=stt_ms,
            llm_latency_ms=llm_ms,
            tts_latency_ms=tts_ms,
            total_latency_ms=total_ms,
            adaptation_event=adaptation_event,
        )

    async def generate_summary(self, state: SessionState) -> SessionSummary:
        """Generate an end-of-session written summary from actual conversation turns."""
        if not state.turns:
            return SessionSummary(
                mistakes_overview=[],
                practice_areas=[
                    "Start a voice session and speak for at least 5 turns.",
                    "Try mixing English with Hindi when you get stuck.",
                    "Practise answering follow-up questions in full sentences.",
                ],
                progress_assessment="No conversation turns recorded yet.",
            )

        transcript_text = state.format_recent_history(max_turns=30)
        mistakes_text = "\n".join(
            f"- Original: {m.original} | Better: {m.natural_alternative} | Hindi: {m.hindi_explanation}"
            for m in state.mistakes
        ) or "No major grammar mistakes logged."

        prompt = f"""Review this English tutoring session for a Hindi-speaking learner and produce a clear end-of-session summary.

Topic: {state.topic}
Starting proficiency: {state.initial_proficiency}/10 -> Ending proficiency: {state.proficiency_score}/10 ({state.proficiency_level})
Adaptation events: {state.adaptation_log or ['None']}

Transcript:
{transcript_text}

Logged mistakes:
{mistakes_text}

Return:
1. `mistakes_overview`: key mistakes made, with natural English corrections and brief Hindi explanations.
2. `practice_areas`: exactly 3 specific, actionable things the learner should practise next.
3. `progress_assessment`: encouraging, concrete assessment of their current level and progress during the session.
"""
        try:
            response = await asyncio.wait_for(
                self.client.aio.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=SessionSummary,
                        temperature=0.4,
                    ),
                ),
                timeout=LLM_TIMEOUT_SECONDS,
            )
            return SessionSummary.model_validate_json(response.text)
        except Exception as exc:
            raise RuntimeError(f"Could not generate session summary: {exc}") from exc
