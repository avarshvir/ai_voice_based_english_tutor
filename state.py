# data model and session state management

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
from pydantic import BaseModel, Field


TOPICS = [
    "Job interview",
    "Ordering food at a restaurant",
    "Introducing oneself",
    "Everyday conversation",
]


class GrammarCorrection(BaseModel):
    """Structured grammar or word-choice correction for a single turn."""

    original: str = Field(description="The learner's phrase containing the mistake.")
    natural_alternative: str = Field(description="A natural, idiomatic English phrasing.")
    hindi_explanation: str = Field(
        description="A brief, friendly 1-2 sentence explanation in simple Hindi/Hinglish."
    )


class TutorTurnOutput(BaseModel):
    """Flat, Gemini-safe JSON schema returned for each conversational turn."""

    user_transcript: str = Field(
        description="Exact transcript of what the learner said (preserving Hindi, Hinglish, or English)."
    )
    detected_language: str = Field(
        description="One of: English, Hinglish, or Hindi."
    )
    tutor_reply: str = Field(
        description=(
            "Spoken response to read aloud (2-4 concise sentences). Speak mostly in English "
            "adapted to the learner's level; include brief Hindi explanation when correcting "
            "a meaningful mistake or when the learner is stuck."
        )
    )
    reply_language: str = Field(
        description="Use 'hi-IN' if the reply is mostly Hindi, otherwise 'en-IN'."
    )
    has_meaningful_mistake: bool = Field(
        description=(
            "True ONLY if there is a clear grammar or word-choice mistake worth teaching. "
            "Set False for minor slips so conversation flow is not disrupted."
        )
    )
    mistake_original: str = Field(
        description="Learner phrase with the mistake (empty string if has_meaningful_mistake is false)."
    )
    natural_alternative: str = Field(
        description="More natural English phrasing (empty string if has_meaningful_mistake is false)."
    )
    hindi_explanation: str = Field(
        description="Brief 1-2 sentence Hindi explanation (empty string if has_meaningful_mistake is false)."
    )
    learner_confused: bool = Field(
        description="True if the learner says they did not understand or asks for simpler Hindi help."
    )
    topic_changed_to: str = Field(
        description="New topic name if the learner switched topics mid-conversation, else empty string."
    )
    proficiency_delta: int = Field(
        description="Adjust learner proficiency: 1 for strong/fluent turn, 0 for steady, -1 if struggling."
    )
    proficiency_note: str = Field(
        description="Short 1-line reason for the proficiency assessment."
    )

    def to_correction(self) -> Optional[GrammarCorrection]:
        if self.has_meaningful_mistake and (self.natural_alternative or self.hindi_explanation):
            return GrammarCorrection(
                original=self.mistake_original or self.user_transcript,
                natural_alternative=self.natural_alternative,
                hindi_explanation=self.hindi_explanation,
            )
        return None


class SessionSummary(BaseModel):
    """Structured end-of-session report."""

    mistakes_overview: list[GrammarCorrection] = Field(
        description="Key mistakes made during the session with corrections and Hindi explanations."
    )
    practice_areas: list[str] = Field(
        description="Exactly 3 specific, actionable things the learner should practise next."
    )
    progress_assessment: str = Field(
        description="Indicative assessment of the learner's English level, strengths, and progress."
    )


@dataclass
class TurnRecord:
    """Single completed conversation turn stored in session memory."""

    turn_number: int
    user_text: str
    tutor_text: str
    detected_language: str
    correction: Optional[GrammarCorrection] = None
    proficiency_after: float = 4.0
    latency_ms: int = 0


@dataclass
class SessionState:
    """Tracks conversation history, adaptive proficiency, and active mistakes."""

    topic: str = TOPICS[0]
    proficiency_score: float = 4.0  # Scale: 1.0 (Beginner) to 10.0 (Advanced)
    initial_proficiency: float = 4.0
    turns: list[TurnRecord] = field(default_factory=list)
    mistakes: list[GrammarCorrection] = field(default_factory=list)
    adaptation_log: list[str] = field(default_factory=list)

    @property
    def proficiency_level(self) -> str:
        if self.proficiency_score < 4.0:
            return "Beginner"
        if self.proficiency_score < 7.0:
            return "Intermediate"
        return "Advanced"

    def update_proficiency(self, delta: int, confused: bool, note: str) -> Optional[str]:
        """Update proficiency score and record an adaptation event if the tier shifts."""
        prev_level = self.proficiency_level
        clamped = max(-1, min(1, int(delta)))
        step = -0.7 if confused else (clamped * 0.5)
        self.proficiency_score = max(1.0, min(10.0, round(self.proficiency_score + step, 1)))
        new_level = self.proficiency_level

        event: Optional[str] = None
        if new_level != prev_level:
            event = (
                f"Turn {len(self.turns) + 1}: Adapted level {prev_level} -> {new_level} "
                f"(score {self.proficiency_score}/10). {note}"
            )
        elif confused:
            event = (
                f"Turn {len(self.turns) + 1}: Simplified explanation in Hindi after learner confusion "
                f"(score {self.proficiency_score}/10)."
            )

        if event:
            self.adaptation_log.append(event)
        return event

    def format_recent_history(self, max_turns: int = 12) -> str:
        """Return compact conversation history for LLM context window."""
        if not self.turns:
            return "(No prior turns yet.)"
        recent = self.turns[-max_turns:]
        lines = []
        for t in recent:
            lines.append(f"Learner ({t.detected_language}): {t.user_text}")
            lines.append(f"Tutor: {t.tutor_text}")
        return "\n".join(lines)

    def reset(self, topic: str) -> None:
        self.topic = topic
        self.proficiency_score = 4.0
        self.initial_proficiency = 4.0
        self.turns.clear()
        self.mistakes.clear()
        self.adaptation_log.clear()
