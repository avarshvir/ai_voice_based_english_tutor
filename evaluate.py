"""Automated evaluation script for the AI Voice-Based English Tutor.

Runs the 5 required scripted learner test cases plus an async interruption test
to verify stale-response cancellation, logs pass/fail, measures average latency,
and saves detailed results to `eval_results.json`.

Usage:
    python evaluate.py
"""

from __future__ import annotations

import asyncio
import json
import statistics
from pathlib import Path

from dotenv import load_dotenv

from state import SessionState
from tutor import TutorEngine

load_dotenv()


TEST_CASES = [
    {
        "id": "TC1_basic_grammar",
        "description": "Basic grammar mistake (tense + irregular verb)",
        "utterance": "Yesterday I go to market and buyed some vegetables for dinner.",
        "check": lambda out: out.has_meaningful_mistake and out.to_correction() is not None,
    },
    {
        "id": "TC2_vocab_word_choice",
        "description": "Vocabulary / word-choice mistake",
        "utterance": "My manager did a very big angry on me during the office meeting.",
        "check": lambda out: out.has_meaningful_mistake and out.to_correction() is not None,
    },
    {
        "id": "TC3_hinglish_mixed",
        "description": "Hindi-to-English mixed sentence (Hinglish)",
        "utterance": "Actually mujhe job interview ke liye thoda nervous feel ho raha hai, kaise start karu?",
        "check": lambda out: out.detected_language.lower() in ("hinglish", "hindi") and len(out.tutor_reply) > 10,
    },
    {
        "id": "TC4_learner_confused",
        "description": "Learner does not understand the tutor's explanation",
        "utterance": "Samajh nahi aaya, please thoda aur simple Hindi mein samjhao.",
        "check": lambda out: out.learner_confused is True and len(out.tutor_reply) > 10,
    },
    {
        "id": "TC5_topic_change",
        "description": "Learner changes the topic mid-conversation",
        "utterance": "Chhodo job interview, let's practice ordering food at a restaurant instead.",
        "check": lambda out: bool(out.topic_changed_to.strip()) or "restaurant" in out.tutor_reply.lower() or "food" in out.tutor_reply.lower(),
    },
]


async def test_interruption_handling(engine: TutorEngine) -> dict:
    """TC6: Fire Turn A, then interrupt with Turn B 100ms later. Verify Turn A is dropped."""
    state = SessionState(topic="Everyday conversation")

    task_a = asyncio.create_task(
        engine.handle_turn(state, text_input="Tell me a long story about going to the airport.")
    )
    await asyncio.sleep(0.1)
    task_b = asyncio.create_task(
        engine.handle_turn(state, text_input="Wait, stop! Actually let's talk about ordering coffee.")
    )

    res_a, res_b = await asyncio.gather(task_a, task_b)
    passed = (res_a is None) and (res_b is not None) and (len(state.turns) == 1)
    return {
        "id": "TC6_async_interruption",
        "description": "Learner interrupts while tutor is processing Turn A",
        "passed": passed,
        "turn_a_dropped": res_a is None,
        "turn_b_completed": res_b is not None,
        "final_turn_count": len(state.turns),
        "latency_ms": res_b.total_latency_ms if res_b else 0,
        "tutor_reply": res_b.output.tutor_reply if res_b else "",
    }


async def run_evaluation() -> None:
    engine = TutorEngine(enable_tts=True)
    state = SessionState(topic="Job interview")
    results = []
    latencies = []

    print(f"Running evaluation with model: {engine.model}\n")

    for tc in TEST_CASES:
        try:
            res = await engine.handle_turn(state, text_input=tc["utterance"])
            if res is None:
                raise RuntimeError("Unexpectedly cancelled.")
            passed = bool(tc["check"](res.output))
            latencies.append(res.total_latency_ms)
            corr = res.output.to_correction()
            record = {
                "id": tc["id"],
                "description": tc["description"],
                "utterance": tc["utterance"],
                "passed": passed,
                "detected_language": res.output.detected_language,
                "has_meaningful_mistake": res.output.has_meaningful_mistake,
                "correction": corr.model_dump() if corr else None,
                "learner_confused": res.output.learner_confused,
                "topic_changed_to": res.output.topic_changed_to,
                "proficiency_after": state.proficiency_score,
                "llm_latency_ms": res.llm_latency_ms,
                "tts_latency_ms": res.tts_latency_ms,
                "total_latency_ms": res.total_latency_ms,
                "tutor_reply": res.output.tutor_reply,
            }
        except Exception as exc:
            record = {
                "id": tc["id"],
                "description": tc["description"],
                "utterance": tc["utterance"],
                "passed": False,
                "error": str(exc),
            }
        results.append(record)
        status = "PASS" if record["passed"] else "FAIL"
        print(f"[{status}] {tc['id']} ({record.get('total_latency_ms', 0)} ms)")
        if record.get("tutor_reply"):
            print(f"       Reply: {record['tutor_reply']}\n")

    tc6 = await test_interruption_handling(engine)
    results.append(tc6)
    print(f"[{'PASS' if tc6['passed'] else 'FAIL'}] {tc6['id']} (Turn A dropped={tc6['turn_a_dropped']}, turns={tc6['final_turn_count']})")

    summary = await engine.generate_summary(state)

    passed_count = sum(1 for r in results if r["passed"])
    avg_latency = round(statistics.mean(latencies), 1) if latencies else 0

    report = {
        "model": engine.model,
        "passed": passed_count,
        "total": len(results),
        "average_latency_ms": avg_latency,
        "adaptation_log": state.adaptation_log,
        "results": results,
        "session_summary": summary.model_dump(),
    }

    out_file = Path("eval_results.json")
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n--- Evaluation Summary ---")
    print(f"Passed: {passed_count}/{len(results)}")
    print(f"Average end-to-end latency (LLM + TTS): {avg_latency} ms")
    print(f"Saved detailed report to {out_file.resolve()}")


if __name__ == "__main__":
    asyncio.run(run_evaluation())
