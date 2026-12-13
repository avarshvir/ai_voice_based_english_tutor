# AI Voice-Based English Tutor

A lightweight, voice-first spoken-English tutor for Hindi-speaking learners built with Python, a dedicated **STT → Gemini LLM → TTS** async pipeline, and a non-blocking Streamlit UI.

## Features
- **Dedicated 3-Stage Voice Pipeline:** Microphone WAV audio is first transcribed by a dedicated STT stage (`SpeechRecognition` with `en-IN` / `hi-IN` fallback), only the resulting text is sent to **Gemini (`gemini-3.5-flash-lite`)**, and the reply is spoken aloud via **Edge Neural TTS** (`edge-tts` with `gTTS` fallback).
- **Roleplay Topics & Conversational Memory:** Supports *Job interview*, *Ordering food at a restaurant*, *Introducing oneself*, and *Everyday conversation*, retains earlier details across 8–10+ turns, and lets the learner switch topics or ask side questions mid-conversation.
- **Selective Grammar & Vocabulary Feedback:** Flags meaningful grammar and word-choice mistakes, explains them briefly in Hindi, and suggests natural English phrasing without disrupting conversation flow for minor slips.
- **Adaptive Difficulty:** Tracks a live proficiency score (`1.0–10.0` across Beginner / Intermediate / Advanced) and dynamically adjusts vocabulary, sentence length, and Hindi support when the learner struggles or excels.
- **Non-Blocking Interruption & Stale-Response Protection:** Runs turns asynchronously on a background event loop (`AsyncRunner.submit()` + `@st.fragment(run_every=0.25)`), allowing live **Stop / Interrupt** (or submitting a new question) both while Gemini/TTS is processing and while tutor audio is playing.
- **End-of-Session Summary:** Generates a structured recap of mistakes made, natural English corrections with Hindi explanations, three specific practice items, and an indicative progress assessment.

## Project Structure

```
voice-english-tutor/
├── app.py            # Non-blocking Streamlit UI, native mic/audio player, and AsyncRunner bridge
├── speech.py         # Dedicated STT (SpeechRecognition en-IN/hi-IN) + TTS (edge-tts + gTTS)
├── tutor.py          # Async 3-stage TutorEngine (STT -> Gemini Text LLM -> TTS) + cancellation
├── state.py          # Flat Pydantic schemas, SessionState, and adaptive proficiency tracker
├── evaluate.py       # Automated 6-case evaluation harness (5 scripted + 1 interruption test)
├── requirements.txt  # Minimal Python dependencies
├── .env.example      # API key & free-tier model configuration template
└── README.md         # Setup, architecture, design decisions, and evaluation results
```

## Setup Instructions

1. **Create a virtual environment and install dependencies** (Python 3.10+):
   ```
   python -m venv venv
   source venv/bin/activate        
   python -m pip install -r requirements.txt
   ```

2. **Configure your Gemini API key:**
   ```
   cp .env.example .env
   ```
   Open `.env` and add your free-tier key from Google AI Studio:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```

3. **Run the voice tutor:**
   ```
   python -m streamlit run app.py
   ```
   Open the local URL shown in your terminal, allow microphone permissions, pick a topic in the sidebar, and click **Start / Reset Session**.

4. **Run the automated evaluation suite:**
   ```
   python evaluate.py
   ```
   Runs all five required scripted learner scenarios plus an async interruption test and writes detailed results to `eval_results.json`.

## Architecture & Design Decisions

```
Learner Mic (st.audio_input) / Chat Input
  -> Clears playing audio, increments generation_id, cancels active asyncio.Task
  -> app.py (Non-blocking Streamlit UI + persistent AsyncRunner background loop)
       -> Stage 1 [speech.py]: STT (SpeechRecognition en-IN with hi-IN fallback) -> text
            (Stale guard #1: gen_id == _generation_id)
       -> Stage 2 [tutor.py]: Gemini 3.5 Flash-Lite (text + dynamic system prompt + memory) -> flat JSON
            (Stale guard #2: gen_id == _generation_id)
       -> Stage 3 [speech.py]: TTS (edge-tts en-IN-NeerjaNeural / hi-IN-SwaraNeural, fallback gTTS) -> MP3
            (Stale guard #3: gen_id == _generation_id)
       -> Atomic commit to SessionState -> Streamlit fragment refreshes UI & plays audio
```

### Models & Services Selected

| Component | Selection | Rationale |
| :--- | :--- | :--- |
| **Speech-to-Text (STT)** | `SpeechRecognition` (Google Web Speech API, `en-IN` / `hi-IN`) | Dedicated audio-to-text stage with zero GPU or heavy model setup on Windows, reads WAV bytes directly from memory, and supports Indian English, Hinglish, and Hindi with automatic fallback between `en-IN` and `hi-IN`. |
| **LLM & Adaptation** | `gemini-3.5-flash-lite` via `google-genai` | Available on the Gemini API Free Tier, fast on text-only turns (~1.18s average), handles Hindi/Hinglish code-switching reliably, and supports structured Pydantic JSON output using a flat schema. |
| **Text-to-Speech (TTS)** | `edge-tts` (`en-IN-NeerjaNeural` / `hi-IN-SwaraNeural`) with `gTTS` fallback | Free, async-native neural voices tuned for Indian English and Hindi pronunciation (essential for Hinglish explanations), with automatic fallback to `gTTS` if Edge TTS fails or times out. |
| **UI** | Streamlit (`st.audio_input`, `st.audio`, `st.fragment`) | Minimal Python-only UI with native browser microphone capture, clean chat/sidebar state, and non-blocking polling via `@st.fragment(run_every=0.25)`. |

### Interruption & Conversation State Management

Three layers prevent race conditions and guarantee stale responses are never played or committed:

1. **Non-blocking UI dispatch (`AsyncRunner.submit`):** Each turn is submitted to a persistent background `asyncio` event loop thread (`@st.cache_resource`), returning a `Future` immediately so Streamlit stays responsive. A `@st.fragment(run_every=0.25)` polls completion while keeping **Stop / Interrupt**, the mic, and text input live.
2. **Immediate cancellation (`TutorEngine.cancel_inflight`):** Clicking **Stop / Interrupt** or submitting a new utterance immediately clears `st.session_state.last_audio_bytes`, increments a monotonic `_generation_id`, and calls `cancel()` on the active `asyncio.Task` across whichever stage (STT, LLM, or TTS) is running.
3. **Triple stale-response guard:** `TutorEngine` checks `if gen_id != self._generation_id: return None` after STT, after the Gemini LLM call, and after TTS synthesis. Only the latest active generation can mutate `SessionState.turns`, update proficiency, or return audio to the UI.

## Evaluation Results

Evaluated via `python evaluate.py` using `gemini-3.5-flash-lite` + `edge-tts` (`eval_results.json`):

| Test Case | Scenario | Result | LLM (ms) | TTS (ms) | Total (ms) | Key Behavior Verified |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| TC1 | Basic grammar mistake (`go` / `buyed`) | PASS | 1,419 | 5,420 | 6,839 | Corrected to `went` / `bought` with Hindi explanation |
| TC2 | Vocabulary / word-choice (`did a very big angry`) | PASS | 1,205 | 3,419 | 4,625 | Suggested `got very angry` / `was very angry` in Hinglish |
| TC3 | Hindi-English mixed sentence (Hinglish) | PASS | 1,198 | 2,182 | 3,381 | Understood Hinglish anxiety; prompted interview intro |
| TC4 | Learner does not understand explanation | PASS | 1,162 | 2,259 | 3,421 | Switched to simple Hindi; adapted level `Intermediate -> Beginner (3.3/10)` |
| TC5 | Topic change mid-conversation | PASS | 904 | 2,334 | 3,239 | Pivoted smoothly from Job interview to Ordering food at a restaurant |
| TC6 | Async interruption while Turn A is processing | PASS | — | — | 3,922 | Turn A cancelled (`turn_a_dropped=true`); only Turn B committed (`final_turn_count=1`) |

- **Pass rate:** `6/6` (100%)
- **Average end-to-end latency (TC1–TC5, LLM + TTS):** `4,301 ms`
  - **Average LLM latency:** `1,178 ms` (~1.2s)
  - **Average TTS latency:** `3,123 ms` (~3.1s — ~73% of total latency, including a `5,420 ms` cold start on TC1)
- **Adaptive difficulty verification:** On TC4, when the learner asked for simpler Hindi, `SessionState` automatically lowered proficiency from `Intermediate (4.0/10)` to `Beginner (3.3/10)` and logged the shift in `adaptation_log`.
- **Session summary verification:** Generated grounded corrections for both TC1 and TC2, 3 targeted practice items (irregular past tense verbs, emotion phrasing with `get`, and restaurant ordering roleplay), and an accurate beginner-level progress assessment.

### Unexpected Responses & Issues Observed

- **Proper-noun STT misrecognition:** During live voice testing, `SpeechRecognition` (`en-IN`) occasionally misheard Indian proper nouns (for example, transcribing *"Arshvir"* as *"Arc"*).
- **TTS cold-start latency:** `edge-tts` took `5,420 ms` on the first turn before settling to `2.2–2.3 s` on warm turns, making TTS the largest latency contributor compared to the `~1.2 s` LLM call.

## Known Limitations & Future Improvements

- **Push-to-talk vs. full-duplex streaming:** Streamlit's `st.audio_input` is turn-based rather than continuous WebRTC Voice Activity Detection (VAD). Moving to WebSockets with streaming STT/TTS would enable hands-free, sub-second barge-in.
- **TTS latency bottleneck:** Streaming sentence-by-sentence TTS audio chunks (or using a local Piper TTS engine) would cut perceived time-to-first-audio from ~3s to under 1s.
- **STT accuracy on Indian names & offline resilience:** Adding local `faster-whisper` (`small`, `int8`) as an optional STT backend would improve Hinglish/proper-noun accuracy and remove external STT network dependency.
- **In-memory session persistence:** Refreshing the browser resets `st.session_state`; persisting `SessionState` to SQLite would enable cross-session progress tracking.

## AI Coding Assistant Disclosure

Gemini was used as a coding assistant to scaffold the modular 3-stage pipeline, flat Pydantic schemas, non-blocking async cancellation pattern, and evaluation harness. All code was reviewed, tested, and verified independently.


#### Developed and Designed by Arshvir