# OmniTrainer: Multimodal Customer Service Trainer

Udacity MS in AI (Woolf) - Generative AI (nd608) - Project 3

A multimodal content-moderation trainer built with **PydanticAI + Google Gemini**, a **Gradio** chat interface and
**Arize Phoenix** tracing. A customer-service trainee chats with an AI customer that plays a complaining ACME
Corporation customer. Every trainee message (text, image, video or audio) is moderated **before** it reaches the
customer agent. Flagged messages are not sent; the trainee instead sees a notice and the moderation rationale in the
*Moderation Agent Feedback* panel.

## Contents of this submission

| Path | Description |
|---|---|
| `RUN_EVIDENCE.pdf` | **Required evidence**: summary page, full pytest output (53/53 passed), full text evaluation output (91.7%), full image evaluation output (100.0%), Gradio screenshot of a flagged message with its rationale, and Phoenix screenshot showing the trace spans (plus enlarged crops for legibility). All captured from the live Udacity workspace run with the Gemini API. |
| `README.md` | This file |
| `multimodal_moderation/` | Application package: agents (text, image, video, audio, customer), structured moderation result types, Gradio app, FastAPI app, tracing |
| `evals/` | pydantic-evals datasets and evaluators for text, image, audio and video, plus test media in `evals/test_data/` |
| `tests/` | Starter tests plus `test_extra_tracing_and_flow.py` (8 extra tests for tracing, the flagged path, media handling and eval wiring) |
| `SOLUTION_NOTES.md` | Short list of implemented files |
| `LOCAL_PYTEST_OUTPUT.txt` | Earlier local pytest run (mocked backend, no network) |
| `env.example` | Template for `.env` (placeholders only, no secrets) |
| `pyproject.toml`, `uv.lock`, `requirements*.txt` | Dependencies |

No `.env` file or API key is included. Create your own `.env` from `env.example`.

## Implementation summary

1. **Structured outputs** (`multimodal_moderation/types/moderation_result.py`): `ModerationResult` requires a `rationale: str`.
   Subclasses add required boolean flags with no defaults: text (`contains_pii`, `is_unfriendly`, `is_unprofessional`),
   image/video (`contains_pii`, `is_disturbing`, `is_low_quality`) and audio (`AudioModerationResult`).
2. **Text agent** (`agents/text_agent.py`): detects PII, unfriendly and unprofessional text and returns `TextModerationResult`.
3. **Image agent** (`agents/image_agent.py`): sends the image as `BinaryContent` and detects PII, disturbing and low-quality images.
4. **Gradio app** (`gradio_app.py`): `ChatInterface` accepting text plus multiple files; moderation runs first; conversation
   state and history are kept; flagged content is replaced by a notice, the rationale is shown, and the customer agent is
   **not** called; safe turns call `customer_agent.run` asynchronously with the history (media passed as `BinaryContent`).
5. **Tracing** (`tracing.py`, `gradio_app.py`): spans `moderate_text`, `chat_turn` and `conversation` (with `session.id`);
   flagged turns record the rationale as `feedback`, and each rejected (flagged) text or media message also emits a dedicated `feedback` span (created with `tracer.start_as_current_span("feedback")`, attributes `session.id` and `feedback`) as a child of its `chat_turn`.
6. **Evaluations** (`evals/text/test_cases.py`, `evals/image/test_cases.py`): acceptable and unacceptable cases with the
   expected flags.

## Setup (Udacity workspace, Python 3.12)

```bash
pip install uv
python -m uv sync
source .venv/bin/activate
uv pip install -e .
cp env.example .env      # set GEMINI_API_KEY (workspace key) and USER_API_KEY (any non-empty value)
```

## Run

```bash
# Tests
uv run pytest tests/ -vv --ignore=tests/test_env_setup.py

# Evaluations (live Gemini)
uv run evals/text/test_cases.py
uv run evals/image/test_cases.py
uv run evals/audio/test_cases.py
uv run evals/video/test_cases.py

# App: Gradio on 7860, FastAPI on 8000, Phoenix on 6006
export PHOENIX_HOST_ROOT_PATH=/proxy/6006
uv run multimodal-moderation
```

## Live results (Udacity workspace, Gemini API)

| Check | Result |
|---|---|
| `uv run pytest tests/ -vv --ignore=tests/test_env_setup.py` | **53 passed** (45 starter + 8 extra) in 64.36 s |
| Text evaluation | **91.7%** average |
| Image evaluation | **100.0%** average |
| Gradio | Flagged PII message blocked, rationale shown in the feedback panel |
| Phoenix | Trace shows `chat_turn` with child `moderate_text`, `session.id` and feedback attribute |
