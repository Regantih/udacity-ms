"""
Extra tests (not part of the starter): verify tracing span names / attributes, the flagged path
(rationale shown, customer agent NOT called), media handling, conversation history and eval wiring,
all with mocked moderation backend and TestModel (no network, no real Gemini calls).
"""
from pathlib import Path
from unittest.mock import patch

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic_ai import models
from pydantic_ai.messages import BinaryContent
from pydantic_ai.models.test import TestModel

from multimodal_moderation import gradio_app
from multimodal_moderation.gradio_app import ChatSessionWithTracing, check_content_safety
from multimodal_moderation.agents.customer_agent import customer_agent

models.ALLOW_MODEL_REQUESTS = False
TEST_DATA = Path(__file__).parent / "test_data"


@pytest.fixture(scope="module")
def exporter():
    exp = InMemorySpanExporter()
    trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(exp))
    return exp


@pytest.fixture(autouse=True)
def _clear(exporter):
    exporter.clear()


def _fake_post_factory(payload):
    class R:
        ok = True
        text = ""

        def json(self):
            return payload

    return lambda *a, **k: R()


def test_text_moderation_span_and_unsafe(exporter):
    payload = {"rationale": "rude", "contains_pii": False, "is_unfriendly": True, "is_unprofessional": True}
    with patch.object(gradio_app.requests, "post", _fake_post_factory(payload)):
        safe, msg, mime = check_content_safety(text="Go away")
    assert safe is False and "rude" in msg and mime == "text/plain"
    names = [s.name for s in exporter.get_finished_spans()]
    assert "moderate_text" in names
    span = [s for s in exporter.get_finished_spans() if s.name == "moderate_text"][0]
    assert span.attributes["output.is_unfriendly"] is True


def test_media_moderation_span_named_by_type(exporter):
    payload = {"rationale": "ok", "contains_pii": False, "is_disturbing": False, "is_low_quality": False}
    with patch.object(gradio_app.requests, "post", _fake_post_factory(payload)):
        safe, msg, mime = check_content_safety(media=str(TEST_DATA / "simple_image.jpg"))
    assert safe and mime == "image/jpeg"
    assert "moderate_image" in [s.name for s in exporter.get_finished_spans()]


async def test_flagged_text_traced_with_feedback_and_not_sent(exporter):
    session = ChatSessionWithTracing()
    with patch.object(gradio_app, "check_content_safety", return_value=(False, "Content flagged: PII found", "text/plain")):
        with patch.object(customer_agent, "run") as run:
            resp, msgs, feedback = await session.chat_with_gemini({"text": "my ssn is 123"}, [], [])
            assert not run.called
    assert "flagged" in resp.lower() and "PII found" in feedback
    session.end_conversation()
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert {"chat_turn", "conversation"} <= set(spans)
    assert spans["chat_turn"].attributes["feedback"] == feedback
    assert spans["conversation"].attributes["session.id"] == session.session_id
    assert spans["chat_turn"].parent.span_id == spans["conversation"].context.span_id


async def test_flagged_media_not_sent(exporter):
    session = ChatSessionWithTracing()
    with patch.object(gradio_app, "check_content_safety", return_value=(False, "Content flagged: low quality", "image/jpeg")):
        with patch.object(customer_agent, "run") as run:
            resp, msgs, feedback = await session.chat_with_gemini(
                {"text": "", "files": [str(TEST_DATA / "simple_image.jpg")]}, [], []
            )
            assert not run.called
    assert "low quality" in feedback


async def test_safe_turn_passes_media_and_history(exporter):
    session = ChatSessionWithTracing()
    seen = {}
    real_run = customer_agent.run

    async def spy(prompt, **kw):
        seen.setdefault("prompt", prompt)       # first turn (with media)
        seen["history"] = kw.get("message_history")  # last turn
        return await real_run(prompt, **kw)

    with patch.object(gradio_app, "check_content_safety", return_value=(True, "fine", "image/jpeg")):
        with customer_agent.override(model=TestModel()):
            with patch.object(customer_agent, "run", spy):
                resp, msgs, feedback = await session.chat_with_gemini(
                    {"text": "Hello", "files": [str(TEST_DATA / "simple_image.jpg")]}, [], []
                )
                resp2, msgs2, _ = await session.chat_with_gemini({"text": "Again"}, [], msgs)
    assert any(isinstance(p, BinaryContent) and p.media_type == "image/jpeg" for p in seen["prompt"] or [])
    assert isinstance(resp, str) and resp
    assert len(msgs2) > len(msgs) > 0          # history accumulates
    assert seen["history"] == msgs             # past messages forwarded to the agent
    names = [s.name for s in exporter.get_finished_spans()]
    assert names.count("chat_turn") == 2 and "llm_customer" in names


async def test_first_prompt_contains_binary_content():
    session = ChatSessionWithTracing()
    captured = {}

    async def spy(prompt, **kw):
        captured["prompt"] = prompt

        class R:
            output = "ok"

            def all_messages(self):
                return []

        return R()

    with patch.object(gradio_app, "check_content_safety", return_value=(True, "fine", "image/jpeg")):
        with patch.object(customer_agent, "run", spy):
            await session.chat_with_gemini({"text": "Hi", "files": [str(TEST_DATA / "simple_image.jpg")]}, [], [])
    kinds = [type(p).__name__ for p in captured["prompt"]]
    assert "BinaryContent" in kinds and "Hi" in captured["prompt"]


@pytest.mark.parametrize("mod", ["text", "image"])
def test_eval_datasets_are_wired(mod):
    """Each eval script imports cleanly (as a script would), and its dataset has fully-specified cases."""
    import subprocess, sys

    root = Path(__file__).parent.parent / "evals" / mod
    code = (
        "import sys, runpy; sys.path.insert(0, %r);" % str(root)
        + "ns = runpy.run_path(%r, run_name='evals_check');" % str(root / "test_cases.py")
        + "ds = ns[%r];" % f"{mod}_dataset"
        + "assert len(ds.cases) >= 3, len(ds.cases);"
        + "assert all(len(c.evaluators) == 2 for c in ds.cases);"
        + "assert all(... not in vars(e).values() for c in ds.cases for e in c.evaluators);"
        + "print('ok', len(ds.cases))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "ok" in out.stdout


async def test_flagged_text_emits_dedicated_feedback_span(exporter):
    """A rejected (flagged) text message emits its own 'feedback' span with session.id and feedback."""
    session = ChatSessionWithTracing()
    with patch.object(gradio_app, "check_content_safety", return_value=(False, "Content flagged: PII found", "text/plain")):
        with patch.object(customer_agent, "run") as run:
            resp, msgs, feedback = await session.chat_with_gemini({"text": "my ssn is 123"}, [], [])
            assert not run.called
    session.end_conversation()
    spans = exporter.get_finished_spans()
    fb = [s for s in spans if s.name == "feedback"]
    assert len(fb) == 1
    assert fb[0].attributes["session.id"] == session.session_id
    assert fb[0].attributes["feedback"] == feedback
    chat_turn = [s for s in spans if s.name == "chat_turn"][0]
    assert fb[0].parent.span_id == chat_turn.context.span_id
    assert chat_turn.parent.span_id == session.conversation_span.context.span_id


async def test_flagged_media_emits_dedicated_feedback_span(exporter):
    """A rejected (flagged) media file emits its own 'feedback' span with session.id and feedback."""
    session = ChatSessionWithTracing()
    with patch.object(gradio_app, "check_content_safety", return_value=(False, "Content flagged: low quality", "image/jpeg")):
        with patch.object(customer_agent, "run") as run:
            resp, msgs, feedback = await session.chat_with_gemini(
                {"text": "", "files": [str(TEST_DATA / "simple_image.jpg")]}, [], []
            )
            assert not run.called
    session.end_conversation()
    spans = exporter.get_finished_spans()
    fb = [s for s in spans if s.name == "feedback"]
    assert len(fb) == 1
    assert fb[0].attributes["session.id"] == session.session_id
    assert fb[0].attributes["feedback"] == feedback
    names = {s.name for s in spans}
    assert {"chat_turn", "conversation", "feedback"} <= names


async def test_safe_text_emits_no_feedback_span(exporter):
    """Safe messages that reach the customer agent do not emit a 'feedback' span."""
    session = ChatSessionWithTracing()
    with patch.object(gradio_app, "check_content_safety", return_value=(True, "Looks professional", "text/plain")):
        with customer_agent.override(model=TestModel(custom_output_text="Hello")):
            await session.chat_with_gemini({"text": "How can I help you today?"}, [], [])
    session.end_conversation()
    assert "feedback" not in [s.name for s in exporter.get_finished_spans()]
