"""
Test-suite for the SWIFTGuard project (Udacity nd902, Course 2, Project 2).

Everything runs offline: when OPENAI_API_KEY is not set the agents use the local mock
LLM (services/mock_openai.py). A few tests also point the *real* openai SDK at the
local mock HTTP server through OPENAI_API_BASE to prove the live code path works.
"""

import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from config import Config
from services.mock_openai import MockOpenAI, MockOpenAIServer
from services.openai_client import chat_json, create_openai_client
from agents.workflow_agents.base_agents import (
    BaseAgent,
    FraudAggAgent,
    FraudAmountDetectionAgent,
    FraudPatternDetectionAgent,
    HighRiskCountryAgent,
    SwiftCorrectionAgent,
)
from agents.evaluator_optimizer import EvaluatorOptimizerPattern
from agents.parallelization import ParallelizationPattern
from agents.prompt_chaining import PromptChainingPattern
from agents.orchestrator_worker import OrchestratorWorkerPattern
from main import (
    SWIFTProcessingSystem,
    inject_formatting_errors,
    inject_suspicious_messages,
    messages_to_dicts,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    """Run every test against the mock LLM, with no retry delay and a temp output dir."""
    for var in ("OPENAI_API_KEY", "OPENAI_API_BASE", "OPENAI_BASE_URL", "OPENAI_MODEL",
                "SWIFT_USE_MOCK_LLM", "SWIFT_OUTPUT_DIR", "SWIFT_RANDOM_SEED"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(Config, "LLM_RETRY_BACKOFF", 0)
    monkeypatch.setattr(Config, "OUTPUT_DIR", str(tmp_path / "output"))


def make_message(msg_id="M1", **overrides):
    message = {
        "message_id": msg_id,
        "message_type": "MT103",
        "reference": "REF123456",
        "amount": "5000.00 USD",
        "currency": "USD",
        "sender_bic": "CHASUS33XXX",
        "receiver_bic": "DEUTDEFFXXX",
        "remittance_info": "Invoice payment",
    }
    message.update(overrides)
    return message


def suspicious_message(msg_id="BAD1"):
    return make_message(
        msg_id, amount="2500000.00 USD", sender_bic="TESTUS33XXX", receiver_bic="ZZZZIR22XXX",
        remittance_info="URGENT confidential transfer, process immediately")


def system_prompt_of(call):
    return next(m["content"] for m in call["messages"] if m["role"] == "system")


def user_prompt_of(call):
    return next(m["content"] for m in call["messages"] if m["role"] == "user")


def embedded_json(prompt, marker):
    """Decode the JSON object that follows `marker` inside a prompt."""
    start = prompt.index("{", prompt.index(marker) + len(marker))
    return json.JSONDecoder().raw_decode(prompt[start:])[0]


def with_recorder(obj, attr="client", **kwargs):
    """Replace a pattern's client with a recording MockOpenAI and return it."""
    recorder = MockOpenAI(**kwargs)
    setattr(obj, attr, recorder)
    return recorder


# ---------------------------------------------------------------------------
# configuration / OpenAI + Vocareum support
# ---------------------------------------------------------------------------
class TestConfigAndClient:
    def test_default_model_and_mock_mode(self):
        assert Config.get_openai_model() == "gpt-4o-mini"
        assert Config.use_mock_llm() is True
        assert Config.get_openai_base_url() is None

    def test_model_configurable_via_env(self, monkeypatch):
        monkeypatch.setenv("OPENAI_MODEL", "gpt-4o")
        assert Config.get_openai_model() == "gpt-4o"

    def test_vocareum_key_selects_vocareum_base_url(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "voc-test-key-123")
        assert Config.get_openai_base_url() == "https://openai.vocareum.com/v1"
        assert Config.use_mock_llm() is False

    def test_explicit_base_url_wins_and_plain_key_has_none(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-plain")
        assert Config.get_openai_base_url() is None
        monkeypatch.setenv("OPENAI_API_BASE", "http://localhost:9999/v1")
        assert Config.get_openai_base_url() == "http://localhost:9999/v1"
        monkeypatch.setenv("OPENAI_API_KEY", "voc-abc")
        assert Config.get_openai_base_url() == "http://localhost:9999/v1"

    def test_force_mock_even_with_key(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-plain")
        monkeypatch.setenv("SWIFT_USE_MOCK_LLM", "1")
        assert Config.use_mock_llm() is True

    def test_settings_never_expose_secrets(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-value")
        settings = Config.get_all_settings()
        assert "sk-super-secret-value" not in json.dumps(settings, default=str)
        assert not any("KEY" in name for name in settings)

    def test_client_factory_returns_mock_without_key(self):
        assert isinstance(create_openai_client(), MockOpenAI)

    def test_client_factory_builds_real_client_for_vocareum(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "voc-test-key-123")
        client = create_openai_client()
        assert not isinstance(client, MockOpenAI)
        assert str(client.base_url).startswith("https://openai.vocareum.com/v1")

    def test_chat_json_retries_then_succeeds(self):
        client = MockOpenAI(fail_first=2)
        result = chat_json(client, "gpt-4o-mini", "sys", "user", max_retries=3, backoff=0)
        assert result == {"result": "ok", "note": "mock response"}
        assert len(client.calls) == 3

    def test_chat_json_raises_after_exhausting_retries(self):
        client = MockOpenAI(fail_first=10)
        with pytest.raises(RuntimeError):
            chat_json(client, "gpt-4o-mini", "sys", "user", max_retries=2, backoff=0)
        assert len(client.calls) == 2

    def test_real_sdk_works_against_local_mock_server(self, monkeypatch):
        """OPENAI_API_KEY + OPENAI_API_BASE + OPENAI_MODEL are honoured by the real SDK."""
        with MockOpenAIServer() as server:
            monkeypatch.setenv("OPENAI_API_KEY", "test-key")
            monkeypatch.setenv("OPENAI_API_BASE", server.base_url)
            monkeypatch.setenv("OPENAI_MODEL", "gpt-4o")
            agent = SwiftCorrectionAgent()
            assert not isinstance(agent.llm_service.client, MockOpenAI)
            fixed = agent.respond(make_message(message_type="MT999"), ["Invalid message type: MT999"])
        assert fixed["message_type"] == "MT103"
        request = server.requests[0]
        assert request["has_auth"] is True
        assert request["model"] == "gpt-4o"
        assert request["response_format"] == {"type": "json_object"}


# ---------------------------------------------------------------------------
# base agents
# ---------------------------------------------------------------------------
class TestBaseAgents:
    def test_base_agent_is_abstract(self):
        with pytest.raises(TypeError):
            BaseAgent()

    def test_correction_agent_is_base_agent_with_llm_service(self):
        agent = SwiftCorrectionAgent()
        assert isinstance(agent, BaseAgent)
        assert agent.llm_service is not None
        assert agent.config is not None

    def test_correction_agent_requests_json_and_parses(self):
        agent = SwiftCorrectionAgent()
        recorder = with_recorder(agent.llm_service)
        fixed = agent.respond(make_message(reference="X" * 30), ["Reference too long"])
        assert recorder.calls[0]["kwargs"]["response_format"] == {"type": "json_object"}
        assert len(fixed["reference"]) <= 16
        assert fixed["message_id"] == "M1"

    def test_correction_agent_unwraps_nested_json(self):
        assert SwiftCorrectionAgent._unwrap({"corrected_message": {"amount": "1.00 USD"}}) == {"amount": "1.00 USD"}
        assert SwiftCorrectionAgent._unwrap({"message_type": "MT103"}) == {"message_type": "MT103"}
        assert SwiftCorrectionAgent._unwrap({"note": "x"}) == {}

    def test_correction_agent_returns_original_on_failure(self):
        agent = SwiftCorrectionAgent()
        with_recorder(agent.llm_service, fail_first=99)
        original = make_message(message_type="MT999")
        assert agent.respond(original, ["bad"]) == original


# ---------------------------------------------------------------------------
# 1. evaluator-optimizer
# ---------------------------------------------------------------------------
class TestEvaluatorOptimizer:
    def setup_method(self):
        self.pattern = EvaluatorOptimizerPattern()

    def test_valid_message_passes_evaluation(self):
        assert self.pattern.evaluate_message(make_message()) == (True, [])

    @pytest.mark.parametrize("field,value,fragment", [
        ("message_type", "MT999", "Invalid message type"),
        ("reference", "R" * 20, "Reference too long"),
        ("amount", "0.001 USD", "Amount below minimum"),
        ("amount", "9999999999.99 USD", "Amount exceeds maximum"),
        ("amount", "100.00 XXX", "Invalid currency"),
        ("sender_bic", "BADBIC", "Invalid sender BIC"),
        ("receiver_bic", "12345678", "Invalid receiver BIC"),
        ("receiver_bic", "CHASUS33XXX", "cannot be the same"),
        ("reference", "", "Missing required field: reference"),
    ])
    def test_evaluator_detects_each_error_type(self, field, value, fragment):
        valid, errors = self.pattern.evaluate_message(make_message(**{field: value}))
        assert valid is False
        assert any(fragment in e for e in errors), errors

    @pytest.mark.parametrize("bic,expected", [
        ("CHASUS33", True), ("CHASUS33XXX", True), ("CHAS1S33", False), ("CHASUS3", False),
        ("", False), ("CHASUS33XX!", False),
    ])
    def test_bic_validation(self, bic, expected):
        assert self.pattern._validate_bic(bic) is expected

    @pytest.mark.parametrize("currency", ["CAD", "AUD", "SGD", "HKD"])
    def test_generator_currencies_are_accepted(self, currency):
        assert self.pattern.evaluate_message(make_message(amount=f"10.00 {currency}"))[0]

    def test_invalid_messages_are_corrected_and_become_valid(self):
        broken = make_message(
            "BROKEN", message_type="MT999", reference="THIS_REFERENCE_IS_WAY_TOO_LONG_12345",
            amount="9999999999.99 USD", sender_bic="INVALID", receiver_bic="INVALID")
        result = self.pattern.process_with_evaluator_optimizer([broken])[0]
        assert result["validation_status"] == "VALID"
        assert result["validation_errors"] == []
        assert result["message_id"] == "BROKEN"
        assert self.pattern.evaluate_message(result)[0] is True  # the final output is a valid message

    def test_valid_messages_never_call_the_optimizer(self):
        recorder = with_recorder(self.pattern.correction_agent.llm_service)
        results = self.pattern.process_with_evaluator_optimizer([make_message("A"), make_message("B")])
        assert [m["validation_status"] for m in results] == ["VALID", "VALID"]
        assert recorder.calls == []

    def test_only_invalid_messages_hit_the_optimizer(self):
        recorder = with_recorder(self.pattern.correction_agent.llm_service)
        self.pattern.process_with_evaluator_optimizer(
            [make_message("A"), make_message("B", message_type="MT999")])
        assert len(recorder.calls) == 1
        assert "MT999" in user_prompt_of(recorder.calls[0])

    def test_unfixable_message_is_marked_invalid_after_max_iterations(self):
        class Useless:
            calls = 0

            def respond(self, message, errors):
                Useless.calls += 1
                return dict(message)  # never fixes anything

        self.pattern.correction_agent = Useless()
        result = self.pattern.process_with_evaluator_optimizer([make_message(message_type="MT999")])[0]
        assert result["validation_status"] == "INVALID"
        assert result["validation_errors"]
        assert Useless.calls == self.pattern.MAX_ITERATIONS - 1

    def test_optimizer_failure_keeps_original_message(self):
        with_recorder(self.pattern.correction_agent.llm_service, fail_first=99)
        result = self.pattern.process_with_evaluator_optimizer([make_message(message_type="MT999")])[0]
        assert result["validation_status"] == "INVALID"


# ---------------------------------------------------------------------------
# 2. parallelization
# ---------------------------------------------------------------------------
class TestParallelization:
    def test_has_three_or_more_agents_including_custom(self):
        pattern = ParallelizationPattern()
        names = [type(a).__name__ for a in pattern.list_of_agents]
        assert len(names) >= 3
        assert {"FraudAmountDetectionAgent", "FraudPatternDetectionAgent", "HighRiskCountryAgent"} <= set(names)
        assert isinstance(pattern.aggregator, FraudAggAgent)

    def test_custom_agent_flags_high_risk_jurisdictions(self):
        agent = HighRiskCountryAgent()
        risky = agent.analyze(make_message(receiver_bic="ZZZZIR22XXX", amount="500000.00 USD"))
        assert risky["agent"] == "HighRiskCountryAgent"
        assert risky["risk_score"] >= 0.8 and risky["fraud_reasons"]
        assert agent.analyze(make_message())["risk_score"] == 0
        assert agent.analyze(make_message(sender_bic=None, receiver_bic=None))["risk_score"] == 0
        assert 0 < agent.analyze(make_message(receiver_bic="ZZZZRU22XXX"))["risk_score"] < 0.6

    def test_rule_agents_handle_missing_optional_fields(self):
        message = make_message(remittance_info=None)
        assert FraudPatternDetectionAgent().analyze(message)["risk_score"] == 0
        assert FraudAmountDetectionAgent().analyze(make_message(amount="75000.00 EUR"))["risk_score"] > 0

    def test_aggregator_threshold(self):
        agg = FraudAggAgent()
        high = agg.aggregate_results([{"agent": "a", "risk_score": 1.0, "fraud_reasons": ["x"]},
                                      {"agent": "b", "risk_score": 0.6, "fraud_reasons": []}])
        assert high["is_fraudulent"] and high["aggregated_reasons"] == ["[a] x"]
        low = agg.aggregate_results([{"agent": "a", "risk_score": 0.2}, {"agent": "b", "risk_score": 0.0}])
        assert not low["is_fraudulent"]
        assert agg.aggregate_results([])["is_fraudulent"] is False

    def test_batch_marks_fraudulent_and_clean_messages(self):
        pattern = ParallelizationPattern()
        results = pattern.process_batch_parallel([make_message("OK"), suspicious_message("BAD")])
        by_id = {m["message_id"]: m for m in results}
        assert by_id["OK"]["fraud_status"] == "CLEAN"
        assert by_id["BAD"]["fraud_status"] == "FRAUDULENT"
        assert by_id["BAD"]["fraud_score"] >= 50
        assert by_id["BAD"]["fraud_reasons"]
        assert len(by_id["BAD"]["fraud_analysis"]) == 3
        assert [m["message_id"] for m in results] == ["OK", "BAD"]  # order preserved

    def test_mt202_without_remittance_is_processed(self):
        pattern = ParallelizationPattern()
        message = make_message(message_type="MT202", remittance_info=None)
        result = pattern.process_batch_parallel([message])[0]
        assert result["fraud_status"] == "CLEAN"
        assert all("error" not in r for r in result["fraud_analysis"])

    def test_agents_really_run_concurrently(self):
        """Three agents wait on a barrier: it only releases if they run at the same time."""
        barrier = threading.Barrier(3, timeout=5)
        threads = set()

        class BarrierAgent:
            def __init__(self, name):
                self.name = name

            def analyze(self, message):
                threads.add(threading.get_ident())
                barrier.wait()
                return {"agent": self.name, "risk_score": 0.1, "fraud_reasons": []}

        pattern = ParallelizationPattern()
        pattern.list_of_agents = [BarrierAgent("a"), BarrierAgent("b"), BarrierAgent("c")]
        result = pattern.process_batch_parallel([make_message()])[0]
        assert len(threads) == 3
        assert result["fraud_status"] == "CLEAN"
        assert all("error" not in r for r in result["fraud_analysis"])

    def test_uses_thread_pool_executor(self, monkeypatch):
        import agents.parallelization as module

        created = []
        real = module.ThreadPoolExecutor

        class SpyExecutor(real):
            def __init__(self, *args, **kwargs):
                created.append(kwargs.get("max_workers", args[0] if args else None))
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(module, "ThreadPoolExecutor", SpyExecutor)
        ParallelizationPattern(max_workers=4).process_batch_parallel([make_message()])
        assert created == [4]

    def test_failing_agent_does_not_break_the_batch(self):
        class Exploding:
            def analyze(self, message):
                raise RuntimeError("boom")

        pattern = ParallelizationPattern()
        pattern.list_of_agents.append(Exploding())
        result = pattern.process_batch_parallel([suspicious_message()])[0]
        assert any(r.get("error") == "boom" for r in result["fraud_analysis"])
        assert result["fraud_status"] in ("FRAUDULENT", "CLEAN")
        assert len(result["fraud_analysis"]) == 4

    def test_duplicate_message_ids_are_all_processed(self):
        results = ParallelizationPattern().process_batch_parallel([make_message("D"), make_message("D")])
        assert len(results) == 2


# ---------------------------------------------------------------------------
# 3. prompt chaining
# ---------------------------------------------------------------------------
class TestPromptChaining:
    def run_chain(self, messages=None, **client_kwargs):
        pattern = PromptChainingPattern()
        recorder = with_recorder(pattern, **client_kwargs)
        messages = messages or [make_message("OK"), suspicious_message("BAD")]
        return pattern, recorder, messages, pattern.process_chain(messages)

    def test_agent_order_junior_technical_risk_compliance_final(self):
        _, recorder, _, _ = self.run_chain()
        roles = [system_prompt_of(c).lower() for c in recorder.calls]
        expected = ["junior analyst", "technical analyst", "risk assessment", "compliance officer", "final reviewer"]
        assert len(roles) == 5
        for role, keyword in zip(roles, expected):
            assert keyword in role

    def test_each_step_receives_previous_results(self):
        _, recorder, _, results = self.run_chain()
        prompts = [user_prompt_of(c) for c in recorder.calls]
        assert "Initial Screening:" not in prompts[0]
        # technical <- junior
        assert embedded_json(prompts[1], "Initial Screening:") == results["initial_screening"]
        # risk <- junior + technical
        seen_by_risk = embedded_json(prompts[2], "Current Analysis:")
        assert seen_by_risk == {"initial_screening": results["initial_screening"],
                                "technical_analysis": results["technical_analysis"]}
        # compliance <- junior + technical + risk
        seen_by_compliance = embedded_json(prompts[3], "Analysis Chain Results:")
        assert seen_by_compliance == {"initial_screening": results["initial_screening"],
                                      "technical_analysis": results["technical_analysis"],
                                      "risk_assessment": results["risk_assessment"]}
        # final <- everything incl. the compliance officer's review
        seen_by_final = embedded_json(prompts[4], "Complete Analysis Chain:")
        assert seen_by_final["compliance_review"] == results["compliance_review"]
        assert set(seen_by_final) == {"initial_screening", "technical_analysis", "risk_assessment",
                                      "compliance_review"}

    def test_handoffs_change_the_outcome(self):
        """The mock compliance officer reads the junior analyst's RED flag from the prompt."""
        _, _, _, results = self.run_chain()
        compliance = {r["message_id"]: r for r in results["compliance_review"]["compliance_review"]}
        assert compliance["BAD"]["inputs"]["screening_level"] == "RED"
        assert compliance["BAD"]["aml_risk"] == "high"
        assert compliance["OK"]["aml_risk"] == "low"

    def test_chain_log_is_structured(self):
        _, _, _, results = self.run_chain()
        log = results["chain_log"]
        assert [e["step"] for e in log] == [1, 2, 3, 4, 5]
        assert [e["agent"] for e in log] == [
            "Junior Analyst", "Technical Analyst", "Risk Assessor", "Compliance Officer", "Final Reviewer"]
        assert all(e["status"] == "completed" for e in log)
        assert log[0]["inputs_from"] == []
        assert log[1]["inputs_from"] == ["initial_screening"]
        assert set(log[3]["inputs_from"]) == {"initial_screening", "technical_analysis", "risk_assessment"}
        assert {"duration_seconds", "timestamp", "output_key"} <= set(log[0])

    def test_final_decisions_are_written_back_to_messages(self):
        _, _, messages, results = self.run_chain()
        by_id = {m["message_id"]: m for m in messages}
        assert by_id["OK"]["fraud_decision"] == "APPROVE"
        assert by_id["BAD"]["fraud_decision"] == "REJECT"
        assert by_id["BAD"]["fraud_justification"]
        assert results["final_review"]["batch_summary"]["rejected"] == 1

    def test_stage_keys_present(self):
        _, _, _, results = self.run_chain()
        assert {"initial_screening", "technical_analysis", "risk_assessment",
                "compliance_review", "final_review", "chain_log"} <= set(results)

    def test_chain_survives_llm_failure(self, monkeypatch):
        monkeypatch.setattr(Config, "LLM_MAX_RETRIES", 1)
        _, _, messages, results = self.run_chain(fail_first=99)
        assert all(e["status"] == "failed" for e in results["chain_log"])
        assert results["final_review"] == {}
        assert "fraud_decision" not in messages[0]

    def test_chain_log_resets_between_runs(self):
        pattern, _, messages, _ = self.run_chain()
        again = pattern.process_chain(messages)
        assert len(again["chain_log"]) == 5


# ---------------------------------------------------------------------------
# 4. orchestrator-worker
# ---------------------------------------------------------------------------
class TestOrchestratorWorker:
    messages = None

    def setup_method(self):
        self.messages = [make_message("A", amount="75000.00 USD"),
                         make_message("B", message_type="MT202", amount="900.00 EUR"),
                         suspicious_message("C")]
        for m in self.messages:
            m["fraud_status"] = "CLEAN"

    def test_orchestrator_decomposes_batch_into_valid_grouped_tasks(self):
        plan = OrchestratorWorkerPattern.Orchestrator().analyze_and_create_tasks(self.messages)
        assert plan["plan_source"] == "llm"
        assert plan["task_count"] == len(plan["tasks"]) >= 3
        ids = {m["message_id"] for m in self.messages}
        assert len({t["task_id"] for t in plan["tasks"]}) == len(plan["tasks"])
        for task in plan["tasks"]:
            assert task["type"] in {"compliance_check", "fraud_analysis", "amount_verification",
                                    "pattern_detection", "summary_report"}
            assert task["priority"] in ("high", "medium", "low")
            assert task["message_ids"] and set(task["message_ids"]) <= ids
            assert len(task["data"]["messages"]) == len(task["message_ids"])

    def test_plan_is_normalised_when_llm_output_is_messy(self):
        normalize = OrchestratorWorkerPattern.Orchestrator.normalize_plan
        raw = {"analysis": "x", "tasks": [
            {"task_id": "t", "type": "fraud_analysis", "message_ids": ["A", "NOPE"], "priority": "urgent"},
            {"task_id": "t", "type": "compliance_check", "message_ids": ["ghost"]},
            {"task_id": "z", "type": "make_coffee", "message_ids": ["A"]},
        ]}
        plan = normalize(raw, self.messages)
        assert plan["task_count"] == 2                       # unknown task type dropped
        assert plan["tasks"][0]["message_ids"] == ["A"]      # unknown ids dropped
        assert plan["tasks"][0]["priority"] == "medium"      # invalid priority defaulted
        assert plan["tasks"][1]["message_ids"] == ["A", "B", "C"]  # no known ids -> whole batch
        assert plan["tasks"][0]["task_id"] != plan["tasks"][1]["task_id"]

    @pytest.mark.parametrize("raw", [{}, None, "garbage", {"tasks": "nope"}, {"tasks": [{"type": "bad"}]}])
    def test_unusable_plan_falls_back_to_standard_plan(self, raw):
        plan = OrchestratorWorkerPattern.Orchestrator.normalize_plan(raw, self.messages)
        assert plan["plan_source"] == "fallback"
        assert {t["type"] for t in plan["tasks"]} == {
            "compliance_check", "fraud_analysis", "amount_verification", "pattern_detection", "summary_report"}

    def test_orchestrator_llm_failure_uses_fallback_plan(self, monkeypatch):
        monkeypatch.setattr(Config, "LLM_MAX_RETRIES", 1)
        orchestrator = OrchestratorWorkerPattern.Orchestrator(MockOpenAI(fail_first=99), "gpt-4o-mini")
        assert orchestrator.analyze_and_create_tasks(self.messages)["plan_source"] == "fallback"

    def test_worker_executes_each_task_type(self):
        agent = OrchestratorWorkerPattern.GenericAgent()
        plan = OrchestratorWorkerPattern.Orchestrator().analyze_and_create_tasks(self.messages)
        for task in plan["tasks"]:
            result = agent.execute_task(task)
            assert result["status"] == "completed"
            assert result["task_id"] == task["task_id"] and result["type"] == task["type"]
            assert result["results"]["summary"]

    def test_worker_reports_failure_instead_of_raising(self, monkeypatch):
        monkeypatch.setattr(Config, "LLM_MAX_RETRIES", 1)
        agent = OrchestratorWorkerPattern.GenericAgent(MockOpenAI(fail_first=99), "gpt-4o-mini")
        result = agent.execute_task({"task_id": "t1", "type": "fraud_analysis", "data": {}})
        assert result["status"] == "failed" and "error" in result

    def test_each_planned_task_is_executed_by_a_worker(self):
        pattern = OrchestratorWorkerPattern()
        recorder = with_recorder(pattern)
        out = pattern.process_with_orchestrator(self.messages, report_name="decomp", save=False)
        tasks = out["orchestrator_analysis"]["tasks"]
        worker_prompts = [user_prompt_of(c) for c in recorder.calls[1:]]
        assert len(recorder.calls) == 1 + len(tasks)          # 1 orchestrator call + one worker call per task
        assert "Orchestrator" in system_prompt_of(recorder.calls[0])
        for task in tasks:
            assert sum(f"Task ID: {task['task_id']}" in p for p in worker_prompts) == 1
        assert [r["task_id"] for r in out["task_results"]] == [t["task_id"] for t in tasks]

    def test_report_is_structured_and_saved(self, tmp_path):
        pattern = OrchestratorWorkerPattern()
        out = pattern.process_with_orchestrator(self.messages, report_name="Unit Test!", output_dir=str(tmp_path))
        report = out["report"]
        assert report["message_count"] == 3 and report["tasks_failed"] == 0
        assert report["tasks_completed"] == len(report["sections"]) == len(report["task_plan"])
        assert report["total_amount_by_currency"]["USD"] == pytest.approx(75000 + 2500000)
        assert report["message_types"] == {"MT103": 2, "MT202": 1}
        assert report["executive_summary"]
        assert all(s["summary"] for s in report["sections"])
        json_path, md_path = out["report_files"]
        assert Path(json_path).name == "report_Unit_Test.json"
        assert json.loads(Path(json_path).read_text())["report_name"] == "Unit Test!"
        markdown = Path(md_path).read_text()
        assert "# SWIFT Batch Report" in markdown and "## Executive Summary" in markdown

    def test_empty_batch_is_skipped_without_llm_calls(self):
        pattern = OrchestratorWorkerPattern()
        recorder = with_recorder(pattern)
        out = pattern.process_with_orchestrator([], report_name="empty")
        assert out["task_results"] == [] and out["report_files"] == []
        assert recorder.calls == []


# ---------------------------------------------------------------------------
# main.py: helpers and integration
# ---------------------------------------------------------------------------
class TestMainHelpers:
    def test_generated_messages_become_agent_ready_dicts(self):
        system = SWIFTProcessingSystem()
        messages = system.generate_swift_messages()
        assert len(messages) == Config.MESSAGE_COUNT
        for m in messages:
            assert re.fullmatch(r"\d+\.\d{2} [A-Z]{3}", m["amount"]) or m["amount"].endswith("XXX")
            json.dumps(m)  # JSON serialisable (no datetime objects)

    def test_error_injection_creates_evaluator_work(self):
        import random
        messages = [make_message(f"M{i}") for i in range(10)]
        injected = inject_formatting_errors(messages, 0.5, random.Random(1))
        assert len(injected) == 5
        evaluator = EvaluatorOptimizerPattern()
        bad = [m for m in messages if not evaluator.evaluate_message(m)[0]]
        assert {m["message_id"] for m in bad} == set(injected)
        assert inject_formatting_errors(messages, 0, random.Random(1)) == {}

    def test_suspicious_injection_is_caught_by_fraud_agents(self):
        import random
        messages = [make_message(f"M{i}") for i in range(5)]
        injected = inject_suspicious_messages(messages, 2, random.Random(3))
        results = ParallelizationPattern().process_batch_parallel(messages)
        flagged = {m["message_id"] for m in results if m["fraud_status"] == "FRAUDULENT"}
        assert flagged == set(injected) and len(flagged) == 2

    def test_messages_to_dicts_amount_format(self):
        generated = SWIFTProcessingSystem().swift_generator.generate_messages(count=3)
        for original, converted in zip(generated, messages_to_dicts(generated)):
            assert converted["amount"] == f"{original.amount} {original.currency}"

    def test_report_sets_use_different_filters(self):
        system = SWIFTProcessingSystem()
        messages = [make_message("1", fraud_status="CLEAN", amount="10.00 USD"),
                    make_message("2", fraud_status="CLEAN", amount="90000.00 USD"),
                    make_message("3", fraud_status="FRAUDULENT", amount="90000.00 USD")]
        sets = {name: [m["message_id"] for m in subset] for name, _, subset in system.report_sets(messages)}
        assert sets == {"clean_transactions": ["1", "2"], "high_value_transactions": ["2", "3"],
                        "fraud_flagged_transactions": ["3"]}

    def test_report_sets_fall_back_to_message_type_filters(self):
        system = SWIFTProcessingSystem()
        messages = [make_message("1", fraud_status="FRAUDULENT", amount="1.00 USD"),
                    make_message("2", fraud_status="FRAUDULENT", amount="1.00 USD", message_type="MT202")]
        names = [name for name, _, _ in system.report_sets(messages)]
        assert len(names) >= 2 and "fraud_flagged_transactions" in names and "mt103_transactions" in names


class TestMainEndToEnd:
    def test_pipeline_runs_four_patterns_in_order_and_feeds_each_stage(self, monkeypatch):
        monkeypatch.setattr(Config, "RANDOM_SEED", 7)
        system = SWIFTProcessingSystem()
        calls, seen = [], {}

        def spy(name):
            original = getattr(system, name)

            def wrapper(messages):
                calls.append(name)
                seen[name] = [dict(m) for m in messages]
                return original(messages)
            setattr(system, name, wrapper)

        for name in ("process_with_evaluator_optimizer", "process_with_parallelization",
                     "process_with_prompt_chaining", "process_with_orchestrator_worker"):
            spy(name)
        outcome = system.run()

        assert calls == ["process_with_evaluator_optimizer", "process_with_parallelization",
                         "process_with_prompt_chaining", "process_with_orchestrator_worker"]
        # outputs feed the next stage
        assert all(m["validation_status"] == "VALID" for m in seen["process_with_parallelization"])
        assert all("fraud_status" in m for m in seen["process_with_prompt_chaining"])
        assert all("fraud_status" in m for m in seen["process_with_orchestrator_worker"])
        assert len(outcome["messages"]) == Config.MESSAGE_COUNT
        # the injected dirty/suspicious data was repaired / caught
        assert any(v != "suspicious_activity" for v in system.injected_scenarios.values())
        assert {m["fraud_status"] for m in outcome["messages"]} == {"CLEAN", "FRAUDULENT"}
        assert all("fraud_decision" in m for m in outcome["messages"])

    def test_main_produces_at_least_two_substantive_reports(self, monkeypatch, tmp_path):
        monkeypatch.setattr(Config, "RANDOM_SEED", 11)
        outcome = SWIFTProcessingSystem().run()
        reports = outcome["reports"]
        assert len(reports) >= 2
        assert len({r["report_name"] for r in reports}) == len(reports)
        assert len({tuple(r["report"]["message_ids"]) for r in reports}) == len(reports)  # distinct filters
        for r in reports:
            report = r["report"]
            assert report["tasks_failed"] == 0 and len(report["sections"]) >= 5
            assert report["executive_summary"] and report["message_count"] > 0
            for path in r["report_files"]:
                assert Path(path).is_file() and Path(path).stat().st_size > 500
                assert str(tmp_path) in path
        summary = json.loads(Path(outcome["summary_path"]).read_text())
        assert len(summary["reports"]) == len(reports)
        assert [e["step"] for e in summary["chain_log"]] == [1, 2, 3, 4, 5]

    def test_run_is_reproducible_with_a_seed(self, monkeypatch):
        monkeypatch.setattr(Config, "RANDOM_SEED", 5)
        first = SWIFTProcessingSystem().generate_swift_messages()
        second = SWIFTProcessingSystem().generate_swift_messages()
        def strip(ms):
            return [(m["message_type"], m["amount"], m["sender_bic"]) for m in ms]

        assert strip(first) == strip(second)

    def test_full_pipeline_through_real_sdk_and_local_server(self, monkeypatch):
        """Same pipeline, but every LLM call goes through the real openai SDK over HTTP."""
        monkeypatch.setattr(Config, "RANDOM_SEED", 3)
        monkeypatch.setattr(Config, "MESSAGE_COUNT", 6)
        with MockOpenAIServer() as server:
            monkeypatch.setenv("OPENAI_API_KEY", "test-key")
            monkeypatch.setenv("OPENAI_API_BASE", server.base_url)
            outcome = SWIFTProcessingSystem().run()
        assert len(outcome["reports"]) >= 2
        assert len(server.requests) > 10
        assert {r["model"] for r in server.requests} == {"gpt-4o-mini"}

    def test_python_main_script_runs_cleanly_without_api_key(self, tmp_path):
        env = {k: v for k, v in os.environ.items() if not k.startswith("OPENAI_")}
        env.update({"SWIFT_OUTPUT_DIR": str(tmp_path / "out"), "SWIFT_RANDOM_SEED": "21"})
        proc = subprocess.run([sys.executable, "main.py"], cwd=PROJECT_ROOT, env=env,
                              capture_output=True, text=True, timeout=180)
        assert proc.returncode == 0, proc.stderr
        for marker in ("STEP 1: EVALUATOR-OPTIMIZER", "STEP 2: PARALLELIZATION", "STEP 3: PROMPT CHAINING",
                       "STEP 4: ORCHESTRATOR-WORKER", "PROCESSING COMPLETE", "MOCK LLM"):
            assert marker in proc.stdout
        assert "Error in main execution" not in proc.stdout
        reports = sorted((tmp_path / "out").glob("report_*.json"))
        assert len(reports) >= 2

    def test_api_key_is_never_printed(self, tmp_path):
        secret = "voc-TOPSECRETKEY1234567890"
        with MockOpenAIServer() as server:
            env = {k: v for k, v in os.environ.items() if not k.startswith("OPENAI_")}
            env.update({"OPENAI_API_KEY": secret, "OPENAI_API_BASE": server.base_url,
                        "SWIFT_OUTPUT_DIR": str(tmp_path / "out"), "SWIFT_RANDOM_SEED": "2"})
            proc = subprocess.run([sys.executable, "main.py"], cwd=PROJECT_ROOT, env=env,
                                  capture_output=True, text=True, timeout=180)
        assert proc.returncode == 0, proc.stderr
        assert secret not in proc.stdout + proc.stderr
        for path in (tmp_path / "out").iterdir():
            assert secret not in path.read_text()
        assert "LIVE LLM model=gpt-4o-mini" in proc.stdout


# ---------------------------------------------------------------------------
# repository hygiene
# ---------------------------------------------------------------------------
class TestHygiene:
    def python_sources(self):
        skip = {"venv", ".venv", "output", "__pycache__", "swift_workflow.egg-info"}
        for path in PROJECT_ROOT.rglob("*.py"):
            if not skip & set(path.relative_to(PROJECT_ROOT).parts):
                yield path

    def test_no_hardcoded_api_keys(self):
        pattern = re.compile(r"(sk-[A-Za-z0-9]{16,}|voc-[A-Za-z0-9]{12,})")
        offenders = [str(p) for p in self.python_sources() if p.name != "test_swiftguard.py"
                     and pattern.search(p.read_text())]
        assert offenders == []

    def test_no_env_file_is_shipped(self):
        assert not (PROJECT_ROOT / ".env").exists()
        assert not (PROJECT_ROOT.parent / ".env").exists()

    def test_no_hardcoded_absolute_paths(self):
        offenders = [str(p) for p in self.python_sources()
                     if p.name != "test_swiftguard.py" and re.search(r"['\"](/workspace|/home/|/Users/|C:\\)", p.read_text())]
        assert offenders == []

    def test_all_modules_compile(self):
        for path in self.python_sources():
            compile(path.read_text(), str(path), "exec")


# ---------------------------------------------------------------------------
# 5. report reconciliation (reviewer finding, submission 4919101)
# ---------------------------------------------------------------------------
from decimal import Decimal as _D

from agents.orchestrator_worker import (  # noqa: E402
    authoritative_sentence,
    check_summary_consistency,
    compute_batch_metrics,
    validate_worker_output,
)

# The exact clean batch from the reviewed submission (report_clean_transactions)
CLEAN_BATCH_AMOUNTS = [
    ("a79d04b0-3e3e-405e-8cbe-74ef6199e7f7", "545804.21 USD"),
    ("30eb22f3-8aed-42d9-a7d5-92bded52be61", "965.73 CAD"),
    ("1869c816-d89b-423e-9c06-a5d369a89e1f", "1192964.37 USD"),
    ("78b9e715-4aad-4e3a-b2cb-cf03dfba0cac", "3766.95 USD"),
    ("6d61d822-0dbf-4889-8039-07ef990d1574", "312597.13 USD"),
    ("4118196c-0c3c-4e26-a6be-8dd23236d8ef", "4840676.97 USD"),
    ("8c186144-eb90-412d-a1b1-3ca2ed7e961e", "633869.73 USD"),
    ("ad5f99a7-b503-4439-9418-c4d1afa74f0d", "15962.63 USD"),
]
REVIEWED_LLM_SUMMARY = {"total_transactions": 8, "total_amount": "6,000,000.00 USD",
                        "approved_transactions": 3, "held_transactions": 5}


def clean_batch():
    decisions = ["HOLD", "APPROVE", "HOLD", "APPROVE", "HOLD", "HOLD", "HOLD", "APPROVE"]
    out = []
    for (mid, amount), decision in zip(CLEAN_BATCH_AMOUNTS, decisions):
        m = make_message(mid, amount=amount, currency=amount.split()[-1])
        m.update(fraud_status="CLEAN", fraud_decision=decision, validation_status="VALID")
        out.append(m)
    return out


def plan_for(messages, tasks=None):
    ids = [m["message_id"] for m in messages]
    tasks = tasks or [("task_001", "fraud_analysis", ids[:5]), ("task_002", "amount_verification", ids),
                      ("task_005", "summary_report", ids)]
    return {"analysis": "plan", "plan_source": "llm", "task_count": len(tasks),
            "tasks": [{"task_id": t, "type": ty, "description": ty, "priority": "medium",
                       "message_ids": list(mids)} for t, ty, mids in tasks]}


def worker(task_id, task_type, summary, findings=()):
    return {"task_id": task_id, "type": task_type, "status": "completed",
            "results": {"summary": summary, "findings": list(findings)}}


def executive_and_sections_md(md):
    """Markdown report without the reconciliation audit trail (which quotes rejected LLM figures)."""
    return md.split("## Reconciliation (pre-save consistency check)")[0]


class TestBatchMetrics:
    def test_clean_batch_matches_reviewed_expected_totals(self):
        metrics = compute_batch_metrics(clean_batch())
        assert metrics["transaction_count"] == 8
        assert metrics["totals_by_currency"] == {"USD": "7545641.99", "CAD": "965.73"}
        assert metrics["formatted_totals"] == "USD 7,545,641.99, CAD 965.73"
        assert metrics["authoritative_facts"] == "8 transactions; USD 7,545,641.99, CAD 965.73"
        assert metrics["fraud_decision_counts"] == {"HOLD": 5, "APPROVE": 3}

    def test_mixed_currency_totals_use_exact_decimal_arithmetic(self):
        msgs = [make_message("A", amount="0.10 USD"), make_message("B", amount="0.20 USD"),
                make_message("C", amount="1,000.05 EUR"), make_message("D", amount="2.50 EUR"),
                make_message("E", amount="7.00 GBP")]
        metrics = compute_batch_metrics(msgs)
        assert metrics["totals_by_currency"] == {"USD": "0.30", "EUR": "1002.55", "GBP": "7.00"}
        assert _D(metrics["totals_by_currency"]["USD"]) == _D("0.10") + _D("0.20")
        assert metrics["transaction_count_by_currency"] == {"USD": 2, "EUR": 2, "GBP": 1}
        assert metrics["authoritative_facts"] == "5 transactions; USD 0.30, EUR 1,002.55, GBP 7.00"

    def test_country_corridor_and_risk_counts(self):
        msgs = [make_message("A", sender_bic="CHASUS33XXX", receiver_bic="DEUTDEFFXXX"),
                make_message("B", sender_bic="TESTUS33XXX", receiver_bic="ZZZZIR22XXX")]
        msgs[0]["fraud_status"] = "CLEAN"
        msgs[1]["fraud_status"] = "FRAUDULENT"
        metrics = compute_batch_metrics(msgs)
        assert metrics["corridor_counts"] == {"US->DE": 1, "US->IR": 1}
        assert metrics["receiver_country_counts"] == {"DE": 1, "IR": 1}
        assert metrics["fraud_status_counts"] == {"CLEAN": 1, "FRAUDULENT": 1}

    def test_duplicate_transaction_ids_are_reported(self):
        msgs = [make_message("DUP", amount="10.00 USD"), make_message("DUP", amount="5.00 USD"),
                make_message("X", amount="1.00 EUR")]
        metrics = compute_batch_metrics(msgs)
        assert metrics["transaction_count"] == 3
        assert metrics["unique_transaction_ids"] == 2
        assert metrics["duplicate_transaction_ids"] == ["DUP"]
        assert metrics["totals_by_currency"] == {"USD": "15.00", "EUR": "1.00"}

    def test_missing_identifiers_are_counted_not_dropped(self):
        msgs = [make_message("A", amount="10.00 USD"), make_message("B", amount="5.00 CAD")]
        msgs[1]["message_id"] = None
        metrics = compute_batch_metrics(msgs)
        assert metrics["transaction_count"] == 2
        assert metrics["missing_identifier_count"] == 1
        assert metrics["totals_by_currency"] == {"USD": "10.00", "CAD": "5.00"}


class TestSummaryConsistencyCheck:
    def test_reviewed_llm_summary_is_flagged(self):
        metrics = compute_batch_metrics(clean_batch())
        from agents.orchestrator_worker import summary_to_text
        problems = check_summary_consistency(summary_to_text(REVIEWED_LLM_SUMMARY), metrics)
        assert any("6,000,000.00 USD" in p for p in problems)
        assert any("missing total CAD 965.73" in p for p in problems)

    def test_correct_summary_passes(self):
        metrics = compute_batch_metrics(clean_batch())
        text = authoritative_sentence(metrics) + " Five transactions are on hold."
        assert check_summary_consistency(text, metrics) == []

    def test_individual_transaction_amounts_are_not_conflicts(self):
        metrics = compute_batch_metrics(clean_batch())
        text = authoritative_sentence(metrics) + " Largest single payment 4,840,676.97 USD."
        assert check_summary_consistency(text, metrics) == []


class TestReportReconciliation:
    def build(self, summary, extra_results=()):
        msgs = clean_batch()
        ids = [m["message_id"] for m in msgs]
        results = [worker("task_001", "fraud_analysis", "ok", [{"message_id": i} for i in ids[:5]]),
                   worker("task_002", "amount_verification", "ok", [{"message_id": i} for i in ids]),
                   *extra_results,
                   worker("task_005", "summary_report", summary)]
        return msgs, OrchestratorWorkerPattern.build_report("clean_transactions", msgs, plan_for(msgs), results)

    def test_mismatched_llm_summary_is_reconciled_before_saving(self, tmp_path):
        msgs, report = self.build(REVIEWED_LLM_SUMMARY)
        assert report["executive_summary_reconciled"] is True
        assert report["reconciliation_verified"] is True
        assert report["reconciliation"]["reconciliation_verified"] is True
        assert "8 transactions" in report["executive_summary"]
        assert "USD 7,545,641.99" in report["executive_summary"]
        assert "CAD 965.73" in report["executive_summary"]
        assert "6,000,000" not in report["executive_summary"]
        files = OrchestratorWorkerPattern().save_report(report, str(tmp_path))
        saved_json = json.loads(Path(files[0]).read_text())
        saved_md = Path(files[1]).read_text()
        assert saved_json["reconciliation_verified"] is True
        assert saved_json["batch_metrics"]["totals_by_currency"] == {"USD": "7545641.99", "CAD": "965.73"}
        assert saved_json["message_count"] == 8
        for text in (saved_json["executive_summary"], executive_and_sections_md(saved_md)):
            assert "6,000,000" not in text
        assert "USD 7,545,641.99, CAD 965.73" in saved_md
        assert "reconciliation_verified: **true**" in saved_md
        summary_section = next(s for s in saved_json["sections"] if s["title"] == "Summary Report")
        assert "6,000,000" not in summary_section["summary"]
        assert "USD 7,545,641.99" in summary_section["summary"] and "CAD 965.73" in summary_section["summary"]

    def test_consistent_llm_summary_is_kept_verbatim(self):
        metrics = compute_batch_metrics(clean_batch())
        good = authoritative_sentence(metrics) + " Most transactions were held for review."
        _, report = self.build(good)
        assert report["executive_summary"] == good
        assert report["executive_summary_reconciled"] is False
        assert report["reconciliation_verified"] is True

    def test_unreconciled_report_is_never_saved(self, tmp_path):
        _, report = self.build(REVIEWED_LLM_SUMMARY)
        report["reconciliation_verified"] = False
        with pytest.raises(ValueError):
            OrchestratorWorkerPattern().save_report(report, str(tmp_path))
        assert list(tmp_path.iterdir()) == []

    def test_worker_findings_with_hallucinated_omitted_and_wrong_amounts_are_repaired(self):
        msgs = clean_batch()
        ids = [m["message_id"] for m in msgs]
        bad = worker("task_001", "fraud_analysis", "checked", [
            {"message_id": ids[0], "amount": "1.00 USD"},          # wrong amount
            {"message_id": "00000000-not-a-transaction"},          # hallucinated
            {"message_id": ids[6]},                                # in batch but not assigned to task_001
        ])
        results = [bad, worker("task_005", "summary_report", REVIEWED_LLM_SUMMARY)]
        plan = plan_for(msgs, [("task_001", "fraud_analysis", ids[:5]), ("task_005", "summary_report", ids)])
        report = OrchestratorWorkerPattern.build_report("clean_transactions", msgs, plan, results)
        section = report["sections"][0]
        found = [f["message_id"] for f in section["findings"]]
        assert set(found) == set(ids[:5])                           # only assigned ids, none missing
        assert section["findings"][0]["amount"] == "545804.21 USD"  # amount corrected from records
        check = report["reconciliation"]["worker_checks"][0]
        assert check["valid"] is False and check["repaired"] is True
        assert "00000000-not-a-transaction" in check["hallucinated_message_ids"]
        assert ids[6] in check["hallucinated_message_ids"]
        assert set(check["omitted_message_ids"]) == set(ids[1:5])
        assert check["valid_after_reconciliation"] is True
        assert report["reconciliation_verified"] is True

    def test_validate_worker_output_accepts_correct_findings(self):
        msgs = clean_batch()
        ids = [m["message_id"] for m in msgs]
        ok = worker("t", "amount_verification", "ok", [{"message_id": i, "amount": m["amount"]}
                                                      for i, m in zip(ids, msgs)])
        check = validate_worker_output(ok, ids, msgs)
        assert check["valid"] is True and check["assigned_count"] == 8

    def test_validate_worker_output_flags_missing_ids(self):
        msgs = clean_batch()
        ids = [m["message_id"] for m in msgs]
        partial = worker("t", "fraud_analysis", "ok", [{"message_id": ids[0]}])
        check = validate_worker_output(partial, ids, msgs)
        assert check["valid"] is False
        assert check["omitted_message_ids"] == ids[1:]

    def test_worker_summary_with_conflicting_total_is_reconciled(self):
        bad = worker("task_002", "amount_verification", "Total verified value USD 6,000,000.00 across the batch.")
        _, report = self.build(REVIEWED_LLM_SUMMARY, extra_results=[bad])
        section = next(s for s in report["sections"] if s["task_id"] == "task_002"
                       and "6,000,000" in s["summary_llm_original"])
        assert section["summary_reconciled"] is True
        assert "6,000,000" not in section["summary"]
        assert report["reconciliation_verified"] is True

    def test_duplicate_ids_in_batch_still_reconcile(self):
        msgs = clean_batch()
        msgs[3]["message_id"] = msgs[2]["message_id"]
        ids = [m["message_id"] for m in msgs]
        results = [worker("task_005", "summary_report", "8 messages, total 6,000,000.00")]
        report = OrchestratorWorkerPattern.build_report(
            "dup", msgs, plan_for(msgs, [("task_005", "summary_report", ids)]), results)
        assert report["batch_metrics"]["duplicate_transaction_ids"] == [msgs[2]["message_id"]]
        assert report["message_count"] == 8
        assert "USD 7,545,641.99" in report["executive_summary"]
        assert "6,000,000" not in report["executive_summary"]
        assert report["reconciliation_verified"] is True

    def test_missing_identifier_in_batch_still_reconciles(self):
        msgs = clean_batch()
        msgs[1]["message_id"] = ""
        results = [worker("task_005", "summary_report", REVIEWED_LLM_SUMMARY)]
        report = OrchestratorWorkerPattern.build_report(
            "missing", msgs, plan_for(msgs, [("task_005", "summary_report", [])]), results)
        assert report["batch_metrics"]["missing_identifier_count"] == 1
        assert report["message_count"] == 8 and len(report["message_ids"]) == 8
        assert "CAD 965.73" in report["executive_summary"]
        assert report["reconciliation_verified"] is True


class TestSummaryWorkerGrounding:
    def test_summary_worker_prompt_contains_authoritative_facts(self):
        pattern = OrchestratorWorkerPattern()
        recorder = with_recorder(pattern)
        pattern.process_with_orchestrator(clean_batch(), report_name="grounding", save=False)
        prompts = [user_prompt_of(c) for c in recorder.calls[1:]]
        summary_prompts = [p for p in prompts if "Type: summary_report" in p]
        assert summary_prompts, "mock orchestrator always plans a summary_report task"
        for p in summary_prompts:
            assert "AUTHORITATIVE BATCH FACTS" in p
            assert "8 transactions; USD 7,545,641.99, CAD 965.73" in p
            assert "verbatim" in p

    def test_end_to_end_saved_reports_are_reconciled(self, tmp_path):
        pattern = OrchestratorWorkerPattern()
        out = pattern.process_with_orchestrator(clean_batch(), report_name="clean_transactions",
                                                output_dir=str(tmp_path))
        report = json.loads(Path(out["report_files"][0]).read_text())
        md = Path(out["report_files"][1]).read_text()
        assert report["reconciliation_verified"] is True
        assert report["batch_metrics"]["authoritative_facts"] == "8 transactions; USD 7,545,641.99, CAD 965.73"
        assert "8 transactions" in report["executive_summary"]
        assert "USD 7,545,641.99" in report["executive_summary"]
        assert "CAD 965.73" in report["executive_summary"]
        assert check_summary_consistency(report["executive_summary"], report["batch_metrics"]) == []
        assert "- Transactions: **8**" in md and "USD 7,545,641.99, CAD 965.73" in md

    def test_pipeline_summary_records_reconciliation_for_every_report(self, monkeypatch, tmp_path):
        monkeypatch.setattr(Config, "OUTPUT_DIR", str(tmp_path / "pipeline"))
        monkeypatch.setattr(Config, "RANDOM_SEED", 7)
        result = SWIFTProcessingSystem().run()
        summary = json.loads(Path(result["summary_path"]).read_text())
        assert summary["all_reports_reconciled"] is True
        assert len(summary["reports"]) >= 2
        for entry in summary["reports"]:
            assert entry["reconciliation_verified"] is True
            report = json.loads(Path(entry["files"][0]).read_text())
            assert report["reconciliation_verified"] is True
            assert entry["computed_totals_by_currency"] == report["batch_metrics"]["totals_by_currency"]
            md = Path(entry["files"][1]).read_text()
            assert report["batch_metrics"]["formatted_totals"] in md
            assert check_summary_consistency(report["executive_summary"], report["batch_metrics"]) == []
