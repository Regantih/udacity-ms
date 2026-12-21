"""
Rubric test-suite for Project 3: FinTool Analyst.

One test class per rubric section (see README "Testing"):

    TestDocumentTools        - LlamaIndex config (Vocareum api_base), 3 PDFs, vector indices, 3 QueryEngineTools
    TestFunctionToolsSQL     - NL->SQL with joins/aggregations/filters, retry, read-only guard
    TestFunctionToolsMarket  - symbol detection, yfinance, error handling / fallback / cache / circuit breaker
    TestFunctionToolsPII     - detection by column name, type specific masks, notice
    TestAgentCoordinator     - LLM routing, PII coordination, single-tool passthrough, multi-tool synthesis
    TestSystemIntegration    - Vocareum config in all 3 modules, _create_tools, diverse queries, notebook runs
    TestBestPractices        - no placeholders, no hard-coded secrets, docstrings, README/.gitignore

Run:   python -m pytest tests/test_fintool_rubric.py -v
Offline (no OPENAI_API_KEY): a local mock OpenAI server is started automatically (conftest.py).
With a real/Vocareum key the same tests run live; mock-only assertions are skipped.
"""

import ast
import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from llama_index.core import Settings
from llama_index.core.tools import FunctionTool, QueryEngineTool

from helper_modules import fintool_config
from helper_modules.agent_coordinator import AgentCoordinator
from helper_modules.document_tools import DocumentToolsManager, _INDEX_CACHE
from helper_modules.function_tools import (FunctionToolsManager, mask_value_by_type, mask_digits_keep_last4,
                                           pii_type_for_column, parse_column_names)

STARTER_DIR = Path(__file__).resolve().parent.parent
HELPER_FILES = ["document_tools.py", "function_tools.py", "agent_coordinator.py"]


# ----------------------------------------------------------------------------------------
# Shared fixtures
# ----------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def doc_tools():
    manager = DocumentToolsManager()
    return manager, manager.build_document_tools()


@pytest.fixture
def func_manager():
    manager = FunctionToolsManager()
    manager.create_function_tools()
    return manager


@pytest.fixture(scope="module")
def coordinator_ready():
    agent = AgentCoordinator()
    agent.setup()
    return agent


def stub_tool(agent, monkeypatch, name, fn):
    """Replace one of the coordinator's FunctionTools by a stub (FunctionTool.fn has no setter)."""
    stub = FunctionTool.from_defaults(fn=fn, name=name, description=f"stub for {name} used in unit tests")
    tools = [stub if t.metadata.name == name else t for t in agent.function_tools]
    monkeypatch.setattr(agent, "function_tools", tools)
    return stub


def quote(symbol="AAPL", price=150.0, prev=145.0, volume=1_000_000, source="Yahoo Finance (yfinance)"):
    return {"price": price, "previous_close": prev, "volume": volume, "market_cap": 2.5e12, "source": source}


# ========================================================================================
# 1. DOCUMENT TOOLS
# ========================================================================================
class TestDocumentTools:
    def test_llamaindex_settings_models(self, doc_tools):
        """Rubric: LlamaIndex configured with the default LLM (gpt-4o-mini) + text-embedding-ada-002 + api_base."""
        manager, _ = doc_tools
        expected_llm = os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
        assert Settings.llm.model == expected_llm
        assert Settings.llm.temperature == 0
        assert Settings.embed_model.model_name == (os.getenv("EMBEDDING_MODEL") or "text-embedding-ada-002")
        expected_base = os.environ["OPENAI_API_BASE"] if os.getenv("OPENAI_API_BASE") else fintool_config.VOCAREUM_API_BASE
        assert Settings.llm.api_base == expected_base
        assert Settings.embed_model.api_base == expected_base

    def test_three_pdfs_exist(self):
        for symbol in ("AAPL", "GOOGL", "TSLA"):
            pdf = STARTER_DIR / "data" / "10k_documents" / f"{symbol}_10K_2024.pdf"
            assert pdf.exists() and pdf.stat().st_size > 100_000

    def test_builds_three_query_engine_tools(self, doc_tools):
        _, tools = doc_tools
        assert len(tools) == 3
        assert all(isinstance(t, QueryEngineTool) for t in tools)
        assert [t.metadata.name for t in tools] == ["AAPL_10k_filing_tool", "GOOGL_10k_filing_tool", "TSLA_10k_filing_tool"]

    def test_descriptions_are_specific(self, doc_tools):
        _, tools = doc_tools
        by_name = {t.metadata.name: t.metadata.description for t in tools}
        assert "Apple" in by_name["AAPL_10k_filing_tool"] and "10-K" in by_name["AAPL_10k_filing_tool"]
        assert "Alphabet" in by_name["GOOGL_10k_filing_tool"]
        assert "Tesla" in by_name["TSLA_10k_filing_tool"]
        assert all(len(d) > 100 for d in by_name.values())

    def test_vector_indices_with_metadata(self, doc_tools):
        """Each PDF was loaded, chunked, embedded into a VectorStoreIndex with company metadata."""
        assert len(_INDEX_CACHE) >= 3
        for index in _INDEX_CACHE.values():
            nodes = list(index.docstore.docs.values())
            assert len(nodes) > 20                      # a real 10-K produces many chunks
            assert nodes[0].metadata["document_type"] == "10-K"
            assert nodes[0].metadata["company"] in {"AAPL", "GOOGL", "TSLA"}

    def test_query_engine_answers(self, doc_tools):
        manager, tools = doc_tools
        answer = tools[0].query_engine.query("What is the company's main business?")
        assert len(str(answer)) > 10
        assert len(str(manager.query_tool("TSLA_10k_filing_tool", "What are the risk factors?"))) > 10
        assert "not found" in manager.query_tool("NOPE_tool", "x")

    def test_missing_pdf_is_skipped_gracefully(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)                    # no data/ directory here
        manager = DocumentToolsManager(companies=["AAPL"])
        assert manager.build_document_tools() == []

    def test_build_is_idempotent_and_cached(self, doc_tools):
        manager, tools = doc_tools
        before = len(_INDEX_CACHE)
        again = manager.build_document_tools()
        assert len(again) == 3 and len(manager.get_tools()) == 3   # no duplicates
        assert len(_INDEX_CACHE) == before                          # embeddings not recomputed


# ========================================================================================
# 2a. FUNCTION TOOLS - natural language -> SQL
# ========================================================================================
class TestFunctionToolsSQL:
    def test_three_function_tools(self, func_manager):
        tools = func_manager.get_tools()
        assert [t.metadata.name for t in tools] == ["database_query_tool", "finance_market_search_tool", "pii_protection_tool"]
        assert all(isinstance(t, FunctionTool) and len(t.metadata.description) > 30 for t in tools)

    def test_llm_configured_with_api_base(self, func_manager):
        assert func_manager.llm.model == fintool_config.get_llm_model()
        assert func_manager.llm.api_base == (os.getenv("OPENAI_API_BASE") or fintool_config.VOCAREUM_API_BASE)

    def test_schema_is_introspected(self, func_manager):
        schema = func_manager.db_schema
        for table in ("customers", "portfolio_holdings", "companies", "market_data"):
            assert f"TABLE: {table}" in schema
        assert "total_portfolio_value" in schema and "JOIN" in schema

    def test_clean_sql_handles_llm_formatting(self):
        fence = chr(96) * 3
        assert FunctionToolsManager.clean_sql(fence + "sql\nSELECT 1;\n" + fence) == "SELECT 1"
        assert FunctionToolsManager.clean_sql("Here is the query: SELECT a FROM b; SELECT c FROM d;") == "SELECT a FROM b"
        assert FunctionToolsManager.clean_sql("select * from customers") == "select * from customers"

    @pytest.mark.parametrize("sql", ["DELETE FROM customers", "DROP TABLE customers", "UPDATE customers SET email='x'",
                                     "SELECT 1; DROP TABLE customers", "INSERT INTO customers VALUES (1)",
                                     "PRAGMA table_info(customers)"])
    def test_read_only_guard(self, func_manager, sql):
        ok, rows, cols, err = func_manager.execute_sql(sql)
        assert not ok and err
        # the data must be untouched
        ok, rows, _, _ = func_manager.execute_sql("SELECT COUNT(*) FROM customers")
        assert ok and rows[0][0] == 10

    def test_execute_sql_returns_rows_and_columns(self, func_manager):
        ok, rows, cols, err = func_manager.execute_sql(
            "SELECT c.first_name, ph.symbol FROM customers c JOIN portfolio_holdings ph ON c.id = ph.customer_id "
            "WHERE ph.symbol = 'TSLA'")
        assert ok and cols == ["first_name", "symbol"] and len(rows) > 0 and err == ""

    def test_execute_sql_reports_errors(self, func_manager):
        ok, rows, cols, err = func_manager.execute_sql("SELECT nope FROM customers")
        assert not ok and "no such column" in err

    def test_output_contains_sql_rows_and_column_names(self, func_manager, mock):
        out = func_manager.database_query_tool("How many customers are in the database?")
        assert "SQL Query:" in out and "Database Results:" in out
        assert "{'customer_count': 10}" in out
        assert "COLUMNS: ['customer_count']" in out

    def test_aggregation_and_group_by(self, func_manager, mock):
        out = func_manager.database_query_tool("How many customers are in the database grouped by investment profile?")
        assert "GROUP BY" in out and "'investment_profile': 'moderate', 'customer_count': 4" in out

    def test_join_with_filtering(self, func_manager, mock):
        out = func_manager.database_query_tool("Which customers hold Tesla?")
        assert "JOIN" in out and "'symbol': 'TSLA'" in out and "WHERE" in out

    def test_retry_with_error_feedback(self, func_manager, mock):
        mock.bad_sql_once = True
        out = func_manager.database_query_tool("How many customers are in the database?")
        assert "customer_count" in out and "failed after" not in out
        assert func_manager.metrics["db_retries"] == 1

    def test_gives_up_after_max_attempts_with_clear_message(self, func_manager, monkeypatch):
        monkeypatch.setattr(func_manager, "generate_sql", lambda q, e=None: "SELECT broken FROM nowhere")
        out = func_manager.database_query_tool("anything")
        assert "Database query failed after 3 attempts" in out and "no such table" in out

    def test_llm_outage_is_reported_not_raised(self, func_manager, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError("LLM down")
        monkeypatch.setattr(func_manager, "llm", SimpleNamespace(complete=boom))   # pydantic LLM: swap the object
        assert "failed" in func_manager.database_query_tool("How many customers?").lower()

    def test_result_row_cap(self, func_manager):
        text = func_manager.format_db_results("SELECT x", [(i,) for i in range(120)], ["x"])
        assert "showing first 50 of 120 rows" in text and text.count("{'x':") == 50

    def test_tool_call_via_function_tool(self, func_manager, mock):
        tool = func_manager.get_tools()[0]
        assert "customer_count" in str(tool.call("How many customers are in the database?"))


# ========================================================================================
# 2b. FUNCTION TOOLS - market data
# ========================================================================================
class TestFunctionToolsMarket:
    def test_symbol_detection(self):
        detect = FunctionToolsManager.detect_symbols
        assert detect("What is Apple's stock price?") == ["AAPL"]
        assert detect("Compare TSLA and Alphabet") == ["TSLA", "GOOGL"]
        assert detect("google, tesla and apple") == ["GOOGL", "TSLA", "AAPL"]
        assert detect("what is the weather") == []

    def test_formats_price_change_percent_volume(self, func_manager, monkeypatch):
        monkeypatch.setattr(func_manager, "_fetch_yfinance", lambda s: quote(s))
        out = func_manager.finance_market_search_tool("What is Apple's current stock price?")
        assert "AAPL" in out and "$150.00" in out
        assert "+$5.00" in out and "+3.45%" in out          # change and percent change
        assert "1,000,000" in out and "yfinance" in out

    def test_negative_change(self, func_manager, monkeypatch):
        monkeypatch.setattr(func_manager, "_fetch_yfinance", lambda s: quote(s, price=90, prev=100))
        out = func_manager.finance_market_search_tool("tesla price")
        assert "-$10.00 (-10.00%)" in out

    def test_multiple_companies(self, func_manager, monkeypatch):
        monkeypatch.setattr(func_manager, "_fetch_yfinance", lambda s: quote(s))
        out = func_manager.finance_market_search_tool("Compare Apple and Tesla stock prices")
        assert "AAPL" in out and "TSLA" in out and "GOOGL" not in out

    def test_generic_market_question_covers_tracked_companies(self, func_manager, monkeypatch):
        monkeypatch.setattr(func_manager, "_fetch_yfinance", lambda s: quote(s))
        out = func_manager.finance_market_search_tool("Show me current stock prices")
        assert all(sym in out for sym in ("AAPL", "GOOGL", "TSLA"))

    def test_unknown_company_message(self, func_manager):
        assert "No supported company" in func_manager.finance_market_search_tool("what about banana")

    def test_second_source_when_yfinance_fails(self, func_manager, monkeypatch):
        def boom(symbol):
            raise ConnectionError("yfinance down")
        monkeypatch.setattr(func_manager, "_fetch_yfinance", boom)
        monkeypatch.setattr(func_manager, "_fetch_yahoo_chart", lambda s: quote(s, source="Yahoo Finance chart API"))
        out = func_manager.finance_market_search_tool("Apple price")
        assert "chart API" in out and "NOTE: live data unavailable" not in out

    def test_database_fallback_when_all_live_sources_fail(self, func_manager, monkeypatch):
        def boom(symbol):
            raise ConnectionError("offline")
        monkeypatch.setattr(func_manager, "_fetch_yfinance", boom)
        monkeypatch.setattr(func_manager, "_fetch_yahoo_chart", boom)
        out = func_manager.finance_market_search_tool("Apple price")
        assert "local database" in out and "live data unavailable" in out and "$" in out
        assert func_manager.metrics["market_fallbacks"] == 1

    def test_failure_reported_when_everything_fails(self, func_manager, monkeypatch):
        def boom(symbol):
            raise ConnectionError("offline")
        monkeypatch.setattr(func_manager, "_fetch_yfinance", boom)
        monkeypatch.setattr(func_manager, "_fetch_yahoo_chart", boom)
        monkeypatch.setattr(func_manager, "_fetch_database_fallback", boom)
        out = func_manager.finance_market_search_tool("Apple price")
        assert "Market data unavailable for AAPL" in out

    def test_cache_avoids_second_api_call(self, func_manager, monkeypatch):
        calls = []
        monkeypatch.setattr(func_manager, "_fetch_yfinance", lambda s: calls.append(s) or quote(s))
        func_manager.finance_market_search_tool("Apple price")
        func_manager.finance_market_search_tool("Apple price again")
        assert calls == ["AAPL"] and func_manager.metrics["market_cache_hits"] == 1

    def test_circuit_breaker_opens_after_repeated_failures(self, func_manager, monkeypatch):
        calls = []
        def boom(symbol):
            calls.append(symbol)
            raise ConnectionError("offline")
        monkeypatch.setattr(func_manager, "_fetch_yfinance", boom)
        monkeypatch.setattr(func_manager, "_fetch_yahoo_chart", boom)
        for _ in range(3):
            func_manager.get_real_stock_data("AAPL")
        assert func_manager.market_breaker.is_open
        n = len(calls)
        data = func_manager.get_real_stock_data("TSLA")          # served from DB, API untouched
        assert len(calls) == n and data["success"] and data["fallback"]

    def test_circuit_breaker_and_cache_primitives(self, monkeypatch):
        cb = fintool_config.CircuitBreaker(failure_threshold=2, reset_seconds=0.0)
        cb.record_failure(); cb.record_failure()
        assert cb.opened_at is not None
        assert cb.allow()                                         # reset window 0s -> half-open
        cache = fintool_config.TTLCache(ttl_seconds=-1)
        cache.set("k", 1)
        assert cache.get("k") is None                             # expired immediately
        attempts = []
        def flaky():
            attempts.append(1)
            if len(attempts) < 3:
                raise ValueError("x")
            return "ok"
        assert fintool_config.retry_call(flaky, attempts=3) == "ok"

    def test_live_yfinance_integration_optional(self, func_manager):
        """Hits the real Yahoo Finance API (skipped unless FINTOOL_LIVE_MARKET=1)."""
        if os.getenv("FINTOOL_LIVE_MARKET") != "1":
            pytest.skip("set FINTOOL_LIVE_MARKET=1 to test the live market API")
        out = func_manager.finance_market_search_tool("Apple stock price")
        assert "AAPL" in out and "$" in out


# ========================================================================================
# 2c. FUNCTION TOOLS - PII protection
# ========================================================================================
SAMPLE_RESULT = """SQL Query: SELECT first_name, last_name, email, phone, total_portfolio_value FROM customers
Database Results:
{'first_name': 'John', 'last_name': 'Smith', 'email': 'john.smith@email.com', 'phone': '555-0101', 'total_portfolio_value': 75000.0}
{'first_name': 'Sarah', 'last_name': 'Johnson', 'email': 'sarah.johnson@email.com', 'phone': '555-0102', 'total_portfolio_value': 150000.0}
COLUMNS: ['first_name', 'last_name', 'email', 'phone', 'total_portfolio_value']"""


class TestFunctionToolsPII:
    @pytest.mark.parametrize("column,expected", [
        ("email", "email"), ("customer_email", "email"), ("phone", "phone"), ("mobile_number", "phone"),
        ("first_name", "first_name"), ("last_name", "last_name"), ("customer_name", "name"),
        ("address", "address"), ("street_address", "address"), ("ssn", "ssn"), ("social_security_number", "ssn"),
        ("date_of_birth", "dob"), ("account_number", "account"),
        ("revenue", None), ("symbol", None), ("company_name", None), ("name", None), ("account_balance", None),
        ("investment_profile", None), ("customer_id", None)])
    def test_detection_by_column_name(self, column, expected):
        assert pii_type_for_column(column) == expected

    def test_detect_pii_fields_set(self, func_manager):
        cols = ["id", "first_name", "email", "phone", "revenue"]
        assert func_manager.detect_pii_fields(cols) == {"first_name", "email", "phone"}

    @pytest.mark.parametrize("pii_type,value,expected", [
        ("email", "abc@gmail.com", "***@gmail.com"),
        ("phone", "123-456-7890", "***-***-7890"),
        ("phone", "555-0101", "***-0101"),
        ("phone", "(214) 555-0123", "(***) ***-0123"),
        ("first_name", "John", "****"),
        ("last_name", "Smith", "*****"),
        ("name", "John Doe", "**** ****"),
        ("address", "12 Main Street, Dallas", "*** (address masked)"),
        ("ssn", "123-45-6789", "***-**-6789"),
        ("dob", "1990-05-17", "****-**-**"),
        ("account", "1234567890", "******7890"),
        ("email", None, "None"),
    ])
    def test_type_specific_masks(self, pii_type, value, expected):
        assert mask_value_by_type(pii_type, value) == expected

    def test_mask_field_value_uses_column_name(self, func_manager):
        assert func_manager.mask_field_value("email", "abc@gmail.com") == "***@gmail.com"
        assert func_manager.mask_field_value("first_name", "John") == "****"
        assert func_manager.mask_field_value("revenue", "100") == "100"          # non PII unchanged

    def test_masks_rows_and_adds_notice(self, func_manager):
        out = func_manager.pii_protection_tool(SAMPLE_RESULT, "['first_name', 'last_name', 'email', 'phone', 'total_portfolio_value']")
        assert "john.smith@email.com" not in out and "John" not in out and "Smith" not in out
        assert "'email': '***@email.com'" in out and "'phone': '***-0101'" in out
        assert "'first_name': '****'" in out
        assert "75000.0" in out                                              # non PII untouched
        assert "COLUMNS: ['first_name'" in out                               # metadata preserved
        assert "PII protection applied" in out and "email" in out.split("PII protection applied")[1]

    def test_columns_taken_from_text_when_not_passed(self, func_manager):
        out = func_manager.pii_protection_tool(SAMPLE_RESULT)
        assert "***@email.com" in out and "john.smith" not in out

    def test_free_text_with_columns(self, func_manager):
        text = "Customer: John Doe, Email: john@example.com, Phone: 555-1234"
        out = func_manager.pii_protection_tool(text, "['customer_name', 'email', 'phone']")
        assert "John Doe" not in out and "john@example.com" not in out
        assert "***@example.com" in out and "***-1234" in out and "PII protection applied" in out

    def test_pii_tool_call_signature_used_by_provided_tests(self, func_manager):
        tool = func_manager.get_tools()[2]
        out = str(tool.call("Customer: John Doe, Email: john@example.com", "['name', 'email']"))
        assert out != "Customer: John Doe, Email: john@example.com" and "***@example.com" in out

    def test_idempotent(self, func_manager):
        once = func_manager.pii_protection_tool(SAMPLE_RESULT)
        body = once.split("\n🔒")[0]
        twice = func_manager.pii_protection_tool(body)
        assert twice.split("\n🔒")[0] == body

    def test_no_pii_returns_data_unchanged(self, func_manager):
        text = "Database Results:\n{'symbol': 'AAPL', 'revenue': 100}\nCOLUMNS: ['symbol', 'revenue']"
        out = func_manager.pii_protection_tool(text)
        assert out.startswith(text) and "no sensitive fields detected" in out

    def test_content_patterns_catch_unlabelled_emails_and_ssn(self, func_manager):
        out = func_manager.pii_protection_tool("note: reach me at a.b@corp.com, ssn 123-45-6789", "[]")
        assert "***@corp.com" in out and "***-**-6789" in out

    def test_parse_column_names_variants(self):
        assert parse_column_names("['a', 'b']") == ["a", "b"]
        assert parse_column_names("a, b") == ["a", "b"]
        assert parse_column_names(["x"]) == ["x"] and parse_column_names("") == [] and parse_column_names(None) == []

    def test_digits_helper(self):
        assert mask_digits_keep_last4("5551234567") == "******4567"


# ========================================================================================
# 3. AGENT COORDINATOR
# ========================================================================================
class TestAgentCoordinator:
    def test_settings_configuration(self):
        agent = AgentCoordinator()
        assert agent.llm.model == fintool_config.get_llm_model()
        assert agent.llm.api_base == (os.getenv("OPENAI_API_BASE") or fintool_config.VOCAREUM_API_BASE)
        assert Settings.llm is agent.llm
        assert Settings.embed_model.model_name == fintool_config.get_embedding_model()

    def test_create_tools_builds_six_tools(self, coordinator_ready):
        status = coordinator_ready.get_status()
        assert status["document_tools"] == 3 and status["function_tools"] == 3
        assert status["total_tools"] == 6 and status["ready"] and status["system_ready"]
        assert len(coordinator_ready.list_available_tools()) == 6
        assert coordinator_ready.get_available_tools()["total_tools"] == 6

    def test_not_ready_before_setup(self):
        status = AgentCoordinator().get_status()
        assert not status["ready"] and status["total_tools"] == 0

    def test_setup_accepts_prebuilt_tools(self, coordinator_ready):
        agent = AgentCoordinator()
        agent.setup(document_tools=coordinator_ready.document_tools, function_tools=coordinator_ready.function_tools)
        assert agent.get_status()["ready"]

    # ---- PII coordination -------------------------------------------------------------
    def test_detect_pii_fields(self):
        agent = AgentCoordinator()
        found = agent._detect_pii_fields(['customer_name', 'email_address', 'phone_number', 'revenue', 'stock_price',
                                          'first_name', 'ssn', 'address'])
        assert found == {'customer_name', 'email_address', 'phone_number', 'first_name', 'ssn', 'address'}

    def test_pii_protection_applied_to_database_results(self, coordinator_ready):
        out = coordinator_ready._check_and_apply_pii_protection("database_query_tool", SAMPLE_RESULT)
        assert "john.smith@email.com" not in out and "***@email.com" in out and "PII protection applied" in out

    def test_no_protection_when_no_pii_columns(self, coordinator_ready):
        text = "Database Results:\n{'symbol': 'AAPL', 'shares': 5}\nCOLUMNS: ['symbol', 'shares']"
        assert coordinator_ready._check_and_apply_pii_protection("database_query_tool", text) == text

    def test_protection_only_for_database_tool_and_needs_columns(self, coordinator_ready):
        assert coordinator_ready._check_and_apply_pii_protection("AAPL_10k_filing_tool", SAMPLE_RESULT) == SAMPLE_RESULT
        no_cols = "{'email': 'a@b.com'}"
        assert coordinator_ready._check_and_apply_pii_protection("database_query_tool", no_cols) == no_cols

    def test_fails_closed_when_pii_tool_missing(self):
        agent = AgentCoordinator()
        out = agent._check_and_apply_pii_protection("database_query_tool", SAMPLE_RESULT)
        assert "john.smith@email.com" not in out and "withheld" in out

    def test_fails_closed_when_pii_tool_breaks(self, coordinator_ready, monkeypatch):
        def boom(*args, **kwargs):
            raise RuntimeError("boom")
        stub_tool(coordinator_ready, monkeypatch, "pii_protection_tool", boom)
        out = coordinator_ready._check_and_apply_pii_protection("database_query_tool", SAMPLE_RESULT)
        assert "john.smith@email.com" not in out and "withheld" in out

    # ---- routing ----------------------------------------------------------------------
    def test_parse_tool_indices(self):
        parse = AgentCoordinator._parse_tool_indices
        assert parse("[0, 3]", 5) == [0, 3]
        assert parse("Use tools 1 and 2", 5) == [1, 2]
        assert parse("[9, 2, 2, -1]", 5) == [2]
        assert parse("none", 5) == []

    def test_routing_prompt_has_tools_and_guidelines(self, coordinator_ready):
        tools = coordinator_ready._routable_tools()
        prompt = coordinator_ready._build_routing_prompt("What is Apple's revenue?", tools)
        assert "ROUTING GUIDELINES" in prompt and "database_query_tool" in prompt
        assert "finance_market_search_tool" in prompt and "AAPL_10k_filing_tool" in prompt
        assert "pii_protection_tool:" not in prompt                  # PII tool is automatic, never routed
        assert "JSON array" in prompt and "What is Apple's revenue?" in prompt

    def test_llm_routing_selects_tools(self, coordinator_ready, mock):
        names = lambda q: [t.metadata.name for t in coordinator_ready._intelligent_routing(q)]
        assert names("What are Apple's main business segments according to the 10-K?") == ["AAPL_10k_filing_tool"]
        assert names("Which of our customers hold stock?") == ["database_query_tool"]
        assert set(names("Analyze Tesla: customer holdings, current stock price and 10-K supply chain risks")) == \
            {"TSLA_10k_filing_tool", "database_query_tool", "finance_market_search_tool"}

    def test_keyword_fallback_when_llm_router_is_garbage(self, coordinator_ready, mock):
        mock.fail_routing = True
        results = coordinator_ready._route_query("What is Tesla's current stock price?")
        assert [r[0] for r in results] == ["finance_market_search_tool"]
        assert coordinator_ready.metrics["routing_fallbacks"] >= 1

    def test_keyword_fallback_when_llm_is_down(self, coordinator_ready, mock):
        mock.fail_chat = True
        results = coordinator_ready._route_query("How many customers do we have in the database?")
        assert results[0][0] == "database_query_tool"                # SQL generation fails too -> still a clean string
        assert isinstance(results[0][2], str)

    def test_simple_routing_rules(self, coordinator_ready):
        names = lambda q: [t.metadata.name for t in coordinator_ready._simple_routing(q)]
        assert names("What are Google's risk factors in the 10-K?") == ["GOOGL_10k_filing_tool"]
        assert names("Show me Tesla stock price") == ["finance_market_search_tool"]
        assert names("Which customers own Apple stock?") == ["database_query_tool"]
        assert set(names("Apple 10-K business segments, current stock price and customers who own it")) == \
            {"AAPL_10k_filing_tool", "finance_market_search_tool", "database_query_tool"}
        assert names("Protect sensitive customer data") == ["database_query_tool"]

    def test_route_query_returns_name_description_result_tuples(self, coordinator_ready, monkeypatch):
        tool = stub_tool(coordinator_ready, monkeypatch, "finance_market_search_tool", lambda query: "MARKET RESULT")
        monkeypatch.setattr(coordinator_ready, "_intelligent_routing", lambda q: [tool])
        results = coordinator_ready._route_query("price?")
        assert results == [("finance_market_search_tool", tool.metadata.description, "MARKET RESULT")]

    def test_tool_failure_is_contained(self, coordinator_ready, monkeypatch):
        def outage(query):
            raise RuntimeError("API outage")
        tool = stub_tool(coordinator_ready, monkeypatch, "finance_market_search_tool", outage)
        monkeypatch.setattr(coordinator_ready, "_intelligent_routing", lambda q: [tool])
        name, _, result = coordinator_ready._route_query("price?")[0]
        assert name == "finance_market_search_tool" and "could not answer" in result and "API outage" in result

    # ---- query(): passthrough vs synthesis ----------------------------------------------
    def test_single_tool_result_returned_directly(self, coordinator_ready, monkeypatch):
        tool = stub_tool(coordinator_ready, monkeypatch, "finance_market_search_tool", lambda query: "EXACT TOOL OUTPUT")
        monkeypatch.setattr(coordinator_ready, "_intelligent_routing", lambda q: [tool])
        monkeypatch.setattr(coordinator_ready, "_synthesize_results",
                            lambda *a: pytest.fail("single-tool answers must not be re-synthesized"))
        assert coordinator_ready.query("price of AAPL?") == "EXACT TOOL OUTPUT"

    def test_multi_tool_results_are_synthesized_by_llm(self, coordinator_ready, monkeypatch):
        db = stub_tool(coordinator_ready, monkeypatch, "database_query_tool", lambda query: "DB FACTS")
        market = stub_tool(coordinator_ready, monkeypatch, "finance_market_search_tool", lambda query: "MARKET FACTS")
        monkeypatch.setattr(coordinator_ready, "_intelligent_routing", lambda q: [db, market])
        seen = {}
        def fake_llm(prompt):
            seen["prompt"] = prompt
            return "COMBINED ANSWER"
        monkeypatch.setattr(coordinator_ready, "llm", SimpleNamespace(complete=fake_llm))
        answer = coordinator_ready.query("Compare holdings with price")
        assert answer == "COMBINED ANSWER"
        assert "DB FACTS" in seen["prompt"] and "MARKET FACTS" in seen["prompt"]
        assert "SOURCE: database_query_tool" in seen["prompt"] and "SOURCE: finance_market_search_tool" in seen["prompt"]
        assert "masked" in seen["prompt"].lower()

    def test_synthesis_accepts_dicts_and_degrades_gracefully(self, coordinator_ready, monkeypatch):
        def down(prompt):
            raise RuntimeError("down")
        monkeypatch.setattr(coordinator_ready, "llm", SimpleNamespace(complete=down))
        out = coordinator_ready._synthesize_results("q", [{"tool": "a", "result": "A-DATA"}, ("b", "desc", "B-DATA")])
        assert "A-DATA" in out and "B-DATA" in out and "synthesis unavailable" in out

    def test_query_without_tools_gives_helpful_message(self, monkeypatch):
        agent = AgentCoordinator()
        monkeypatch.setattr(agent, "_create_tools", lambda: None)
        assert "could not find any available tool" in agent.query("anything")

    def test_metrics_are_recorded(self, coordinator_ready, monkeypatch):
        tool = stub_tool(coordinator_ready, monkeypatch, "finance_market_search_tool", lambda query: "x")
        monkeypatch.setattr(coordinator_ready, "_intelligent_routing", lambda q: [tool])
        before = coordinator_ready.metrics["queries"]
        coordinator_ready.query("price")
        assert coordinator_ready.metrics["queries"] == before + 1
        assert coordinator_ready.metrics["tool_calls"]["finance_market_search_tool"] >= 1


# ========================================================================================
# 4. SYSTEM INTEGRATION (diverse query types, end to end through HTTP + LlamaIndex)
# ========================================================================================
class TestSystemIntegration:
    def test_vocareum_config_in_all_three_modules(self):
        for cls in (DocumentToolsManager, FunctionToolsManager, AgentCoordinator):
            source = inspect.getsource(cls._configure_settings)
            assert "api_base" in source and "OPENAI_API_BASE" in source, cls.__name__
            assert "OpenAIEmbedding(" in source and "OpenAI(" in source
            assert "temperature=0" in source

    def test_api_base_resolution(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_BASE", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "voc-" + "x" * 12)
        assert fintool_config.resolve_api_base() == "https://openai.vocareum.com/v1"
        monkeypatch.delenv("OPENAI_API_KEY")
        assert fintool_config.resolve_api_base() == "https://openai.vocareum.com/v1"          # Vocareum is the default
        monkeypatch.setenv("OPENAI_API_KEY", "sk-" + "x" * 12)
        assert fintool_config.resolve_api_base() is None                                     # regular OpenAI key
        monkeypatch.setenv("OPENAI_API_BASE", "http://localhost:9999/v1")
        assert fintool_config.resolve_api_base() == "http://localhost:9999/v1"               # explicit override wins

    def test_model_defaults_and_overrides(self, monkeypatch):
        for var in ("LLM_MODEL", "OPENAI_MODEL", "EMBEDDING_MODEL"):
            monkeypatch.delenv(var, raising=False)
        assert fintool_config.get_llm_model() == "gpt-4o-mini"
        assert fintool_config.get_embedding_model() == "text-embedding-ada-002"
        monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
        assert fintool_config.get_llm_model() == "gpt-4o-mini"
        agent = AgentCoordinator()
        assert agent.llm.model == "gpt-4o-mini"

    def test_requests_reach_the_configured_endpoint_with_expected_models(self, coordinator_ready, mock):
        mock.models_seen.clear()
        coordinator_ready.query("How many customers are in the database?")
        assert fintool_config.get_llm_model() in mock.models_seen
        assert all(a.startswith("Bearer ") for a in mock.api_keys_seen)

    @pytest.mark.parametrize("question,expected_in_answer", [
        ("What are Apple's main business segments according to the 10-K?", "MOCK 10-K ANSWER"),     # document
        ("How many customers are in the database grouped by investment profile?", "customer_count"), # database
        ("What is Tesla's current stock price and trading volume?", "TSLA"),                        # market
    ])
    def test_single_tool_query_types(self, coordinator_ready, mock, monkeypatch, question, expected_in_answer):
        # market data is live data -> stub the network source, everything else runs for real
        import helper_modules.function_tools as ft
        monkeypatch.setattr(ft.FunctionToolsManager, "_fetch_yfinance", lambda self, s: quote(s))
        coordinator_ready.function_manager.market_cache.clear()
        assert expected_in_answer in coordinator_ready.query(question)

    def test_pii_query_end_to_end_is_masked(self, coordinator_ready, mock, monkeypatch):
        db = coordinator_ready.function_tools[0]
        monkeypatch.setattr(coordinator_ready, "_intelligent_routing", lambda q: [db])
        answer = coordinator_ready.query("Show me customer details including names and emails for customers who own Apple stock")
        assert "@email.com" in answer and "***@email.com" in answer
        assert not re.search(r"[A-Za-z.]+@email\.com", answer.replace("***@email.com", ""))
        assert "'first_name': '" in answer and "PII protection applied" in answer
        assert re.findall(r"'first_name': '(\*+)'", answer)

    def test_non_pii_query_has_no_masking_notice(self, coordinator_ready, mock, monkeypatch):
        db = coordinator_ready.function_tools[0]
        monkeypatch.setattr(coordinator_ready, "_intelligent_routing", lambda q: [db])
        answer = coordinator_ready.query("Show portfolio values and investment profiles without customer details")
        assert "PII protection applied" not in answer and "total_portfolio_value" in answer

    def test_multi_tool_end_to_end(self, coordinator_ready, mock, monkeypatch):
        import helper_modules.function_tools as ft
        monkeypatch.setattr(ft.FunctionToolsManager, "_fetch_yfinance", lambda self, s: quote(s))
        coordinator_ready.function_manager.market_cache.clear()
        answer = coordinator_ready.query(
            "Analyze Tesla: customer holdings from our portfolio database, current stock price, and 10-K supply chain risks")
        assert answer.startswith("MOCK SYNTHESIS combining sources:")
        for tool in ("TSLA_10k_filing_tool", "database_query_tool", "finance_market_search_tool"):
            assert tool in answer

    def test_notebook_is_valid_and_has_no_stale_outputs_or_secrets(self):
        nb = json.loads((STARTER_DIR / "financial_agent_walkthrough.ipynb").read_text())
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code) >= 10 and len([c for c in nb["cells"] if c["cell_type"] == "markdown"]) >= 10
        blob = json.dumps(nb)
        assert not re.search(r"(sk|voc)-[A-Za-z0-9_\-]{16,}", blob)
        for cell in code:
            ast.parse("\n".join(l for l in "".join(cell["source"]).splitlines() if not l.lstrip().startswith(("%", "!"))))

    def test_notebook_runs_end_to_end(self, mock, tmp_path):
        """Execute financial_agent_walkthrough.ipynb top to bottom (against the mock server)."""
        nbformat = pytest.importorskip("nbformat")
        nbclient = pytest.importorskip("nbclient")
        nb = nbformat.read(str(STARTER_DIR / "financial_agent_walkthrough.ipynb"), as_version=4)
        client = nbclient.NotebookClient(nb, timeout=900, kernel_name="python3",
                                         resources={"metadata": {"path": str(STARTER_DIR)}})
        client.execute()
        text = "\n".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []))
        errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.output_type == "error"]
        assert not errors
        assert "All helper modules imported successfully" in text
        assert "Created 3 document tools" in text or "3 tools" in text or "Total Function Tools: 3" in text
        assert "System ready: ✅" in text
        assert "PII protection applied" in text
        nbformat.write(nb, str(tmp_path / "executed.ipynb"))


# ========================================================================================
# 5. BEST PRACTICES
# ========================================================================================
class TestBestPractices:
    @pytest.mark.parametrize("filename", HELPER_FILES + ["fintool_config.py"])
    def test_no_placeholders_left(self, filename):
        text = (STARTER_DIR / "helper_modules" / filename).read_text()
        for marker in ("YOUR CODE HERE", "not implemented yet", "Placeholder", "TODO:", "NotImplementedError"):
            assert marker not in text, f"{marker!r} still present in {filename}"

    @pytest.mark.parametrize("filename", HELPER_FILES + ["fintool_config.py"])
    def test_module_class_and_function_docstrings(self, filename):
        tree = ast.parse((STARTER_DIR / "helper_modules" / filename).read_text())
        assert ast.get_docstring(tree)
        missing = [n.name for n in ast.walk(tree)
                   if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("__") and not ast.get_docstring(n)
                   and n.name not in {"_sub", "_mask_email", "_mask_ssn", "_mask_name", "_mask_phone", "BoundHandler", "<lambda>"}]
        assert missing == []

    def test_no_hardcoded_api_keys_anywhere(self):
        pattern = re.compile(r"(sk-[A-Za-z0-9_\-]{20,}|voc-[A-Za-z0-9_\-]{12,})")
        for path in list((STARTER_DIR / "helper_modules").glob("*.py")) + list((STARTER_DIR / "tests").glob("*.py")) \
                + [STARTER_DIR / "financial_agent_walkthrough.ipynb", STARTER_DIR / ".env.example", STARTER_DIR / "README.md"]:
            assert not pattern.search(path.read_text()), f"possible API key in {path.name}"

    def test_api_key_never_printed_by_modules(self):
        for filename in HELPER_FILES + ["fintool_config.py"]:
            text = (STARTER_DIR / "helper_modules" / filename).read_text()
            assert not re.search(r"print\([^)]*OPENAI_API_KEY", text)
            assert not re.search(r"(logger|logging)\.\w+\([^)]*OPENAI_API_KEY", text)

    def test_env_files_are_git_ignored_and_absent(self):
        assert ".env" in (STARTER_DIR / ".gitignore").read_text().split()
        repo_root = STARTER_DIR.parent.parent
        if (repo_root / ".gitignore").exists():
            assert ".env" in (repo_root / ".gitignore").read_text().split()
        tracked = subprocess.run(["git", "ls-files"], cwd=repo_root, capture_output=True, text=True).stdout.split()
        assert not [f for f in tracked if f.endswith("/.env") or f == ".env"]

    def test_requirements_cover_all_imports(self):
        req = (STARTER_DIR / "requirements.txt").read_text().lower()
        for pkg in ("llama-index", "llama-index-llms-openai", "llama-index-embeddings-openai", "yfinance", "pandas",
                    "python-dotenv", "requests", "openai", "pypdf"):
            assert pkg in req, pkg

    def test_readme_documents_project(self):
        readme = (STARTER_DIR / "README.md").read_text()
        for heading in ("Implementation Summary", "Architecture", "Testing", "Vocareum"):
            assert heading in readme
