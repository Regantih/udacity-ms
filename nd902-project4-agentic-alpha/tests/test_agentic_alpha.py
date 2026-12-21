"""Offline test-suite for Project 4: Agentic Alpha.

Run from the project directory:   pytest tests/test_agentic_alpha.py -v

No network access and no real API key are needed: Yahoo Finance is replaced by
deterministic frames / the built-in demo data and the LLM is PydanticAI's
TestModel, so the tests exercise the real tools, agents and Streamlit app.
"""
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from http.server import BaseHTTPRequestHandler

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from pydantic_ai.messages import ModelRequest, ToolReturnPart
from pydantic_ai.models.test import TestModel

PROJECT = Path(__file__).resolve().parents[1]
APP = PROJECT / "app"
sys.path.insert(0, str(APP))

from config import Config, VOCAREUM_BASE_URL  # noqa: E402
from models.trading_models import (  # noqa: E402
    ComplianceResponse, ComplianceStatus, FibonacciResponse, RiskLevel, Sentiment,
    SentimentResponse, StockDataResponse, SupervisorDecision, TradingDecision, TradingSignal,
)
import tools.pydantic_market_tools as mt  # noqa: E402
from agents.pydantic_agents import Dependencies, PydanticTradingAgentSystem  # noqa: E402

ENV_KEYS = ("OPENAI_API_KEY", "OPENAI_API_BASE", "OPENAI_MODEL")


# --------------------------------------------------------------------------- helpers
def make_df(closes, highs=None, lows=None, volumes=None):
    n = len(closes)
    closes = np.asarray(closes, dtype=float)
    idx = pd.bdate_range(end="2026-12-18", periods=n)
    return pd.DataFrame({
        "Open": closes,
        "High": np.asarray(highs if highs is not None else closes * 1.01, dtype=float),
        "Low": np.asarray(lows if lows is not None else closes * 0.99, dtype=float),
        "Close": closes,
        "Volume": np.asarray(volumes if volumes is not None else [1_000_000] * n, dtype=float),
    }, index=idx)


def fib_df(last_close, n=20):
    """High max=120, low min=100 -> 0%=120, 23.6%=115.28, 38.2%=112.36, 50%=110, 61.8%=107.64, 100%=100."""
    highs, lows, closes = [110.0] * n, [105.0] * n, [108.0] * n
    highs[5], lows[6], closes[-1] = 120.0, 100.0, last_close
    return make_df(closes, highs, lows)


def random_walk_df(n=80, seed=1):
    rng = np.random.default_rng(seed)
    closes = 100 * np.cumprod(1 + rng.normal(0.001, 0.01, n))
    return make_df(closes, volumes=rng.integers(900_000, 1_100_000, n))


def tool_returns(result):
    out = {}
    for m in result.all_messages():
        if isinstance(m, ModelRequest):
            for p in m.parts:
                if isinstance(p, ToolReturnPart):
                    out[p.tool_name] = str(p.content)
    return out


def tool_names(agent):
    return set(agent._function_toolset.tools)


class _Boom:
    def __init__(self, *a, **k):
        raise RuntimeError("network disabled in tests")


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Run every test in a scratch cwd (CSV storage is cwd-relative), offline and key-less."""
    monkeypatch.chdir(tmp_path)
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(Config, "OPENAI_API_KEY", "", raising=False)
    monkeypatch.setattr(Config, "OPENAI_API_BASE", "", raising=False)
    monkeypatch.setattr(Config, "OPENAI_MODEL", "", raising=False)
    monkeypatch.setattr(mt.yf, "Ticker", _Boom)      # Yahoo Finance unreachable -> demo data
    import data.market_data as md
    monkeypatch.setattr(md.yf, "Ticker", _Boom)


@pytest.fixture
def system():
    return PydanticTradingAgentSystem(model=TestModel())


# --------------------------------------------------------------------------- config / keys
class TestConfig:
    def test_no_key_by_default(self):
        assert Config.get_openai_api_key() == ""
        assert not Config.has_openai_key()
        assert Config.get_openai_base_url() is None

    def test_placeholder_key_is_ignored(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "your_openai_api_key_here")
        assert Config.get_openai_api_key() == ""

    def test_plain_openai_key_uses_default_endpoint(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
        assert Config.get_openai_api_key() == "sk-test-not-real"
        assert Config.get_openai_base_url() is None

    def test_vocareum_key_selects_vocareum_base_url(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "voc-test-not-real")
        assert Config.get_openai_base_url() == "https://openai.vocareum.com/v1" == VOCAREUM_BASE_URL

    def test_explicit_api_base_wins(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "voc-test-not-real")
        monkeypatch.setenv("OPENAI_API_BASE", "https://example.test/v1")
        assert Config.get_openai_base_url() == "https://example.test/v1"

    def test_model_default_and_override(self, monkeypatch):
        assert Config.get_model_name() == "gpt-4o-mini"
        monkeypatch.setenv("OPENAI_MODEL", "gpt-4o")
        assert Config.get_model_name() == "gpt-4o"

    def test_system_builds_vocareum_openai_model(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "voc-test-not-real")
        s = PydanticTradingAgentSystem()
        assert str(s.model.base_url).rstrip("/") == "https://openai.vocareum.com/v1"
        assert s.model.model_name == "gpt-4o-mini"
        assert len(s.agents) == 6

    def test_system_without_key_still_starts_with_lazy_model(self):
        s = PydanticTradingAgentSystem()
        assert s.model == "openai:gpt-4o-mini"

    def test_run_without_key_returns_error_not_crash(self):
        out = PydanticTradingAgentSystem().run_trading_signal_analysis("AAPL", random_walk_df())
        assert "error" in out and isinstance(out["error"], str)

    def test_no_hardcoded_keys_or_env_files_in_project(self):
        pattern = re.compile(r"(sk-[A-Za-z0-9_-]{16,}|voc-[A-Za-z0-9_-]{16,})")
        for path in PROJECT.rglob("*"):
            if path.is_file() and path.suffix in {".py", ".md", ".txt", ".csv"} and "__pycache__" not in path.parts \
                    and path.name != "test_agentic_alpha.py":
                assert not pattern.search(path.read_text(errors="ignore")), path
        assert not list(PROJECT.rglob(".env*"))

    def test_source_never_prints_the_api_key(self):
        for path in APP.rglob("*.py"):
            for line in path.read_text().splitlines():
                if line.strip().startswith("print("):
                    assert "api_key" not in line.lower() and "OPENAI_API_KEY" not in line


# --------------------------------------------------------------------------- fibonacci tool
class TestFibonacciTool:
    def test_levels_math(self):
        r = mt.calculate_fibonacci_levels("AAPL", 20, data=fib_df(110))
        assert isinstance(r, FibonacciResponse)
        lv = r.fibonacci_levels
        assert lv["0%"] == pytest.approx(120) and lv["100%"] == pytest.approx(100)
        assert lv["23.6%"] == pytest.approx(115.28) and lv["38.2%"] == pytest.approx(112.36)
        assert lv["50%"] == pytest.approx(110) and lv["61.8%"] == pytest.approx(107.64)
        assert list(lv.values()) == sorted(lv.values(), reverse=True)

    @pytest.mark.parametrize("price,signal,confidence", [
        (110, TradingSignal.BUY, 0.75),     # in the 38.2%-61.8% golden zone
        (116, TradingSignal.SELL, 0.65),    # above 23.6%
        (114, TradingSignal.HOLD, 0.5),     # between 23.6% and 38.2%
        (104, TradingSignal.HOLD, 0.5),     # below 61.8%
    ])
    def test_signals(self, price, signal, confidence):
        r = mt.calculate_fibonacci_levels("AAPL", 20, data=fib_df(price))
        assert r.signal == signal and r.confidence == confidence
        assert r.current_price == pytest.approx(price) and "near" in r.analysis

    def test_fetches_when_no_data_given(self, monkeypatch):
        calls = []
        monkeypatch.setattr(mt, "_fetch_history", lambda s, p, d: calls.append((s, p, d)) or fib_df(110))
        r = mt.calculate_fibonacci_levels("MSFT", 20)
        assert calls == [("MSFT", "40d", 20)] and r.symbol == "MSFT" and r.signal == TradingSignal.BUY

    def test_offline_falls_back_to_demo_data(self):
        r = mt.calculate_fibonacci_levels("AAPL", 20)       # yfinance raises -> demo data
        assert r.confidence > 0 and len(r.fibonacci_levels) == 6 and r.current_price > 0

    def test_error_path_is_a_valid_hold_response(self):
        r = mt.calculate_fibonacci_levels("AAPL", 20, data=pd.DataFrame({"x": [1, 2, 3]}))
        assert r.signal == TradingSignal.HOLD and r.confidence == 0.0 and "Error" in r.analysis
        assert FibonacciResponse.model_validate(r.model_dump())

    def test_helper_nearest_level(self):
        assert "50%" in mt.find_nearest_fib_level(110.1, {"0%": 120, "50%": 110, "100%": 100})
        assert mt.find_nearest_fib_level(1, {}) == "unknown level"


# --------------------------------------------------------------------------- market data tools
class TestMarketDataTools:
    def test_get_stock_data_with_supplied_frame_has_indicators(self):
        r = mt.get_stock_data("AAPL", "3mo", data=random_walk_df(80))
        assert isinstance(r, StockDataResponse) and r.data_points == 80
        ti = r.technical_indicators
        assert ti.rsi is not None and 0 <= ti.rsi <= 100
        # MarketData names these Signal_Line/Upper_Band/Lower_Band/MA20 -> must still be mapped
        assert ti.macd is not None and ti.macd_signal is not None
        assert ti.bb_upper > ti.bb_middle > ti.bb_lower
        assert r.price_info.current_price == pytest.approx(random_walk_df(80)["Close"].iloc[-1])
        assert r.trend_analysis != "ERROR" and r.volume_analysis != "ERROR"

    def test_get_stock_data_accepts_precomputed_indicator_columns(self):
        df = random_walk_df(80)
        df["BB_Upper"], df["BB_Lower"], df["BB_Middle"] = 110.0, 90.0, 100.0
        df["MACD"], df["MACD_Signal"], df["RSI"] = 1.0, 0.5, 55.0
        ti = mt.get_stock_data("AAPL", data=df).technical_indicators
        assert (ti.bb_upper, ti.bb_lower, ti.bb_middle, ti.macd, ti.macd_signal, ti.rsi) == (110, 90, 100, 1, 0.5, 55)

    def test_get_stock_data_fetches_when_no_frame(self, monkeypatch):
        class Ticker:
            def __init__(self, symbol): self.symbol = symbol
            def history(self, period): return random_walk_df(60)
        monkeypatch.setattr(mt.yf, "Ticker", Ticker)
        r = mt.get_stock_data("GOOGL", "3mo")
        assert r.symbol == "GOOGL" and r.data_points == 60 and r.trend_analysis != "ERROR"

    def test_get_stock_data_offline_uses_demo_data(self):
        r = mt.get_stock_data("TSLA", "1mo")
        assert r.data_points > 0 and r.price_info.current_price > 0 and r.trend_analysis != "ERROR"

    def test_get_stock_data_error_response(self):
        r = mt.get_stock_data("AAPL", data=pd.DataFrame({"Close": []}))
        assert r.data_points == 0 and r.trend_analysis == "ERROR"

    def test_trend_and_volume_helpers(self):
        up = make_df([100, 101, 102, 104, 110])
        down = make_df([110, 108, 105, 104, 100])
        flat = make_df([100, 100.5, 100, 100.4, 100.2])
        assert mt.analyze_price_trend(up) == "STRONG_UPTREND"
        assert mt.analyze_price_trend(down) == "STRONG_DOWNTREND"
        assert mt.analyze_price_trend(flat) == "SIDEWAYS"
        assert mt.analyze_price_trend(make_df([1, 2])) == "INSUFFICIENT_DATA"
        spike = make_df([100] * 10, volumes=[100] * 7 + [900] * 3)
        assert mt.analyze_volume_patterns(spike) in {"HIGH_VOLUME", "ELEVATED_VOLUME"}
        assert mt.analyze_volume_patterns(make_df([100] * 10)) == "NORMAL_VOLUME"

    def test_sentiment_very_bullish_bearish_neutral(self, monkeypatch):
        vol = np.linspace(100, 1000, 10)
        frames = {
            "bull": make_df(np.linspace(100, 112, 10), volumes=vol),
            "bear": make_df(np.linspace(112, 100, 10), volumes=vol),
            "flat": make_df([100] * 10),
        }
        expect = {"bull": Sentiment.VERY_BULLISH, "bear": Sentiment.VERY_BEARISH, "flat": Sentiment.NEUTRAL}
        for name, df in frames.items():
            monkeypatch.setattr(mt, "_fetch_history", lambda s, p, d, df=df: df)
            r = mt.analyze_market_sentiment("AAPL", "3d")
            assert isinstance(r, SentimentResponse) and r.sentiment == expect[name]
            assert 0 < r.confidence <= 1

    def test_sentiment_offline_demo_and_error(self, monkeypatch):
        assert mt.analyze_market_sentiment("AAPL", "7d").confidence > 0
        monkeypatch.setattr(mt, "_fetch_history", lambda *a: pd.DataFrame({"x": [1]}))
        r = mt.analyze_market_sentiment("AAPL")
        assert r.sentiment == Sentiment.NEUTRAL and r.confidence == 0.0


# --------------------------------------------------------------------------- Reg M tool
class TestRegulationM:
    def _check(self, monkeypatch, df):
        monkeypatch.setattr(mt, "_fetch_history", lambda s, p, d: df)
        return mt.check_regulation_m_compliance("AAPL")

    def test_calm_market_is_compliant(self, monkeypatch):
        r = self._check(monkeypatch, make_df([100, 100.5, 100.2, 100.4, 100.1]))
        assert r.compliance_status == ComplianceStatus.COMPLIANT and r.recommendation == "APPROVED"
        assert r.violations == []

    def test_volume_spike_blocks_trades(self, monkeypatch):
        r = self._check(monkeypatch, make_df([100] * 5, volumes=[100, 100, 100, 100, 1000]))
        assert r.compliance_status == ComplianceStatus.VIOLATION_DETECTED
        assert r.recommendation == "BLOCK_TRADES" and r.volume_analysis.volume_spike_ratio > 3
        assert any("volume" in v.lower() for v in r.violations)

    def test_volatility_requires_review(self, monkeypatch):
        r = self._check(monkeypatch, make_df([100, 110, 100, 111, 100]))
        assert r.compliance_status == ComplianceStatus.REVIEW_REQUIRED
        assert r.recommendation == "PROCEED_WITH_CAUTION"

    def test_offline_demo_data_gives_auditable_result(self):
        r = mt.check_regulation_m_compliance("AAPL")
        assert ComplianceResponse.model_validate(r.model_dump()) and r.explanation
        assert r.volume_analysis.average_volume > 0

    def test_error_response(self, monkeypatch):
        r = self._check(monkeypatch, pd.DataFrame({"x": [1]}))
        assert "Error" in r.explanation and r.confidence == 0.0


# --------------------------------------------------------------------------- typed models
class TestModels:
    def valid(self, **over):
        d = dict(symbol="AAPL", decision="BUY", confidence=0.7, rationale="r", risk_level="LOW")
        d.update(over)
        return d

    def test_enums(self):
        assert [s.value for s in TradingSignal] == ["BUY", "SELL", "HOLD"]
        assert [r.value for r in RiskLevel] == ["LOW", "MEDIUM", "HIGH"]

    def test_valid_decision_parses_to_enums(self):
        d = TradingDecision(**self.valid(position_size_percent=12.5, entry_price=1, exit_price=2))
        assert d.decision is TradingSignal.BUY and d.risk_level is RiskLevel.LOW

    @pytest.mark.parametrize("bad", [
        dict(decision="MAYBE"), dict(decision="buy!"), dict(risk_level="EXTREME"),
        dict(confidence=1.5), dict(confidence=-0.1), dict(position_size_percent=150),
        dict(position_size_percent=-5), dict(symbol=None), dict(rationale=None),
    ])
    def test_invalid_decision_rejected(self, bad):
        with pytest.raises(ValidationError):
            TradingDecision(**self.valid(**bad))

    def test_supervisor_schema(self):
        with pytest.raises(ValidationError):
            SupervisorDecision(symbol="A", final_decision="BUY", confidence=1, rationale="", risk_assessment="LOW",
                               position_size_percent=101, compliance_approved=True, agent_consensus="")


# --------------------------------------------------------------------------- agents + tools wiring
class TestAgentTools:
    deps = staticmethod(lambda: Dependencies(symbol="AAPL", data=random_walk_df(80)))

    def run(self, system, name, tools):
        return system.agents[name].run_sync("go", deps=self.deps(), model=TestModel(call_tools=tools))

    def test_all_agents_created(self, system):
        assert set(system.agents) == {"market_analyst", "strategy_agent", "regulatory_agent",
                                      "risk_manager", "supervisor", "trading_signal_agent"}

    def test_market_analyst_fibonacci_tool_is_fixed(self, system):
        out = tool_returns(self.run(system, "market_analyst", ["get_fibonacci_analysis"]))
        assert out["get_fibonacci_analysis"].startswith("Fibonacci analysis: {")
        assert '"fibonacci_levels"' in out["get_fibonacci_analysis"]

    def test_strategy_fibonacci_tool(self, system):
        out = tool_returns(self.run(system, "strategy_agent", ["get_fibonacci_analysis"]))
        assert '"fibonacci_levels"' in out["get_fibonacci_analysis"]

    def test_strategy_get_market_data_tool_is_fixed(self, system):
        out = tool_returns(self.run(system, "strategy_agent", ["get_market_data"]))
        assert out["get_market_data"].startswith("Stock data retrieved: {")
        assert '"trend_analysis"' in out["get_market_data"]

    def test_strategy_get_market_data_works_without_session_data(self, system):
        deps = Dependencies(symbol="MSFT")                      # agent used outside the app
        r = system.agents["strategy_agent"].run_sync("go", deps=deps, model=TestModel(call_tools=["get_market_data"]))
        assert '"symbol":"MSFT"' in tool_returns(r)["get_market_data"]

    def test_every_agent_runs_all_of_its_tools_without_error(self, system):
        for name in system.agents:
            r = self.run(system, name, "all")
            assert r.output is not None, name

    def test_market_tool_uses_session_dataframe(self, system, monkeypatch):
        monkeypatch.setattr(mt, "_fetch_history", lambda *a: pytest.fail("should not fetch"))
        out = tool_returns(self.run(system, "market_analyst", ["get_market_data", "get_fibonacci_analysis"]))
        assert '"data_points":80' in out["get_market_data"]

    def test_run_market_analysis_only_market_by_default_flag(self, system):
        with system.agents["market_analyst"].override(model=TestModel()):
            res = system.run_market_analysis("AAPL", random_walk_df(), include_strategy_and_risk=False)
        assert set(res) == {"market_analysis"} and res["market_analysis"]["agent"] == "market_analyst"

    def test_run_strategy_and_risk_independently(self, system):
        with system.agents["strategy_agent"].override(model=TestModel()), \
                system.agents["risk_manager"].override(model=TestModel()):
            s = system.run_strategy_analysis("AAPL", random_walk_df())
            r = system.run_risk_analysis("AAPL", random_walk_df())
        assert isinstance(s["strategy_analysis"]["analysis"], TradingDecision)
        assert isinstance(r["risk_analysis"]["analysis"], TradingDecision)
        assert Path("data_storage/audit_trail.csv").exists()


# --------------------------------------------------------------------------- Regulatory agent
class TestRegulatoryAgent:
    OUT = dict(symbol="AAPL", compliance_status="REVIEW_REQUIRED", recommendation="PROCEED_WITH_CAUTION",
               confidence=0.7, violations=["High price volatility during analysis period"],
               volume_analysis=dict(recent_volume=10, average_volume=9, volume_spike_ratio=1.1),
               explanation="Reg M review needed")

    def test_regulatory_agent_returns_typed_compliance(self, system):
        with system.agents["regulatory_agent"].override(model=TestModel(custom_output_args=self.OUT)):
            res = system.run_regulatory_compliance("AAPL", {"strategy_signal": "BUY"}, data=random_walk_df())
        assert res["compliance_check"] is True and res["agent"] == "regulatory_agent"
        a = res["analysis"]
        assert isinstance(a, ComplianceResponse) and a.compliance_status is ComplianceStatus.REVIEW_REQUIRED
        assert a.violations and a.explanation

    def test_regulatory_tools_execute_and_write_audit_trail(self, system):
        deps = Dependencies(symbol="AAPL", data=random_walk_df())
        r = system.agents["regulatory_agent"].run_sync("go", deps=deps, model=TestModel(custom_output_args=self.OUT))
        out = tool_returns(r)
        assert out["check_compliance"].startswith("Compliance analysis: {")
        assert "Successfully" in out["save_compliance_audit"] or "audit" in out["save_compliance_audit"].lower()
        audit = pd.read_csv("data_storage/audit_trail.csv")
        assert (audit["decision_type"] == "REGULATORY").any()

    def test_regulatory_error_is_reported(self, system):
        bad = dict(self.OUT, compliance_status="NOT_A_STATUS")
        with system.agents["regulatory_agent"].override(model=TestModel(custom_output_args=bad)):
            res = system.run_regulatory_compliance("AAPL", {})
        assert res["compliance_check"] is False and "error" in res


# --------------------------------------------------------------------------- new typed Trading Signal agent
class TestTradingSignalAgent:
    OUT = dict(symbol="AAPL", decision="SELL", confidence=0.66, rationale="RSI 74 and price above 23.6% level",
               risk_level="HIGH", position_size_percent=5, entry_price=190.0, exit_price=180.0)

    def agent(self, system):
        return system.agents["trading_signal_agent"]

    def test_output_type_and_tools(self, system):
        a = self.agent(system)
        assert a.output_type is TradingDecision
        assert {"get_market_data", "get_fibonacci_analysis", "get_sentiment_analysis", "analyze_patterns"} <= tool_names(a)
        assert len(tool_names(a)) >= 1

    def test_returns_validated_trading_decision(self, system):
        with self.agent(system).override(model=TestModel(custom_output_args=self.OUT)):
            res = system.run_trading_signal_analysis("AAPL", random_walk_df())
        d = res["analysis"]
        assert isinstance(d, TradingDecision)
        assert d.decision is TradingSignal.SELL and d.risk_level is RiskLevel.HIGH
        assert (res["signal"], res["risk_level"], res["confidence"]) == ("SELL", "HIGH", 0.66)
        assert res["agent"] == "trading_signal_agent"

    def test_all_tools_execute(self, system):
        r = self.agent(system).run_sync("go", deps=Dependencies(symbol="AAPL", data=random_walk_df()),
                                        model=TestModel(custom_output_args=self.OUT))
        out = tool_returns(r)
        assert out["get_market_data"].startswith("Stock data retrieved")
        assert out["get_fibonacci_analysis"].startswith("Fibonacci analysis")
        assert out["get_sentiment_analysis"].startswith("Sentiment analysis")
        assert out["analyze_patterns"].startswith("Decision patterns")

    def test_prompt_enforces_enum_values(self, system):
        r = self.agent(system).run_sync("go", deps=Dependencies(symbol="NVDA"), model=TestModel(custom_output_args=dict(self.OUT, symbol="NVDA")))
        text = str(r.all_messages())
        assert "BUY, SELL, HOLD" in text and "LOW, MEDIUM, HIGH" in text and "NVDA" in text

    @pytest.mark.parametrize("bad", [
        dict(decision="MAYBE"), dict(risk_level="EXTREME"), dict(confidence=2), dict(position_size_percent=500),
    ])
    def test_schema_violations_become_errors_not_decisions(self, system, bad):
        with self.agent(system).override(model=TestModel(custom_output_args=dict(self.OUT, **bad))):
            res = system.run_trading_signal_analysis("AAPL", random_walk_df())
        assert "error" in res and "analysis" not in res

    def test_symbol_is_forced_to_the_requested_symbol(self, system):
        with self.agent(system).override(model=TestModel(custom_output_args=dict(self.OUT, symbol="ZZZZ"))):
            res = system.run_trading_signal_analysis("msft", random_walk_df())
        assert res["analysis"].symbol == "msft"

    def test_default_testmodel_output_is_schema_valid(self, system):
        with self.agent(system).override(model=TestModel()):
            res = system.run_trading_signal_analysis("AAPL", random_walk_df())
        assert res["signal"] in {"BUY", "SELL", "HOLD"} and res["risk_level"] in {"LOW", "MEDIUM", "HIGH"}


# --------------------------------------------------------------------------- Streamlit app integration
@pytest.fixture
def ui(monkeypatch):
    """The real app/main.py in streamlit's AppTest harness, with TestModel instead of OpenAI."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    import data.market_data as md

    st.cache_resource.clear()
    monkeypatch.setattr(PydanticTradingAgentSystem, "_build_model", lambda self: TestModel())
    monkeypatch.setattr(md.MarketData, "get_stock_data", lambda self, symbol, period="1mo", interval="1d": random_walk_df(80))
    calls = []
    for name in ("run_market_analysis", "run_strategy_analysis", "run_risk_analysis",
                 "run_regulatory_compliance", "run_supervisor_decision", "run_trading_signal_analysis"):
        orig = getattr(PydanticTradingAgentSystem, name)
        def spy(self, symbol, *a, __orig=orig, __name=name, **k):
            calls.append((__name, symbol))
            return __orig(self, symbol, *a, **k)
        monkeypatch.setattr(PydanticTradingAgentSystem, name, spy)
    at = AppTest.from_file(str(APP / "main.py"), default_timeout=90)
    at.calls = calls
    at.run()
    assert not at.exception, at.exception
    return at


def click(at, key):
    at.sidebar.button(key=key).click()
    at.run()
    assert not at.exception, at.exception


def load(at):
    next(b for b in at.sidebar.button if b.label == "Load Stock Data").click()
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["data"] is not None


class TestStreamlitApp:
    def test_module_functions_exist(self, ui):
        import ast
        tree = ast.parse((APP / "main.py").read_text())
        funcs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        assert {"run_market_analyst", "run_strategy_agent", "run_risk_manager", "run_regulatory_agent",
                "run_supervisor_agent", "run_trading_signal_agent"} <= funcs

    def test_new_sidebar_button_and_boot(self, ui):
        labels = [b.label for b in ui.sidebar.button]
        assert "🚦 Trading Signal Agent" in labels and "🏛️ Regulatory Agent" in labels
        assert ui.session_state["symbol"] == "AAPL"

    def test_agents_need_loaded_data(self, ui):
        click(ui, "signal_btn")
        assert any("load stock data" in e.value.lower() for e in ui.error)
        assert ui.session_state["trading_signal_analysis"] is None

    def test_trading_signal_agent_end_to_end(self, ui):
        load(ui)
        click(ui, "signal_btn")
        res = ui.session_state["trading_signal_analysis"]
        assert res["signal"] in {"BUY", "SELL", "HOLD"} and res["risk_level"] in {"LOW", "MEDIUM", "HIGH"}
        assert isinstance(res["raw_analysis"], TradingDecision)
        assert any("Trading Signal Agent Results" in e.label for e in ui.expander)
        shown = " ".join(m.value for m in ui.markdown)
        assert "**Signal:**" in shown and "**Risk Level:**" in shown
        audit = pd.read_csv("data_storage/audit_trail.csv")
        assert (audit["decision_type"] == "TRADING_SIGNAL").any()

    def test_regulatory_requires_market_and_strategy(self, ui):
        load(ui)
        click(ui, "regulatory_btn")
        assert any("Market Analyst" in e.value and "Strategy Agent" in e.value for e in ui.error)

    def test_regulatory_agent_is_connected_and_non_empty(self, ui):
        load(ui)
        click(ui, "market_btn")
        click(ui, "strategy_btn")
        click(ui, "regulatory_btn")
        reg = ui.session_state["regulatory_analysis"]
        assert reg and reg["compliance_status"] in {s.value for s in ComplianceStatus}
        assert reg["recommendation"] and reg["recommendation"] != "SEE_AGENT_OUTPUT"
        assert isinstance(reg["raw_analysis"], ComplianceResponse)
        audit = pd.read_csv("data_storage/audit_trail.csv")
        assert (audit["decision_type"] == "REGULATORY").any()
        assert any(e.label.startswith("🏛️ Regulatory Agent Results") for e in ui.expander)

    def test_full_pipeline_and_execute_trade(self, ui):
        load(ui)
        for key in ("market_btn", "strategy_btn", "risk_btn", "regulatory_btn", "supervisor_btn", "signal_btn"):
            click(ui, key)
        sup = ui.session_state["supervisor_analysis"]
        assert sup["decision"] in {"BUY", "SELL", "HOLD"}
        assert any("5/5" in m.value for m in ui.markdown)
        click(ui, "trade_btn")
        assert not ui.error                      # (the success toast is cleared by the app's st.rerun())
        decisions = pd.read_csv("data_storage/trading_decisions.csv")
        assert {"market_analyst", "strategy_agent", "risk_manager", "regulatory_agent", "supervisor"} <= set(decisions["agent_name"])

    def test_symbol_flows_from_ui_to_every_agent(self, ui):
        ui.sidebar.text_input[0].set_value("msft").run()
        assert ui.session_state["symbol"] == "MSFT"
        load(ui)
        for key in ("market_btn", "strategy_btn", "risk_btn", "regulatory_btn", "supervisor_btn", "signal_btn"):
            click(ui, key)
        symbols = {name: sym for name, sym in ui.calls}
        assert set(symbols) == {"run_market_analysis", "run_strategy_analysis", "run_risk_analysis",
                                "run_regulatory_compliance", "run_supervisor_decision", "run_trading_signal_analysis"}
        assert set(symbols.values()) == {"MSFT"}

    def test_changing_symbol_clears_stale_results(self, ui):
        load(ui)
        click(ui, "signal_btn")
        assert ui.session_state["trading_signal_analysis"]
        ui.sidebar.text_input[0].set_value("NVDA").run()
        assert ui.session_state["symbol"] == "NVDA"
        assert ui.session_state["trading_signal_analysis"] is None and ui.session_state["data"] is None


# --------------------------------------------------------------------------- real streamlit server smoke test
def _port_free(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


@pytest.mark.skipif(not _port_free(5055), reason="port 5055 busy")
def test_streamlit_server_smoke():
    env = {k: v for k, v in os.environ.items() if k not in ENV_KEYS}
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app/main.py", "--server.port", "5055",
         "--server.headless", "true", "--browser.gatherUsageStats", "false"],
        cwd=PROJECT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        status = None
        for _ in range(40):
            try:
                status = urllib.request.urlopen("http://127.0.0.1:5055/", timeout=2).status
                health = urllib.request.urlopen("http://127.0.0.1:5055/_stcore/health", timeout=2).read()
                break
            except Exception:
                time.sleep(0.5)
        assert status == 200 and health.strip() == b"ok"
    finally:
        import signal
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)


# --------------------------------------------------------------------------- event-loop regression
class _FakeOpenAIHandler(BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible /chat/completions endpoint that returns schema-shaped
    structured output, so the REAL OpenAIChatModel / OpenAIProvider / HTTP client path runs offline."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    @staticmethod
    def _gen(schema, defs, name=None):
        if "$ref" in schema:
            return _FakeOpenAIHandler._gen(defs[schema["$ref"].split("/")[-1]], defs)
        if "anyOf" in schema:
            opts = [o for o in schema["anyOf"] if o.get("type") != "null"]
            return _FakeOpenAIHandler._gen(opts[0], defs) if opts else None
        if "enum" in schema:
            return schema["enum"][0]
        t = schema.get("type")
        if t == "object":
            props = schema.get("properties", {})
            return {k: _FakeOpenAIHandler._gen(v, defs, k) for k, v in props.items()}
        if t == "array":
            return []
        if t == "string":
            return "AAPL" if name == "symbol" else "ok"
        if t == "integer":
            return 1
        if t == "number":
            return 0.5
        if t == "boolean":
            return True
        return "ok"

    def do_POST(self):
        import json
        n = int(self.headers.get("content-length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        out_tool = None
        for t in body.get("tools") or []:
            f = t.get("function", {})
            if f.get("name", "").startswith("final_result"):
                out_tool = f
        rf = body.get("response_format", {})
        if out_tool:
            sch = out_tool.get("parameters", {})
            args = self._gen(sch, sch.get("$defs", {}))
            msg = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": out_tool["name"], "arguments": json.dumps(args)}}]}
            finish = "tool_calls"
        elif rf.get("type") == "json_schema":
            sch = rf["json_schema"]["schema"]
            msg = {"role": "assistant", "content": json.dumps(self._gen(sch, sch.get("$defs", {})))}
            finish = "stop"
        else:
            msg, finish = {"role": "assistant", "content": "ok"}, "stop"
        data = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "gpt-4o-mini",
                           "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                           "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def fake_openai(monkeypatch):
    import threading
    from http.server import ThreadingHTTPServer
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOpenAIHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    monkeypatch.setenv("OPENAI_API_BASE", f"http://127.0.0.1:{srv.server_address[1]}/v1")
    monkeypatch.setenv("PYDANTIC_AI_NO_BANNER", "1")
    try:
        yield
    finally:
        srv.shutdown()
        srv.server_close()


class TestEventLoopSafety:
    """Regression: one cached PydanticTradingAgentSystem (st.cache_resource) reused by many
    Streamlit reruns, each on its own event loop / worker thread, must never raise
    'RuntimeError: ... is bound to a different event loop'."""

    AGENTS = ["market_analyst", "strategy_agent", "risk_manager", "regulatory_agent",
              "supervisor", "trading_signal_agent"]

    @staticmethod
    def _system():
        s = PydanticTradingAgentSystem()
        assert not isinstance(s.model, str)  # real OpenAI model path, not the lazy string
        return s

    @staticmethod
    def _check(name, fn):
        try:
            r = fn()
        except Exception as e:  # noqa: BLE001
            assert "different event loop" not in str(e), f"{name}: {e!r}"
            raise AssertionError(f"{name}: unexpected {type(e).__name__}: {e}") from e
        assert r.output is not None

    def test_agents_back_to_back_run_sync(self, fake_openai):
        s = self._system()
        for name in self.AGENTS + self.AGENTS[:2]:
            self._check(name, lambda n=name: s.agents[n].run_sync("go", deps=Dependencies(symbol="AAPL")))

    def test_agents_back_to_back_separate_asyncio_run_loops(self, fake_openai):
        import asyncio
        s = self._system()
        loops = []
        for name in self.AGENTS + self.AGENTS[:2]:
            async def call_async(n=name):
                loops.append(asyncio.get_running_loop())
                return await s.agents[n].run("go", deps=Dependencies(symbol="AAPL"))

            def call(n=name):
                return asyncio.run(call_async(n))
            self._check(name, call)
        assert len({id(lp) for lp in loops}) == len(loops)  # every call really had its own loop

    def test_agents_sequential_on_separate_thread_loops(self, fake_openai):
        import threading
        s = self._system()
        errors = []

        def worker(name):
            try:
                self._check(name, lambda: s.agents[name].run_sync("go", deps=Dependencies(symbol="AAPL")))
            except BaseException as e:  # noqa: BLE001
                errors.append(e)

        for name in self.AGENTS + self.AGENTS:
            t = threading.Thread(target=worker, args=(name,))
            t.start()
            t.join()
        assert not errors, errors

    def test_agents_overlapping_across_concurrent_event_loops(self, fake_openai):
        """The case that reproduced the bug: runs on different loops at the same time
        (e.g. two Streamlit sessions / reruns sharing the cached agent system)."""
        import threading
        s = self._system()
        for _ in range(3):
            errors = []

            def worker(name):
                try:
                    self._check(name, lambda: s.agents[name].run_sync("go", deps=Dependencies(symbol="AAPL")))
                except BaseException as e:  # noqa: BLE001
                    errors.append(e)

            threads = [threading.Thread(target=worker, args=(n,)) for n in self.AGENTS * 2]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert not errors, errors

    def test_public_run_methods_back_to_back_and_concurrent(self, fake_openai):
        import threading
        s = self._system()
        df = random_walk_df()
        calls = [
            lambda: s.run_market_analysis("AAPL", df, include_strategy_and_risk=False),
            lambda: s.run_strategy_analysis("AAPL", df),
            lambda: s.run_risk_analysis("AAPL", df),
            lambda: s.run_trading_signal_analysis("AAPL", df),
            lambda: s.run_supervisor_decision("AAPL", {}),
            lambda: s.run_market_analysis("AAPL", df),
        ]
        for c in calls:
            out = c()
            assert "different event loop" not in str(out.get("error", "")), out
            assert "error" not in out, out
        results = []
        threads = [threading.Thread(target=lambda c=c: results.append(c())) for c in calls * 2]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for out in results:
            assert "error" not in out, out
