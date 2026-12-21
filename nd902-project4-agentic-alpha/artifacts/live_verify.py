"""Live verification against the real Vocareum LLM (no secrets printed)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app"))
from config import Config
from tools.pydantic_market_tools import get_stock_data, calculate_fibonacci_levels
from tools.pydantic_storage_tools import get_audit_trail
from agents.pydantic_agents import PydanticTradingAgentSystem
from models.trading_models import TradingDecision

SYM = "AAPL"
print("=== Live verification:", SYM, "===")
print("model:", Config.get_model_name(), "| api key configured:", Config.has_openai_key(),
      "| base url:", Config.get_openai_base_url())

print("\n--- Tool: get_stock_data ---")
sd = get_stock_data(SYM, period="1mo")
print(sd.model_dump_json(indent=2))

print("\n--- Tool: calculate_fibonacci_levels ---")
fib = calculate_fibonacci_levels(SYM, lookback_days=20)
print(fib.model_dump_json(indent=2))

before = len(get_audit_trail(SYM, limit=10000))
system = PydanticTradingAgentSystem()

print("\n--- Option A: Trading Signal Agent (typed TradingDecision) ---")
sig = system.run_trading_signal_analysis(SYM)
d = sig.get("analysis")
if "error" in sig: raise SystemExit("Trading signal error: " + sig["error"])
print("output type:", type(d).__name__, "| signal:", sig["signal"], "| risk:", sig["risk_level"], "| confidence:", sig["confidence"])
print(d.model_dump_json(indent=2))
signals = {"decision": sig["signal"], "confidence": sig["confidence"], "risk_level": sig["risk_level"]}

print("\n--- Regulatory Agent ---")
reg = system.run_regulatory_compliance(SYM, signals)
for k, v in reg.items():
    print(f"{k}: {v.model_dump_json(indent=2) if hasattr(v, 'model_dump_json') else v}")

after = get_audit_trail(SYM, limit=10000)
print("\n--- Audit log ---")
print(f"AAPL audit entries before={before} after={len(after)} (new={len(after)-before})")
for e in after[:5]:
    print(json.dumps(e, default=str))
print("\n=== DONE ===")
