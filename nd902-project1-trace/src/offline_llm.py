# Offline LLM stand-in for development and CI
"""
Offline chat client that mimics the OpenAI `client.chat.completions.create` interface.

PURPOSE: lets the notebooks, tests and demos run end-to-end with NO network access and NO API
cost (for example on a laptop or in a CI job). It applies simple rule-based heuristics to the
prompts produced by RiskAnalystAgent / ComplianceOfficerAgent and returns JSON in exactly the
format the real model is asked to produce.

IT IS NOT A SUBSTITUTE FOR THE REAL MODEL. Results are labelled "OFFLINE SIMULATION" by the
notebooks, and real submissions must be generated with the Vocareum OpenAI key.

Usage:
    from offline_llm import get_llm_client
    client, mode = get_llm_client()          # mode is "live" or "offline"
"""

import json
import os
import re
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

PLACEHOLDER_KEY_MARKERS = ("00000000000000000000", "your_api_key", "your-api-key", "sk-xxxx")


def is_real_api_key(key: Optional[str]) -> bool:
    """True when key looks like a usable key (not empty and not the .env.template placeholder)."""
    if not key:
        return False
    return not any(marker in key.lower() for marker in PLACEHOLDER_KEY_MARKERS)


def get_llm_client(force_offline: Optional[bool] = None) -> Tuple[Any, str]:
    """Return (client, mode) where mode is "live" (Vocareum OpenAI) or "offline" (simulation).

    Live mode is used when OPENAI_API_KEY holds a real key. Set TRACE_OFFLINE=1 (or pass
    force_offline=True) to force the offline simulation.
    """
    try:
        from .foundation_sar import load_environment
    except ImportError:  # flat import path
        from foundation_sar import load_environment
    load_environment()

    if force_offline is None:
        force_offline = os.getenv("TRACE_OFFLINE", "").strip().lower() in ("1", "true", "yes")
    key = os.getenv("OPENAI_API_KEY")
    if force_offline or not is_real_api_key(key):
        return OfflineChatClient(), "offline"

    import openai
    client = openai.OpenAI(base_url=os.getenv("OPENAI_BASE_URL", "https://openai.vocareum.com/v1"), api_key=key)
    return client, "live"


def _num(pattern: str, text: str, default: float = 0.0) -> float:
    """Extract the first number matching pattern (group 1) from text."""
    m = re.search(pattern, text)
    return float(m.group(1).replace(",", "")) if m else default


def _str(pattern: str, text: str, default: str = "") -> str:
    """Extract the first string matching pattern (group 1) from text."""
    m = re.search(pattern, text)
    return m.group(1).strip() if m else default


class OfflineChatClient:
    """Minimal drop-in for openai.OpenAI used by the agents (chat.completions.create only)."""

    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.calls = 0

    # -- OpenAI-compatible entry point -------------------------------------------------
    def _create(self, model: str = "offline", messages=None, **kwargs) -> Any:
        """Return an OpenAI-shaped response (choices[0].message.content + usage)."""
        self.calls += 1
        messages = messages or []
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        user = next((m["content"] for m in messages if m["role"] == "user"), "")
        if "Compliance Officer" in system:
            content = json.dumps(self._compliance_response(user))
        else:
            content = json.dumps(self._risk_response(user))
        prompt_tokens = max(1, (len(system) + len(user)) // 4)
        completion_tokens = max(1, len(content) // 4)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                                  total_tokens=prompt_tokens + completion_tokens),
            model=model,
        )

    # -- heuristics ----------------------------------------------------------------------
    def _risk_response(self, prompt: str) -> Dict[str, Any]:
        """Rule-based Chain-of-Thought style classification of a case prompt."""
        near = int(_num(r"between \$9,000 and \$9,999: (\d+)", prompt))
        cash_n = int(_num(r"Cash transactions: (\d+)", prompt))
        wire_total = _num(r"Wire transactions: \d+ \(\$(-?[\d,\.]+)\)", prompt)
        largest = abs(_num(r"Largest transaction: \$(-?[\d,\.]+)", prompt))
        total = _num(r"Total amount: \$(-?[\d,\.]+)", prompt)
        n_txn = int(_num(r"Total transactions: (\d+)", prompt, 1))
        lowered = prompt.lower()

        if re.search(r"sanction|restricted country|ofac", lowered):
            cls, level, conf = "Sanctions", "Critical", 0.92
            ind = ["counterparty/location linked to sanctioned or restricted party", f"large payment ${largest:,.2f}"]
        elif near >= 3:
            cls, level, conf = "Structuring", ("Critical" if near >= 6 else "High"), min(0.95, 0.78 + 0.03 * near)
            ind = [f"{near} transactions between $9,000 and $9,999", f"{cash_n} cash transactions",
                   "amounts kept just below the $10,000 CTR threshold"]
        elif re.search(r"unknown recipient|urgent|unauthori|identity|stolen", lowered):
            cls, level, conf = "Fraud", "High", 0.82
            ind = ["urgent transfers to unfamiliar counterparties", f"large amounts (${largest:,.2f})"]
        elif largest >= 50000 or wire_total >= 250000:
            cls, level, conf = "Money_Laundering", ("Critical" if wire_total >= 200000 or largest >= 100000 else "High"), 0.86
            ind = [f"large wire activity (${wire_total:,.2f})", f"single transaction of ${largest:,.2f}",
                   "movement of funds large relative to profile"]
        else:
            cls, level, conf = "Other", "Low", 0.85   # confidence that NO typology applies
            ind = ["activity consistent with customer profile", "no threshold avoidance or high-risk counterparties"]

        reasoning = (f"Step 1 reviewed {n_txn} txns totalling ${total:,.2f}. Step 2 found "
                     f"{'; '.join(ind[:2])}. Step 3 maps to {cls}. Step 4 risk {level}. "
                     f"Step 5 classify as {cls} (OFFLINE SIMULATION).")
        return {"classification": cls, "confidence_score": round(conf, 2), "reasoning": reasoning[:500],
                "key_indicators": ind, "risk_level": level}

    def _compliance_response(self, prompt: str) -> Dict[str, Any]:
        """Template-based ReACT-style SAR narrative built from the prompt facts."""
        name = _str(r"- Name: ([^\(\n]+?) \(Customer ID", prompt, "The subject")
        cust = _str(r"Customer ID: ([^\)\n]+)\)", prompt, "")
        period = re.search(r"ACTIVITY PERIOD: (\S+) to (\S+)", prompt)
        start, end = (period.group(1), period.group(2)) if period else ("N/A", "N/A")
        cls = _str(r"- Classification: (\w+)", prompt, "Other")
        total = _str(r"TOTAL AMOUNT: \$([\d,\.\-]+)", prompt, "0")
        n_txn = _str(r"TOTAL TRANSACTIONS: (\d+)", prompt, "0")
        accounts = _str(r"- Accounts: ([^\n]+)", prompt, "")
        first_acct = accounts.split(" (")[0] if accounts else "customer account"
        label = {"Structuring": "structuring to evade Currency Transaction Report requirements under 31 USC 5324",
                 "Money_Laundering": "possible money laundering through large wire transfers inconsistent with the customer profile",
                 "Fraud": "possible fraud involving unauthorized or urgent transfers",
                 "Sanctions": "possible sanctions violations involving restricted parties",
                 "Other": "unusual activity requiring further review"}.get(cls, "suspicious activity")
        narrative = (f"{name} (customer {cust}) conducted {n_txn} transactions totaling ${total} through "
                     f"{first_acct} between {start} and {end}. The financial institution identified a pattern "
                     f"consistent with {label}. Transaction amounts and channels fall near the regulatory "
                     f"threshold or are inconsistent with the customer's stated profile. This suspicious "
                     f"activity is reported under the Bank Secrecy Act for FinCEN review.")
        narrative = " ".join(narrative.split()[:118])
        cites = ["31 CFR 1020.320 (BSA)", "12 CFR 21.11 (SAR Filing)", "FinCEN SAR Instructions"]
        if cls == "Structuring":
            cites.insert(0, "31 USC 5324 (Structuring)")
        return {"narrative": narrative,
                "narrative_reasoning": "REASONING: identified who/what/when/where/why from case facts. "
                                       "ACTION: drafted narrative under 120 words with BSA/AML citations (OFFLINE SIMULATION).",
                "regulatory_citations": cites, "completeness_check": True}
