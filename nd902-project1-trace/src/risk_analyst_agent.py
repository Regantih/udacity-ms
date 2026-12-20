# Risk Analyst Agent - Chain-of-Thought Implementation
"""
Risk Analyst Agent Module

This agent performs suspicious activity classification using Chain-of-Thought (CoT)
reasoning. It analyses a unified CaseData object (customer profile, accounts and
transactions), walks through a fixed five-step reasoning framework and returns a
validated RiskAnalystOutput (classification, confidence, risk level, indicators,
reasoning).

Key behaviours
- Financial-crime analyst persona and an explicit 5-step CoT framework in the prompt
- All five typologies supported: Structuring, Sanctions, Fraud, Money_Laundering, Other
- Robust output handling: JSON extraction from code blocks / prose, value normalisation
  (e.g. "Money Laundering" -> "Money_Laundering", 85 -> 0.85), Pydantic validation
- Every call (success or failure) is written to the ExplainabilityLogger audit trail
- Retries transient API failures; analyze_case_with_fallback() degrades gracefully
- Tracks API calls / tokens / latency so notebook 03 can report cost metrics
"""

import json
import re
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import openai
from pydantic import ValidationError

# Works both as a package import (tests: src.risk_analyst_agent) and as a flat
# module import (notebooks add src/ to sys.path)
try:
    from .foundation_sar import (CaseData, AccountData, TransactionData, RiskAnalystOutput,
                                 ExplainabilityLogger, extract_token_usage, load_environment)
except ImportError:  # pragma: no cover - flat import path
    from foundation_sar import (CaseData, AccountData, TransactionData, RiskAnalystOutput,
                                ExplainabilityLogger, extract_token_usage, load_environment)

# Load environment variables (OPENAI_API_KEY) from starter/.env or the parent .env
load_environment()

VALID_CLASSIFICATIONS = ("Structuring", "Sanctions", "Fraud", "Money_Laundering", "Other")
VALID_RISK_LEVELS = ("Low", "Medium", "High", "Critical")


class RiskAnalystAgent:
    """Risk Analyst agent using Chain-of-Thought reasoning.

    Attributes:
        client: OpenAI-compatible client (Vocareum routing in Udacity).
        logger: ExplainabilityLogger receiving one audit entry per analysis.
        model: Chat model name.
        temperature / max_tokens: Generation settings (0.3 / 1000 - analytical but stable).
        system_prompt: Chain-of-Thought persona + framework + JSON contract.
    """

    def __init__(self, openai_client, explainability_logger, model="gpt-4"):
        """Initialize the Risk Analyst Agent.

        Args:
            openai_client: OpenAI client instance
            explainability_logger: Logger for audit trails
            model: OpenAI model to use
        """
        self.client = openai_client
        self.logger = explainability_logger
        self.model = model
        self.temperature: float = 0.3
        self.max_tokens: int = 1000
        self.max_api_retries: int = 2          # extra attempts for transient API errors
        self.retry_backoff_seconds: float = 1.0
        self.max_transactions_in_prompt: int = 50

        # Usage counters used by the efficiency metrics in notebook 03
        self.api_calls: int = 0
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_latency_ms: float = 0.0

        self.system_prompt = """You are a senior Financial Crime Risk Analyst at a US bank with 15+ years of
BSA/AML experience. You review customer cases for suspicious activity and decide whether a Suspicious
Activity Report (SAR) should be considered. Use Chain-of-Thought: reason step-by-step, in order, before
you decide.

ANALYSIS FRAMEWORK (think step-by-step):
1. Data Review - What do the customer profile, accounts and transactions actually show? Note totals,
   counts, date range, channels and counterparties.
2. Pattern Recognition - Which patterns are unusual for this customer (amounts just below $10,000,
   rapid in/out movement, round amounts, high-risk counterparties, activity inconsistent with income
   or occupation, sudden spikes, dormant-account activation)?
3. Regulatory Mapping - Map the patterns to BSA/AML typologies (31 USC 5324 structuring, OFAC
   sanctions, fraud, money laundering placement/layering/integration).
4. Risk Quantification - Rate severity (Low, Medium, High, Critical) and your confidence (0.0-1.0).
5. Classification Decision - Choose the single best-fitting category.

CLASSIFICATION CATEGORIES (use exactly one):
- Structuring: transactions deliberately kept below reporting thresholds (e.g. repeated cash amounts
  between $9,000 and $9,999) to avoid a Currency Transaction Report.
- Sanctions: possible dealings with sanctioned persons, entities or jurisdictions (OFAC concerns).
- Fraud: fraudulent or unauthorised transactions, identity-related crime, account takeover.
- Money_Laundering: layering / obscuring the source of funds - rapid movement, large wires,
  pass-through accounts, funds inconsistent with the customer's profile.
- Other: suspicious patterns that fit none of the above, or no meaningful suspicion (use risk_level
  Low and a low confidence_score for normal activity).

RISK LEVELS: Low (normal activity), Medium (anomalies worth monitoring), High (probable suspicious
activity), Critical (clear, severe suspicious activity needing immediate escalation).

OUTPUT FORMAT - respond with ONLY a valid JSON object (no text before or after it):
{
    "classification": "Structuring|Sanctions|Fraud|Money_Laundering|Other",
    "confidence_score": 0.0-1.0,
    "reasoning": "Concise step-by-step reasoning (Step 1 ... Step 5), maximum 500 characters",
    "key_indicators": ["indicator 1", "indicator 2"],
    "risk_level": "Low|Medium|High|Critical"
}

Be objective, cite concrete amounts and dates in key_indicators, and never invent facts that are not
in the case data."""

    # ------------------------------------------------------------------ analysis

    def analyze_case(self, case_data: CaseData) -> 'RiskAnalystOutput':
        """Perform risk analysis on a case using Chain-of-Thought reasoning.

        Args:
            case_data: Unified CaseData for one customer.

        Returns:
            Validated RiskAnalystOutput.

        Raises:
            ValueError: invalid input, unparseable JSON ("Failed to parse Risk Analyst JSON output")
                or output that fails schema validation. Failures are always logged first.
            Exception: API errors after retries are logged and re-raised.
        """
        start = time.perf_counter()
        case_id = getattr(case_data, "case_id", "UNKNOWN")

        if not isinstance(case_data, CaseData):
            self._log(case_id, {"error": "invalid input"}, {}, "Invalid input: expected CaseData",
                      start, False, "case_data must be a CaseData instance")
            raise ValueError("case_data must be a CaseData instance")

        input_summary = {
            "customer_id": case_data.customer.customer_id,
            "accounts": len(case_data.accounts),
            "transactions": len(case_data.transactions),
            "total_amount": round(sum(t.amount for t in case_data.transactions), 2),
        }
        user_prompt = self._format_case_for_prompt(case_data)

        # 1) API call (with retries for transient failures)
        try:
            response = self._call_llm(user_prompt)
            content = response.choices[0].message.content
        except Exception as e:
            self._log(case_id, input_summary, {}, f"API call failed: {type(e).__name__}",
                      start, False, str(e))
            raise

        prompt_tokens, completion_tokens = extract_token_usage(response)
        usage = {"model": self.model, "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}

        # 2) Parse + validate JSON
        try:
            json_text = self._extract_json_from_response(content)
            raw = json.loads(json_text)
            if not isinstance(raw, dict):
                raise ValueError("JSON root must be an object")
        except (ValueError, TypeError) as e:  # JSONDecodeError is a ValueError
            self._log(case_id, input_summary, {"raw_response": str(content)[:300]},
                      f"JSON parsing failed: {e}", start, False, str(e), usage)
            raise ValueError(f"Failed to parse Risk Analyst JSON output: {e}")

        try:
            result = RiskAnalystOutput(**self._normalize_output(raw))
        except (ValidationError, TypeError) as e:
            self._log(case_id, input_summary, {"raw_response": str(content)[:300]},
                      f"Schema validation failed: {e}", start, False, str(e), usage)
            raise ValueError(f"Risk Analyst output failed schema validation: {e}")

        # 3) Audit log (success)
        self._log(case_id, input_summary, result.model_dump(), result.reasoning, start, True, None, usage)
        return result

    def analyze_case_with_fallback(self, case_data: CaseData) -> 'RiskAnalystOutput':
        """Like analyze_case, but degrades gracefully instead of raising.

        When the API or parsing fails, a conservative Medium-risk "Other" result is
        returned that tells the human reviewer manual review is required. The underlying
        failure has already been written to the audit log by analyze_case.
        """
        try:
            return self.analyze_case(case_data)
        except Exception as e:
            return RiskAnalystOutput(
                classification="Other",
                confidence_score=0.0,
                reasoning=f"Automated analysis unavailable ({type(e).__name__}); manual review required."[:500],
                key_indicators=["automated_analysis_failed", "manual_review_required"],
                risk_level="Medium",
            )

    # ------------------------------------------------------------------ helpers

    def _call_llm(self, user_prompt: str):
        """Call the chat API, retrying transient errors (rate limit / connection / timeout)."""
        transient = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError)
        attempt = 0
        while True:
            try:
                call_start = time.perf_counter()
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                self.api_calls += 1
                self.total_latency_ms += (time.perf_counter() - call_start) * 1000
                prompt_tokens, completion_tokens = extract_token_usage(response)
                self.total_prompt_tokens += prompt_tokens
                self.total_completion_tokens += completion_tokens
                return response
            except transient:
                attempt += 1
                if attempt > self.max_api_retries:
                    raise
                time.sleep(self.retry_backoff_seconds * attempt)

    def _log(self, case_id: str, input_data: Dict, output_data: Dict, reasoning: str,
             start: float, success: bool, error: Optional[str],
             usage: Optional[Dict[str, Any]] = None) -> None:
        """Write one audit entry for an analyze_case call."""
        self.logger.log_agent_action(
            agent_type="RiskAnalyst",
            action="analyze_case",
            case_id=case_id,
            input_data=input_data,
            output_data=output_data,
            reasoning=reasoning,
            execution_time_ms=(time.perf_counter() - start) * 1000,
            success=success,
            error_message=error,
            **({"metadata": usage} if usage else {}),
        )

    @staticmethod
    def _normalize_output(raw: Dict[str, Any]) -> Dict[str, Any]:
        """Coerce common LLM formatting variations into the RiskAnalystOutput schema."""
        out = dict(raw)

        cls = str(out.get("classification", "")).strip().replace(" ", "_").replace("-", "_")
        for valid in VALID_CLASSIFICATIONS:           # case-insensitive match
            if cls.lower() == valid.lower():
                cls = valid
        out["classification"] = cls

        out["risk_level"] = str(out.get("risk_level", "")).strip().capitalize()

        score = out.get("confidence_score")
        try:
            score = float(score)
            if 1.0 < score <= 100.0:                  # 85 -> 0.85
                score = score / 100.0
        except (TypeError, ValueError):
            pass
        out["confidence_score"] = score

        reasoning = out.get("reasoning", "")
        if not isinstance(reasoning, str):
            reasoning = json.dumps(reasoning)
        out["reasoning"] = reasoning if len(reasoning) <= 500 else reasoning[:497] + "..."

        indicators = out.get("key_indicators", [])
        if isinstance(indicators, str):
            indicators = [indicators]
        out["key_indicators"] = [str(i) for i in indicators] if isinstance(indicators, list) else indicators
        return {k: out[k] for k in ("classification", "confidence_score", "reasoning",
                                    "key_indicators", "risk_level") if k in out}

    def _extract_json_from_response(self, response_content: str) -> str:
        """Extract the JSON object from an LLM response.

        Handles ```json code blocks, bare code blocks, JSON embedded in prose and plain JSON.

        Raises:
            ValueError: "No JSON content found ..." for empty / JSON-less responses.
        """
        if not response_content or not str(response_content).strip():
            raise ValueError("No JSON content found in empty response")
        text = str(response_content).strip()

        block = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
        if block:
            return block.group(1).strip()

        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return text[start:end + 1]
        raise ValueError("No JSON content found in response")

    def _format_case_for_prompt(self, case_data: CaseData) -> str:
        """Build the user prompt: profile, accounts, summary statistics and transactions."""
        c = case_data.customer
        txns = case_data.transactions
        amounts = [t.amount for t in txns]
        dates = sorted(t.transaction_date for t in txns)
        near_threshold = [t for t in txns if 9000 <= abs(t.amount) < 10000]
        cash = [t for t in txns if "cash" in t.transaction_type.lower() or t.method.lower() == "cash"]
        wires = [t for t in txns if "wire" in t.transaction_type.lower() or t.method.lower() == "wire"]
        income = f"${c.annual_income:,}" if c.annual_income is not None else "Unknown"

        return f"""Analyze the following case for suspicious activity. Think step-by-step using the framework.

CASE ID: {case_data.case_id}

CUSTOMER PROFILE:
- Customer ID: {c.customer_id}
- Name: {c.name}
- Customer since: {c.customer_since}
- Bank risk rating: {c.risk_rating}
- Occupation: {c.occupation or 'Unknown'}
- Annual income: {income}

ACCOUNTS ({len(case_data.accounts)}):
{self._format_accounts(case_data.accounts)}

TRANSACTION SUMMARY:
- Total transactions: {len(txns)}
- Date range: {dates[0]} to {dates[-1]}
- Total amount: ${sum(amounts):,.2f}
- Average amount: ${sum(amounts) / len(amounts):,.2f}
- Largest transaction: ${max(amounts, key=abs):,.2f}
- Transactions between $9,000 and $9,999: {len(near_threshold)}
- Cash transactions: {len(cash)} (${sum(t.amount for t in cash):,.2f})
- Wire transactions: {len(wires)} (${sum(t.amount for t in wires):,.2f})

TRANSACTIONS:
{self._format_transactions(txns)}

Respond with ONLY the JSON object described in your instructions."""

    def _format_accounts(self, accounts: List[AccountData]) -> str:
        """Format accounts as one readable line each."""
        if not accounts:
            return "No account information available"
        return "\n".join(
            f"- {a.account_id} ({a.account_type}): Balance ${a.current_balance:,.2f}, "
            f"Avg monthly balance ${a.average_monthly_balance:,.2f}, Status: {a.status}, Opened: {a.opening_date}"
            for a in accounts)

    def _format_transactions(self, transactions: List[TransactionData]) -> str:
        """Format transactions as a numbered list (capped to keep prompts / cost bounded).

        If there are more than max_transactions_in_prompt, the largest-by-amount are kept
        (re-sorted chronologically) and a note explains the selection.
        """
        total = len(transactions)
        selected = sorted(transactions, key=lambda t: t.transaction_date)
        note = ""
        if total > self.max_transactions_in_prompt:
            largest = sorted(selected, key=lambda t: abs(t.amount), reverse=True)[:self.max_transactions_in_prompt]
            selected = sorted(largest, key=lambda t: t.transaction_date)
            note = (f"\n(Showing the {len(selected)} largest of {total} transactions, "
                    f"in chronological order)")
        lines = []
        for i, t in enumerate(selected, 1):
            line = f"{i}. {t.transaction_date}: {t.transaction_type} ${t.amount:,.2f} - {t.description}"
            if t.counterparty:
                line += f" | Counterparty: {t.counterparty}"
            if t.location:
                line += f" | Location: {t.location}"
            line += f" | Method: {t.method}"
            lines.append(line)
        return "\n".join(lines) + note


# ===== PROMPT ENGINEERING HELPERS =====

def create_chain_of_thought_framework() -> Dict[str, str]:
    """Return the five Chain-of-Thought steps used by the Risk Analyst prompt."""
    return {
        "step_1": "Data Review - Examine all available information",
        "step_2": "Pattern Recognition - Identify suspicious indicators",
        "step_3": "Regulatory Mapping - Connect to known typologies",
        "step_4": "Risk Quantification - Assess severity level",
        "step_5": "Classification Decision - Determine final category",
    }


def get_classification_categories() -> Dict[str, str]:
    """Standard SAR classification categories with short definitions."""
    return {
        "Structuring": "Transactions designed to avoid reporting thresholds",
        "Sanctions": "Potential sanctions violations or prohibited parties",
        "Fraud": "Fraudulent transactions or identity-related crimes",
        "Money_Laundering": "Complex schemes to obscure illicit fund sources",
        "Other": "Suspicious patterns not fitting standard categories",
    }


# ===== TESTING UTILITIES =====

def test_agent_with_sample_case() -> None:
    """Smoke-test the agent offline with a mocked OpenAI client (no API cost)."""
    import os
    from unittest.mock import Mock
    try:
        from .foundation_sar import CustomerData
    except ImportError:  # pragma: no cover
        from foundation_sar import CustomerData

    client = Mock()
    client.chat.completions.create.return_value.choices = [Mock()]
    client.chat.completions.create.return_value.choices[0].message.content = json.dumps({
        "classification": "Structuring", "confidence_score": 0.9,
        "reasoning": "Step 1-5: repeated $9,900 cash deposits", "key_indicators": ["just-below-threshold deposits"],
        "risk_level": "High"})
    agent = RiskAnalystAgent(client, ExplainabilityLogger("sample_risk_test.jsonl"))
    case = CaseData(
        case_id="SAMPLE", customer=CustomerData(
            customer_id="C1", name="Sample", date_of_birth="1980-01-01", ssn_last_4="1234",
            address="1 Main St", customer_since="2020-01-01", risk_rating="Low"),
        accounts=[], transactions=[TransactionData(
            transaction_id="T1", account_id="A1", transaction_date="2025-01-01",
            transaction_type="Cash_Deposit", amount=9900.0, description="Cash", method="Cash")],
        case_created_at=datetime.now().isoformat(), data_sources={"test": "sample"})
    result = agent.analyze_case(case)
    print("🧪 Sample analysis:", result.classification, result.risk_level, result.confidence_score)
    os.remove("sample_risk_test.jsonl")


if __name__ == "__main__":
    print("🔍 Risk Analyst Agent Module")
    print("Chain-of-Thought reasoning for suspicious activity classification")
    test_agent_with_sample_case()
