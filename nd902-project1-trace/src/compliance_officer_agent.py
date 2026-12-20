# Compliance Officer Agent - ReACT Implementation
"""
Compliance Officer Agent Module

This agent turns an approved Risk Analyst finding into a regulatory-compliant SAR narrative
using ReACT (Reasoning + Action) prompting. The narrative is the part of a FinCEN SAR that
explains Who / What / When / Where / Why in at most 120 words.

Key behaviours
- Senior BSA/AML compliance officer persona with explicit REASONING and ACTION phases
- Integrates the Risk Analyst output (classification, indicators, risk level, reasoning)
- Enforces the 120-word limit (one automatic rewrite attempt, then ValueError)
- Guarantees BSA/AML regulatory citations (adds standard ones if the model omits them)
- Validates narrative completeness (subject, activity, timeframe, amounts, indicators)
- Every call (success or failure) is written to the ExplainabilityLogger audit trail
"""

import json
import re
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import openai
from pydantic import ValidationError

# Works both as a package import (tests: src.compliance_officer_agent) and as a flat
# module import (notebooks add src/ to sys.path)
try:
    from .foundation_sar import (CaseData, TransactionData, RiskAnalystOutput, ComplianceOfficerOutput,
                                 ExplainabilityLogger, extract_token_usage, load_environment)
except ImportError:  # pragma: no cover - flat import path
    from foundation_sar import (CaseData, TransactionData, RiskAnalystOutput, ComplianceOfficerOutput,
                                ExplainabilityLogger, extract_token_usage, load_environment)

# Load environment variables (OPENAI_API_KEY) from starter/.env or the parent .env
load_environment()

WORD_LIMIT = 120
DEFAULT_CITATIONS = [
    "31 CFR 1020.320 (BSA)",
    "12 CFR 21.11 (SAR Filing)",
    "FinCEN SAR Instructions",
]
REGULATORY_TERMS = [
    "suspicious activity", "bank secrecy act", "bsa", "aml", "financial institution",
    "regulatory", "money laundering", "structuring", "fincen", "threshold",
]


class ComplianceOfficerAgent:
    """Compliance Officer agent using the ReACT (Reasoning + Action) framework.

    Attributes:
        client: OpenAI-compatible client.
        logger: ExplainabilityLogger receiving one audit entry per narrative.
        model: Chat model name.
        temperature / max_tokens: 0.2 / 800 - low temperature for consistent regulatory language.
        word_limit: Maximum narrative length in words (120).
    """

    def __init__(self, openai_client, explainability_logger, model="gpt-4"):
        """Initialize the Compliance Officer Agent.

        Args:
            openai_client: OpenAI client instance
            explainability_logger: Logger for audit trails
            model: OpenAI model to use
        """
        self.client = openai_client
        self.logger = explainability_logger
        self.model = model
        self.temperature: float = 0.2
        self.max_tokens: int = 800
        self.word_limit: int = WORD_LIMIT
        self.max_api_retries: int = 2
        self.retry_backoff_seconds: float = 1.0
        self.max_word_limit_rewrites: int = 1     # extra API call allowed when narrative is too long

        # Usage counters used by the efficiency metrics in notebook 03
        self.api_calls: int = 0
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_latency_ms: float = 0.0

        self.system_prompt = """You are a senior BSA/AML Compliance Officer with 15+ years of experience
filing Suspicious Activity Reports (SARs) with FinCEN. Use the ReACT framework: separate your REASONING
from your ACTION.

REASONING PHASE (think before writing):
- Review the case facts and the Risk Analyst findings (classification, indicators, risk level).
- Identify WHO (subject), WHAT (activity, amounts), WHEN (timeframe), WHERE (accounts, branches,
  channels, counterparties) and WHY the activity is suspicious (regulatory red flags).
- Decide which BSA/AML regulations apply and which facts are essential within the word budget.

ACTION PHASE (then act):
- Write the SAR narrative: factual, objective, professional, third person, no speculation about guilt.
- Cover Who / What / When / Where / Why, with specific amounts, dates and account references.
- Use regulatory terminology: suspicious activity, financial institution, Bank Secrecy Act,
  regulatory threshold, and the relevant typology (structuring, money laundering, ...).
- Count your words. The narrative MUST be 120 words or less (hard word limit) - revise until it is.
- Attach the relevant regulatory citations, for example "31 CFR 1020.320 (BSA)",
  "12 CFR 21.11 (SAR Filing)", "31 USC 5324 (Structuring)", "FinCEN SAR Instructions".
- Verify completeness: subject, activity, timeframe, amounts and suspicion indicators are present.

OUTPUT FORMAT - respond with ONLY a valid JSON object (no text before or after it):
{
    "narrative": "SAR narrative of at most 120 words",
    "narrative_reasoning": "Brief explanation of how the narrative was constructed (max 500 characters)",
    "regulatory_citations": ["31 CFR 1020.320 (BSA)", "FinCEN SAR Instructions"],
    "completeness_check": true
}

Use only facts supplied in the case data and risk analysis; never invent amounts, dates or names."""

    # ------------------------------------------------------------------ generation

    def generate_compliance_narrative(self, case_data: CaseData,
                                      risk_analysis: RiskAnalystOutput) -> 'ComplianceOfficerOutput':
        """Generate a regulatory-compliant SAR narrative using the ReACT framework.

        Args:
            case_data: Unified case (customer, accounts, transactions).
            risk_analysis: Risk Analyst output for the same case (already human-approved).

        Returns:
            Validated ComplianceOfficerOutput with a narrative of 120 words or less.

        Raises:
            ValueError: "Failed to parse Compliance Officer JSON output" for bad JSON, or
                "... exceeds 120 word limit" if the narrative stays too long after one rewrite.
            Exception: API errors after retries are logged and re-raised.
        """
        start = time.perf_counter()
        case_id = getattr(case_data, "case_id", "UNKNOWN")

        if not isinstance(case_data, CaseData) or not isinstance(risk_analysis, RiskAnalystOutput):
            msg = "case_data must be a CaseData and risk_analysis a RiskAnalystOutput"
            self._log(case_id, {"error": "invalid input"}, {}, f"Invalid input: {msg}", start, False, msg)
            raise ValueError(msg)

        input_summary = {
            "customer_id": case_data.customer.customer_id,
            "transactions": len(case_data.transactions),
            "classification": risk_analysis.classification,
            "risk_level": risk_analysis.risk_level,
        }
        base_prompt = self._build_user_prompt(case_data, risk_analysis)
        user_prompt = base_prompt
        total_prompt_tokens = total_completion_tokens = 0
        rewrites = 0

        while True:
            # 1) API call
            try:
                response = self._call_llm(user_prompt)
                content = response.choices[0].message.content
            except Exception as e:
                self._log(case_id, input_summary, {}, f"API call failed: {type(e).__name__}",
                          start, False, str(e))
                raise
            p_tok, c_tok = extract_token_usage(response)
            total_prompt_tokens += p_tok
            total_completion_tokens += c_tok
            usage = {"model": self.model, "prompt_tokens": total_prompt_tokens,
                     "completion_tokens": total_completion_tokens, "rewrites": rewrites}

            # 2) Parse JSON
            try:
                raw = json.loads(self._extract_json_from_response(content))
                if not isinstance(raw, dict):
                    raise ValueError("JSON root must be an object")
            except (ValueError, TypeError) as e:
                self._log(case_id, input_summary, {"raw_response": str(content)[:300]},
                          f"JSON parsing failed: {e}", start, False, str(e), usage)
                raise ValueError(f"Failed to parse Compliance Officer JSON output: {e}")

            # 3) Enforce the word limit (one rewrite attempt, then fail loudly)
            narrative = str(raw.get("narrative", ""))
            word_count = len(narrative.split())
            if word_count > self.word_limit:
                if rewrites < self.max_word_limit_rewrites:
                    rewrites += 1
                    user_prompt = (base_prompt + f"\n\nREVISION REQUIRED: your previous narrative had "
                                   f"{word_count} words. Rewrite it in {self.word_limit - 10} words or fewer "
                                   f"while keeping Who/What/When/Where/Why and key amounts.")
                    continue
                msg = f"Narrative exceeds {self.word_limit} word limit ({word_count} words)"
                self._log(case_id, input_summary, {"word_count": word_count},
                          f"Word limit violated: {msg}", start, False, msg, usage)
                raise ValueError(msg)
            break

        # 4) Validate schema (citations are guaranteed, reasoning truncated to its limit)
        citations = raw.get("regulatory_citations") or []
        if isinstance(citations, str):
            citations = [citations]
        citations = [str(c) for c in citations] or list(DEFAULT_CITATIONS)
        reasoning = str(raw.get("narrative_reasoning", ""))
        if len(reasoning) > 500:
            reasoning = reasoning[:497] + "..."
        try:
            result = ComplianceOfficerOutput(
                narrative=narrative,
                narrative_reasoning=reasoning,
                regulatory_citations=citations,
                completeness_check=bool(raw.get("completeness_check", False)),
            )
        except (ValidationError, TypeError) as e:
            self._log(case_id, input_summary, {"raw_response": str(content)[:300]},
                      f"Schema validation failed: {e}", start, False, str(e), usage)
            raise ValueError(f"Compliance Officer output failed schema validation: {e}")

        # 5) Compliance validation is recorded in the audit trail
        validation = self._validate_narrative_compliance(result.narrative)
        self._log(case_id, input_summary,
                  {"word_count": validation["word_count"], "citations": result.regulatory_citations,
                   "completeness_check": result.completeness_check, "validation_issues": validation["issues"]},
                  result.narrative_reasoning, start, True, None, usage)
        return result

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
        """Write one audit entry for a generate_compliance_narrative call."""
        self.logger.log_agent_action(
            agent_type="ComplianceOfficer",
            action="generate_narrative",
            case_id=case_id,
            input_data=input_data,
            output_data=output_data,
            reasoning=reasoning,
            execution_time_ms=(time.perf_counter() - start) * 1000,
            success=success,
            error_message=error,
            **({"metadata": usage} if usage else {}),
        )

    def _build_user_prompt(self, case_data: CaseData, risk_analysis: RiskAnalystOutput) -> str:
        """Create the ReACT user prompt from case facts and Risk Analyst findings."""
        c = case_data.customer
        txns = case_data.transactions
        dates = sorted(t.transaction_date for t in txns)
        income = f"${c.annual_income:,}" if c.annual_income is not None else "Unknown"
        return f"""Generate a SAR narrative for this case using ReACT: first REASONING, then ACTION.

CASE ID: {case_data.case_id}

SUBJECT:
- Name: {c.name} (Customer ID: {c.customer_id})
- Customer since: {c.customer_since} | Occupation: {c.occupation or 'Unknown'} | Annual income: {income}
- Bank risk rating: {c.risk_rating}
- Accounts: {', '.join(f'{a.account_id} ({a.account_type}, {a.status})' for a in case_data.accounts) or 'N/A'}

ACTIVITY PERIOD: {dates[0]} to {dates[-1]}
TOTAL TRANSACTIONS: {len(txns)} | TOTAL AMOUNT: ${sum(t.amount for t in txns):,.2f}

TRANSACTIONS:
{self._format_transactions_for_compliance(txns)}

RISK ANALYST FINDINGS:
{self._format_risk_analysis_for_prompt(risk_analysis)}

REQUIREMENTS: Narrative of 120 words or less covering Who, What, When, Where, Why; cite BSA/AML
regulations; factual and objective. Respond with ONLY the JSON object described in your instructions."""

    def _format_transactions_for_compliance(self, transactions: List[TransactionData], max_items: int = 15) -> str:
        """Format transactions compactly: '1. 2025-01-01: $9,900.00 Cash_Deposit at <location> via <method>'.

        Only the largest max_items transactions are listed (chronologically) to bound prompt size.
        """
        selected = sorted(transactions, key=lambda t: t.transaction_date)
        note = ""
        if len(selected) > max_items:
            largest = sorted(selected, key=lambda t: abs(t.amount), reverse=True)[:max_items]
            selected = sorted(largest, key=lambda t: t.transaction_date)
            note = f"\n(Showing the {max_items} largest of {len(transactions)} transactions)"
        lines = []
        for i, t in enumerate(selected, 1):
            line = f"{i}. {t.transaction_date}: ${t.amount:,.2f} {t.transaction_type}"
            if t.location:
                line += f" at {t.location}"
            line += f" via {t.method}"
            if t.counterparty:
                line += f" (counterparty: {t.counterparty})"
            lines.append(line)
        return "\n".join(lines) + note

    def _extract_json_from_response(self, response_content: str) -> str:
        """Extract the JSON object from an LLM response (code block, prose-embedded or plain).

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

    def _format_risk_analysis_for_prompt(self, risk_analysis: RiskAnalystOutput) -> str:
        """Format Risk Analyst findings for the compliance prompt."""
        indicators = "\n".join(f"  - {i}" for i in risk_analysis.key_indicators) or "  - (none listed)"
        return (f"- Classification: {risk_analysis.classification}\n"
                f"- Confidence: {risk_analysis.confidence_score:.0%}\n"
                f"- Risk level: {risk_analysis.risk_level}\n"
                f"- Key indicators:\n{indicators}\n"
                f"- Analyst reasoning: {risk_analysis.reasoning}")

    def _validate_narrative_compliance(self, narrative: str) -> Dict[str, Any]:
        """Check a narrative against the regulatory content requirements.

        Checks: word count (<=120), subject identified, amounts present, timeframe present,
        suspicion indicators / regulatory terminology present.

        Returns:
            Dict with word_count, within_word_limit, has_subject, has_amounts, has_timeframe,
            terminology_found, issues (list of strings) and is_compliant (bool).
        """
        text = narrative or ""
        lowered = text.lower()
        word_count = len(text.split())
        terms = [t for t in REGULATORY_TERMS if t in lowered]
        has_subject = bool(re.search(r"\b(customer|subject|account holder|[A-Z][a-z]+ [A-Z][a-z]+)\b", text))
        has_amounts = bool(re.search(r"\$\s?\d", text))
        has_timeframe = bool(re.search(r"\d{4}-\d{2}-\d{2}|\b(19|20)\d{2}\b|january|february|march|april|may|june|"
                                       r"july|august|september|october|november|december|days?|weeks?|months?|"
                                       r"between|period", lowered))
        issues: List[str] = []
        if word_count > self.word_limit:
            issues.append(f"exceeds {self.word_limit} word limit ({word_count} words)")
        if not text.strip():
            issues.append("narrative is empty")
        if not has_subject:
            issues.append("subject not identified")
        if not has_amounts:
            issues.append("no transaction amounts")
        if not has_timeframe:
            issues.append("no timeframe")
        if not terms:
            issues.append("missing regulatory terminology")
        return {
            "word_count": word_count,
            "within_word_limit": word_count <= self.word_limit,
            "has_subject": has_subject,
            "has_amounts": has_amounts,
            "has_timeframe": has_timeframe,
            "terminology_found": terms,
            "issues": issues,
            "is_compliant": not issues,
        }


# ===== REACT PROMPTING HELPERS =====

def create_react_framework() -> Dict[str, Any]:
    """Describe the ReACT structure (Reasoning phase, Action phase) and narrative rules."""
    return {
        "reasoning_phase": [
            "Review case facts and Risk Analyst findings",
            "Identify Who / What / When / Where / Why",
            "Choose applicable BSA/AML regulations",
        ],
        "action_phase": [
            "Draft the narrative (<=120 words)",
            "Add regulatory citations",
            "Verify completeness and objectivity",
        ],
        "narrative_requirements": {
            "word_limit": WORD_LIMIT,
            "required_elements": [
                "Customer identification",
                "Suspicious activity description",
                "Transaction amounts and dates",
                "Why activity is suspicious",
            ],
            "terminology": [
                "Suspicious activity", "Regulatory threshold", "Financial institution",
                "Money laundering", "Bank Secrecy Act",
            ],
            "citations": list(DEFAULT_CITATIONS),
        },
    }


# ===== TESTING UTILITIES =====

def test_narrative_generation() -> None:
    """Smoke-test narrative generation offline with a mocked OpenAI client (no API cost)."""
    from unittest.mock import Mock
    try:
        from .foundation_sar import CustomerData
    except ImportError:  # pragma: no cover
        from foundation_sar import CustomerData

    client = Mock()
    client.chat.completions.create.return_value.choices = [Mock()]
    client.chat.completions.create.return_value.choices[0].message.content = json.dumps({
        "narrative": "Customer Sample made a $9,900 cash deposit on 2025-01-01, just below the $10,000 "
                     "regulatory threshold, consistent with structuring under the Bank Secrecy Act.",
        "narrative_reasoning": "Who/what/when/why distilled", "regulatory_citations": ["31 CFR 1020.320 (BSA)"],
        "completeness_check": True})
    agent = ComplianceOfficerAgent(client, ExplainabilityLogger("sample_compliance_test.jsonl"))
    case = CaseData(
        case_id="SAMPLE", customer=CustomerData(
            customer_id="C1", name="Sample", date_of_birth="1980-01-01", ssn_last_4="1234",
            address="1 Main St", customer_since="2020-01-01", risk_rating="Low"),
        accounts=[], transactions=[TransactionData(
            transaction_id="T1", account_id="A1", transaction_date="2025-01-01",
            transaction_type="Cash_Deposit", amount=9900.0, description="Cash", method="Cash")],
        case_created_at=datetime.now().isoformat(), data_sources={"test": "sample"})
    risk = RiskAnalystOutput(classification="Structuring", confidence_score=0.9, reasoning="Sample",
                             key_indicators=["below threshold"], risk_level="High")
    result = agent.generate_compliance_narrative(case, risk)
    print("🧪 Sample narrative words:", len(result.narrative.split()), "| citations:", result.regulatory_citations)
    import os
    os.remove("sample_compliance_test.jsonl")


def validate_word_count(text: str, max_words: int = WORD_LIMIT) -> bool:
    """Return True when text has at most max_words words."""
    return len(text.split()) <= max_words


if __name__ == "__main__":
    print("✅ Compliance Officer Agent Module")
    print("ReACT prompting for regulatory narrative generation")
    test_narrative_generation()
