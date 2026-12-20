# Foundation SAR - Core Data Schemas and Utilities
"""
Foundation module for the TRACE (Transactional Risk Analysis & Compliance Engine)
Suspicious Activity Report (SAR) processing system.

This module contains the building blocks every other component depends on:

1. Pydantic data schemas (validated representations of the raw CSV data)
   - CustomerData, AccountData, TransactionData: one model per CSV file
   - CaseData: unified case = customer + accounts + transactions + metadata
   - RiskAnalystOutput: structured output of the Chain-of-Thought agent
   - ComplianceOfficerOutput: structured output of the ReACT agent

2. Utility classes
   - ExplainabilityLogger: JSONL audit trail for every agent / human action
   - DataLoader: turns fragmented CSV records into a unified CaseData object

3. Helper functions
   - load_csv_data / dataframe_to_records: CSV loading and NaN clean-up
   - load_environment: loads .env from starter/ (and its parent) without
     hard-coding any API key
   - extract_token_usage / estimate_cost_usd: token and cost bookkeeping used by
     the efficiency metrics in notebook 03
"""

import json
import math
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator

# ===== ENVIRONMENT HELPERS =====

# starter/ directory (parent of this src/ folder)
STARTER_DIR = Path(__file__).resolve().parent.parent


def load_environment() -> List[str]:
    """Load environment variables from `.env` files without hard-coding secrets.

    Search order (first value wins, existing OS variables are never overridden):
      1. <starter>/.env          (project/starter/.env)
      2. <starter>/../.env       (project/.env, the parent folder)
      3. any .env discovered from the current working directory upwards

    Returns:
        List of .env file paths that were found and loaded.
    """
    try:
        from dotenv import find_dotenv, load_dotenv
    except ImportError:  # python-dotenv is optional at import time
        return []

    loaded: List[str] = []
    candidates = [STARTER_DIR / ".env", STARTER_DIR.parent / ".env"]
    cwd_env = find_dotenv(usecwd=True)
    if cwd_env:
        candidates.append(Path(cwd_env))

    seen = set()
    for path in candidates:
        resolved = str(path.resolve())
        if resolved in seen or not path.is_file():
            continue
        seen.add(resolved)
        load_dotenv(resolved, override=False)
        loaded.append(resolved)
    return loaded


# Load .env on import so agents / notebooks can read OPENAI_API_KEY from os.environ
load_environment()


# ===== SMALL VALIDATION HELPERS =====

def _nan_to_none(value: Any) -> Any:
    """Convert pandas/NumPy missing values (NaN, NaT, empty string) to None."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _validate_date_string(value: Any, field_name: str) -> str:
    """Validate that value is a real calendar date and normalise it to YYYY-MM-DD."""
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.strftime("%Y-%m-%d")
    if hasattr(value, "strftime") and not isinstance(value, str):  # datetime.date
        return value.strftime("%Y-%m-%d")
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a date string in YYYY-MM-DD format")
    try:
        return datetime.strptime(value.strip(), "%Y-%m-%d").strftime("%Y-%m-%d")
    except ValueError:
        raise ValueError(f"{field_name} must be a valid date in YYYY-MM-DD format, got '{value}'")


def _parse_iso_timestamp(value: str) -> datetime:
    """Parse an ISO-8601 timestamp (accepts a trailing 'Z')."""
    return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))


# ===== PYDANTIC SCHEMAS =====

class CustomerData(BaseModel):
    """Customer profile (one row of customers.csv).

    Required: customer_id, name, date_of_birth, ssn_last_4, address,
    customer_since, risk_rating. Optional: phone, occupation, annual_income.
    """

    customer_id: str = Field(..., min_length=1, description="Unique customer identifier, e.g. CUST_0001")
    name: str = Field(..., min_length=1, description="Full customer name")
    date_of_birth: str = Field(..., description="Date of birth, YYYY-MM-DD")
    ssn_last_4: str = Field(..., description="Last 4 digits of SSN (kept masked, never the full SSN)")
    address: str = Field(..., min_length=1, description="Full mailing address")
    phone: Optional[str] = Field(None, description="Phone number (free-form)")
    customer_since: str = Field(..., description="Date the customer relationship began, YYYY-MM-DD")
    risk_rating: Literal["Low", "Medium", "High"] = Field(..., description="Bank's internal customer risk rating")
    occupation: Optional[str] = Field(None, description="Customer occupation")
    annual_income: Optional[int] = Field(None, ge=0, description="Annual income in USD (non-negative)")

    @field_validator("phone", "occupation", "annual_income", mode="before")
    @classmethod
    def _missing_optional_to_none(cls, v: Any) -> Any:
        """Treat blank / NaN CSV values of optional fields as None."""
        return _nan_to_none(v)

    @field_validator("date_of_birth", "customer_since", mode="before")
    @classmethod
    def _validate_dates(cls, v: Any, info) -> str:
        """Dates must be real calendar dates in YYYY-MM-DD format."""
        return _validate_date_string(v, info.field_name)

    @field_validator("date_of_birth")
    @classmethod
    def _validate_birth_range(cls, v: str) -> str:
        """Date of birth must be plausible (1900 or later, not in the future)."""
        dob = datetime.strptime(v, "%Y-%m-%d")
        if dob.year < 1900 or dob > datetime.now():
            raise ValueError("date_of_birth must be between 1900-01-01 and today")
        return v

    @field_validator("ssn_last_4", mode="before")
    @classmethod
    def _validate_ssn(cls, v: Any) -> str:
        """Accept int or str (CSV loads it as an int, dropping leading zeros) -> 4-digit string."""
        if isinstance(v, bool):
            raise ValueError("ssn_last_4 must be 4 digits")
        if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
            v = str(int(v)).zfill(4)
        if not isinstance(v, str) or not (v.isdigit() and len(v) == 4):
            raise ValueError("ssn_last_4 must be exactly 4 digits")
        return v

    @field_validator("annual_income", mode="before")
    @classmethod
    def _coerce_income(cls, v: Any) -> Any:
        """Allow whole-number floats such as 48815.0 for annual_income."""
        if isinstance(v, float) and v.is_integer():
            return int(v)
        return v


class AccountData(BaseModel):
    """Account record (one row of accounts.csv). Balances may be negative (overdraft)."""

    account_id: str = Field(..., min_length=1, description="Unique account id, e.g. CUST_0001_ACC_1")
    customer_id: str = Field(..., min_length=1, description="Owner; must match CustomerData.customer_id")
    account_type: str = Field(..., min_length=1, description="Checking, Savings, Money_Market, Business_Checking ...")
    opening_date: str = Field(..., description="Account opening date, YYYY-MM-DD")
    current_balance: float = Field(..., description="Current balance in USD (can be negative)")
    average_monthly_balance: float = Field(..., description="Average monthly balance in USD")
    status: str = Field(..., min_length=1, description="Active, Closed, Suspended ...")

    @field_validator("opening_date", mode="before")
    @classmethod
    def _validate_opening_date(cls, v: Any) -> str:
        """Opening date must be a real YYYY-MM-DD date."""
        return _validate_date_string(v, "opening_date")

    @field_validator("current_balance", "average_monthly_balance")
    @classmethod
    def _validate_balance(cls, v: float) -> float:
        """Balances must be finite and within a sane range (+/- $10 billion)."""
        if not math.isfinite(v) or abs(v) > 1e10:
            raise ValueError("balance must be a finite number within +/- 10,000,000,000")
        return v


class TransactionData(BaseModel):
    """Transaction record (one row of transactions.csv). Negative amounts are debits."""

    transaction_id: str = Field(..., min_length=1, description="Unique transaction id, e.g. TXN_B24455F3")
    account_id: str = Field(..., min_length=1, description="Account the transaction belongs to")
    transaction_date: str = Field(..., description="Transaction date, YYYY-MM-DD")
    transaction_type: str = Field(..., min_length=1, description="Cash_Deposit, Wire_Transfer, ...")
    amount: float = Field(..., description="Amount in USD (negative for withdrawals)")
    description: str = Field(..., description="Free-text transaction description")
    counterparty: Optional[str] = Field(None, description="Other party to the transaction")
    location: Optional[str] = Field(None, description="Branch / location / channel")
    method: str = Field(..., min_length=1, description="Wire, ACH, ATM, Teller, Cash ...")

    @field_validator("counterparty", "location", mode="before")
    @classmethod
    def _missing_optional_to_none(cls, v: Any) -> Any:
        """Blank / NaN CSV cells become None."""
        return _nan_to_none(v)

    @field_validator("transaction_date", mode="before")
    @classmethod
    def _validate_txn_date(cls, v: Any) -> str:
        """Transaction date must be a real YYYY-MM-DD date."""
        return _validate_date_string(v, "transaction_date")

    @field_validator("amount")
    @classmethod
    def _validate_amount(cls, v: float) -> float:
        """Amount must be finite and within +/- $10 billion."""
        if not math.isfinite(v) or abs(v) > 1e10:
            raise ValueError("amount must be a finite number within +/- 10,000,000,000")
        return v


class CaseData(BaseModel):
    """Unified case: customer profile + their accounts + the transactions under review."""

    case_id: str = Field(..., min_length=1, description="Unique case identifier")
    customer: CustomerData = Field(..., description="Customer profile")
    accounts: List[AccountData] = Field(..., description="Customer accounts")
    transactions: List[TransactionData] = Field(..., description="Transactions under review")
    case_created_at: str = Field(..., description="ISO-8601 timestamp of case creation")
    data_sources: Dict[str, str] = Field(..., description="Source tracking, e.g. customer_source: csv_extract_YYYYMMDD")

    @field_validator("transactions")
    @classmethod
    def _transactions_not_empty(cls, v: List[TransactionData]) -> List[TransactionData]:
        """A case without transactions has nothing to analyse."""
        if not v:
            raise ValueError("Case must contain at least one transaction")
        return v

    @field_validator("case_created_at")
    @classmethod
    def _validate_created_at(cls, v: str) -> str:
        """case_created_at must be a parseable ISO-8601 timestamp."""
        try:
            _parse_iso_timestamp(v)
        except (ValueError, AttributeError):
            raise ValueError(f"case_created_at must be an ISO-8601 timestamp, got '{v}'")
        return v

    @model_validator(mode="after")
    def _validate_relationships(self) -> "CaseData":
        """Accounts must belong to the case customer; transactions to the case accounts.

        The transaction/account link is only enforced when accounts are supplied, which
        keeps partially-populated cases (e.g. unit-test fixtures) usable.
        """
        for acc in self.accounts:
            if acc.customer_id != self.customer.customer_id:
                raise ValueError(
                    f"Account {acc.account_id} belongs to customer {acc.customer_id}, "
                    f"not {self.customer.customer_id}"
                )
        if self.accounts:
            account_ids = {acc.account_id for acc in self.accounts}
            for txn in self.transactions:
                if txn.account_id not in account_ids:
                    raise ValueError(
                        f"Transaction {txn.transaction_id} references account {txn.account_id} "
                        f"which is not part of this case"
                    )
        return self


class RiskAnalystOutput(BaseModel):
    """Structured output of the Risk Analyst (Chain-of-Thought) agent."""

    classification: Literal["Structuring", "Sanctions", "Fraud", "Money_Laundering", "Other"] = Field(
        ..., description="Suspicious activity typology"
    )
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Confidence between 0.0 and 1.0")
    reasoning: str = Field(..., max_length=500, description="Step-by-step analysis reasoning (max 500 chars)")
    key_indicators: List[str] = Field(..., description="Suspicious indicators found")
    risk_level: Literal["Low", "Medium", "High", "Critical"] = Field(..., description="Overall risk level")


class ComplianceOfficerOutput(BaseModel):
    """Structured output of the Compliance Officer (ReACT) agent."""

    narrative: str = Field(..., max_length=1000, description="Regulatory SAR narrative (<=120 words)")
    narrative_reasoning: str = Field(..., max_length=500, description="How the narrative was constructed")
    regulatory_citations: List[str] = Field(..., description="BSA/AML citations, e.g. '31 CFR 1020.320 (BSA)'")
    completeness_check: bool = Field(..., description="Narrative meets all content requirements")


# ===== TOKEN / COST HELPERS =====

# Approximate USD price per 1M tokens (input, output). Used only for estimates.
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "gpt-4": (30.00, 60.00),
    "gpt-4-turbo": (10.00, 30.00),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-3.5-turbo": (0.50, 1.50),
}


def extract_token_usage(response: Any) -> Tuple[int, int]:
    """Return (prompt_tokens, completion_tokens) from an OpenAI response, or (0, 0).

    Defensive on purpose: mocked responses or providers without usage data must not
    break the agents.
    """
    usage = getattr(response, "usage", None)
    prompt = getattr(usage, "prompt_tokens", 0)
    completion = getattr(usage, "completion_tokens", 0)
    prompt = prompt if isinstance(prompt, int) and not isinstance(prompt, bool) else 0
    completion = completion if isinstance(completion, int) and not isinstance(completion, bool) else 0
    return prompt, completion


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate API cost in USD for a model (falls back to gpt-4 pricing if unknown)."""
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, MODEL_PRICING_PER_1M["gpt-4"])
    return (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000


# ===== AUDIT LOGGING =====

class ExplainabilityLogger:
    """Audit logging for compliance trails (JSON Lines format).

    Every call to log_agent_action appends one JSON object per line to `log_file` and keeps
    the same entry in memory (`entries`). Entry structure:

        timestamp, case_id, agent_type, action, input_summary, output_summary,
        reasoning, execution_time_ms, success, error_message

    plus a unique `entry_id` and, optionally, a `metadata` dict (token usage,
    human decisions, ...), so examiners can trace each decision.
    """

    def __init__(self, log_file: str = "sar_audit.jsonl"):
        """Create the logger.

        Args:
            log_file: Path of the JSONL file. Parent directories are created lazily.
        """
        self.log_file: str = str(log_file)
        self.entries: List[Dict[str, Any]] = []

    def log_agent_action(self, agent_type: str, action: str, case_id: str,
                         input_data: Dict, output_data: Dict, reasoning: str,
                         execution_time_ms: float, success: bool = True,
                         error_message: Optional[str] = None,
                         metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Log one agent (or human) action.

        Args:
            agent_type: "DataLoader", "RiskAnalyst", "ComplianceOfficer", "HumanReviewer", ...
            action: "create_case", "analyze_case", "generate_narrative", "human_review", ...
            case_id: Case the action belongs to.
            input_data / output_data: Stored as strings (str()) in the entry.
            reasoning: Why the action produced this output.
            execution_time_ms: Wall-clock duration in milliseconds.
            success: False when the action failed.
            error_message: Failure description (None on success).
            metadata: Optional extra structured fields (tokens, decisions, ...).

        Returns:
            The entry dict that was stored and written.
        """
        entry: Dict[str, Any] = {
            "entry_id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "case_id": case_id,
            "agent_type": agent_type,
            "action": action,
            "input_summary": str(input_data),
            "output_summary": str(output_data),
            "reasoning": reasoning,
            "execution_time_ms": execution_time_ms,
            "success": success,
            "error_message": error_message,
        }
        if metadata:
            entry["metadata"] = metadata

        self.entries.append(entry)

        # Append as a single JSON line (JSONL); never let logging crash the pipeline silently
        log_dir = os.path.dirname(self.log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")
        return entry

    def log_human_decision(self, case_id: str, decision: str, reviewer: str = "human_reviewer",
                           notes: str = "", ai_recommendation: Optional[Dict[str, Any]] = None,
                           decision_source: str = "interactive") -> Dict[str, Any]:
        """Log a human-in-the-loop approve/reject decision as an audit entry.

        Args:
            case_id: Case being reviewed.
            decision: "APPROVED" or "REJECTED".
            reviewer: Reviewer identifier.
            notes: Free-text rationale.
            ai_recommendation: Risk Analyst output the human saw (stored in input_summary).
            decision_source: "interactive", "auto_policy", "env_override", ...
        """
        return self.log_agent_action(
            agent_type="HumanReviewer",
            action="human_review",
            case_id=case_id,
            input_data=ai_recommendation or {},
            output_data={"decision": decision, "reviewer": reviewer},
            reasoning=notes or f"Human reviewer decision: {decision}",
            execution_time_ms=0.0,
            success=True,
            metadata={"human_decision": decision, "reviewer": reviewer, "decision_source": decision_source},
        )

    def get_entries_for_case(self, case_id: str) -> List[Dict[str, Any]]:
        """Return in-memory entries for one case (in chronological order)."""
        return [e for e in self.entries if e["case_id"] == case_id]


# ===== DATA LOADER =====

class DataLoader:
    """Creates unified CaseData objects from fragmented CSV-style records."""

    def __init__(self, explainability_logger: ExplainabilityLogger):
        """Store the audit logger used for every case-creation attempt."""
        self.logger = explainability_logger

    def create_case_from_data(self,
                              customer_data: Dict,
                              account_data: List[Dict],
                              transaction_data: List[Dict]) -> CaseData:
        """Create a unified case object from fragmented AML data.

        Steps: validate customer -> keep this customer's accounts -> keep transactions
        on those accounts -> build CaseData (with metadata) -> log the outcome.

        Args:
            customer_data: One customer record (dict).
            account_data: Account records (may include other customers; they are filtered out).
            transaction_data: Transaction records (filtered to the customer's accounts).

        Returns:
            Validated CaseData.

        Raises:
            ValueError / pydantic.ValidationError: for missing or malformed data (also logged).
        """
        start_time = datetime.now()
        case_id = str(uuid.uuid4())
        customer_id = customer_data.get("customer_id", "UNKNOWN") if isinstance(customer_data, dict) else "UNKNOWN"

        try:
            if not isinstance(customer_data, dict) or not customer_data:
                raise ValueError("customer_data must be a non-empty dict")

            customer = CustomerData(**customer_data)

            # Only this customer's accounts and the transactions on those accounts
            accounts = [AccountData(**acc) for acc in account_data
                        if acc.get("customer_id") == customer.customer_id]
            account_ids = {acc.account_id for acc in accounts}
            transactions = [TransactionData(**txn) for txn in transaction_data
                            if txn.get("account_id") in account_ids]

            if not transactions:
                raise ValueError(f"No transactions found for customer {customer.customer_id}; "
                                 f"a case needs at least one transaction to review")

            stamp = datetime.now().strftime("%Y%m%d")
            case = CaseData(
                case_id=case_id,
                customer=customer,
                accounts=accounts,
                transactions=transactions,
                case_created_at=datetime.now(timezone.utc).isoformat(),
                data_sources={
                    "customer_source": f"csv_extract_{stamp}",
                    "account_source": f"csv_extract_{stamp}",
                    "transaction_source": f"csv_extract_{stamp}",
                },
            )

            elapsed_ms = (datetime.now() - start_time).total_seconds() * 1000
            self.logger.log_agent_action(
                agent_type="DataLoader",
                action="create_case",
                case_id=case_id,
                input_data={"customer_id": customer.customer_id, "accounts_available": len(account_data),
                            "transactions_available": len(transaction_data)},
                output_data={"accounts": len(accounts), "transactions": len(transactions)},
                reasoning=(f"Joined customer {customer.customer_id} with {len(accounts)} account(s) and "
                           f"{len(transactions)} transaction(s) into a unified case"),
                execution_time_ms=elapsed_ms,
                success=True,
            )
            return case

        except Exception as e:
            elapsed_ms = (datetime.now() - start_time).total_seconds() * 1000
            self.logger.log_agent_action(
                agent_type="DataLoader",
                action="create_case",
                case_id=case_id,
                input_data={"customer_id": customer_id},
                output_data={},
                reasoning=f"Case creation failed: {type(e).__name__}",
                execution_time_ms=elapsed_ms,
                success=False,
                error_message=str(e),
            )
            raise

    def create_case_for_customer(self, customer_id: str, customers_df: pd.DataFrame,
                                 accounts_df: pd.DataFrame, transactions_df: pd.DataFrame) -> CaseData:
        """Convenience wrapper: build a case for one customer_id straight from the CSV DataFrames.

        Raises:
            ValueError: if the customer_id is not present in customers_df.
        """
        match = customers_df[customers_df["customer_id"] == customer_id]
        if match.empty:
            raise ValueError(f"Customer {customer_id} not found in customer data")
        return self.create_case_from_data(
            dataframe_to_records(match)[0],
            dataframe_to_records(accounts_df[accounts_df["customer_id"] == customer_id]),
            dataframe_to_records(transactions_df[transactions_df["account_id"].isin(
                accounts_df.loc[accounts_df["customer_id"] == customer_id, "account_id"])]),
        )


# ===== HELPER FUNCTIONS =====

def dataframe_to_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert a DataFrame to a list of dicts with NaN/NaT replaced by None."""
    return [{k: _nan_to_none(v) for k, v in row.items()} for row in df.to_dict(orient="records")]


def load_csv_data(data_dir: str = "data/") -> tuple:
    """Helper function to load all CSV files

    Returns:
        tuple: (customers_df, accounts_df, transactions_df)

    Raises:
        FileNotFoundError: if one of the CSV files is missing.
    """
    try:
        customers_df = pd.read_csv(os.path.join(data_dir, "customers.csv"))
        accounts_df = pd.read_csv(os.path.join(data_dir, "accounts.csv"))
        transactions_df = pd.read_csv(os.path.join(data_dir, "transactions.csv"))
        return customers_df, accounts_df, transactions_df
    except FileNotFoundError as e:
        raise FileNotFoundError(f"CSV file not found: {e}")
    except Exception as e:
        raise Exception(f"Error loading CSV data: {e}")


if __name__ == "__main__":
    # Quick self-check: build one case from the real CSVs and print a summary
    customers, accounts, transactions = load_csv_data(str(STARTER_DIR / "data"))
    demo_logger = ExplainabilityLogger(str(STARTER_DIR / "outputs" / "audit_logs" / "foundation_demo.jsonl"))
    first_with_txns = accounts[accounts["account_id"].isin(transactions["account_id"])]["customer_id"].iloc[0]
    demo_case = DataLoader(demo_logger).create_case_for_customer(
        first_with_txns, customers, accounts, transactions)
    print("Foundation SAR module OK")
    print(f"Case {demo_case.case_id}: {demo_case.customer.name}, "
          f"{len(demo_case.accounts)} account(s), {len(demo_case.transactions)} transaction(s)")
