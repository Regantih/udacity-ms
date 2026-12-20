# TRACE Implementation Summary
**Transactional Risk Analysis & Compliance Engine** - Udacity nd902, Project 1 (SAR processing with agentic AI)

This document covers the architecture, setup, test results, customizations and deliverables (Rubric criterion 8).

## 1. Architecture

```
 CSV files ──► DataLoader ──► CaseData ──► Risk Analyst (Chain-of-Thought) ──► HUMAN GATE ──► Compliance Officer (ReACT) ──► SAR JSON
 (customers,   (Pydantic      (unified     5-step CoT, 5 typologies,            approve /      only for APPROVED cases,          outputs/
  accounts,     validation)    case)        confidence 0-1, risk level           reject         <=120-word narrative, citations   filed_sars/
  transactions)      │                              │                               │                        │
                     └──────────── ExplainabilityLogger: one JSONL audit trail for every step ──────────────┘  outputs/audit_logs/
```

| Module | Responsibility |
|---|---|
| `src/foundation_sar.py` | Pydantic schemas (`CustomerData`, `AccountData`, `TransactionData`, `CaseData`, `RiskAnalystOutput`, `ComplianceOfficerOutput`), `ExplainabilityLogger` (JSONL audit trail), `DataLoader`, CSV helpers, `.env` loading, token/cost helpers |
| `src/risk_analyst_agent.py` | `RiskAnalystAgent` - Chain-of-Thought classification into Structuring / Sanctions / Fraud / Money_Laundering / Other |
| `src/compliance_officer_agent.py` | `ComplianceOfficerAgent` - ReACT narrative generation (Who/What/When/Where/Why, <= 120 words, BSA/AML citations) |
| `src/offline_llm.py` | *Extra:* rule-based offline chat client used only for no-network development and the wiring tests; clearly labelled "OFFLINE SIMULATION" |
| `src/test_scenarios.py` | Provided scenario helpers (fixed to match the final `CaseData` / `TransactionData` schemas) |
| `notebooks/01..03` | Data exploration -> agent development -> full two-stage workflow with human gate, SAR files, audit logs, cost metrics |

## 2. Setup

```bash
cd project/starter
pip install -r requirements.txt
cp .env.template .env          # then set OPENAI_API_KEY=voc-...  (Vocareum key from "Cloud Resources")
pytest -v                      # 30 tests, mocked OpenAI client, no API cost
jupyter lab notebooks/         # run 01 -> 02 -> 03
```

- The key is **never hard-coded**. `load_environment()` reads `starter/.env` first, then the parent folder's `.env` (OS variables always win).
- Live runs route through `https://openai.vocareum.com/v1` (`create_vocareum_openai_client()` / `get_llm_client()`). Model defaults to `gpt-4`; override with `OPENAI_MODEL`.
- Without a real key the notebooks fall back to the offline simulation so they still execute; set `TRACE_OFFLINE=1` to force it.

## 3. Test results

`pytest -v` in `project/starter`: **30 passed** (10 foundation + 10 Risk Analyst + 10 Compliance Officer, 0 skipped, 0 failed). All tests use mocked clients. Notebook 02/03 additionally run the pytest suites, the pre-built typology scenarios (5 risk / 4 narrative), robustness checks (malformed JSON, API outage, word limit, missing citations) and an end-to-end wiring test.

## 4. Rubric mapping

| # | Criterion | Where it is met |
|---|---|---|
| 1 | Pydantic schemas with validation | `foundation_sar.py`: YYYY-MM-DD date validation, `Literal` ratings/typologies/risk levels, amount/balance range checks, SSN last-4 masking (int -> 4-digit string), NaN -> `None` for optional fields, `CaseData` relationship checks (non-empty transactions, accounts belong to customer, transactions belong to accounts). Validated against all 150 customers / 178 accounts / 4,268 transactions (notebook 01) |
| 2 | Data loading + audit logging | `DataLoader.create_case_from_data` / `create_case_for_customer` log success *and* failure; `ExplainabilityLogger` writes JSONL entries with `entry_id` (unique), `timestamp`, `case_id`, `agent_type`, `action`, `input_summary`, `output_summary`, `reasoning`, `execution_time_ms`, `success`, `error_message` (+ optional `metadata`: tokens, human decision) |
| 3 | Chain-of-Thought classification | persona + explicit 5-step framework (Data Review, Pattern Recognition, Regulatory Mapping, Risk Quantification, Classification Decision) + typology definitions; confidence 0-1; Low/Medium/High/Critical |
| 4 | Robust output processing | JSON extraction from code blocks / prose, normalisation (`"money laundering"`->`Money_Laundering`, `85`->`0.85`, 500-char reasoning cap), schema validation, retry on transient API errors, every failure logged (`"JSON parsing failed"`), `analyze_case_with_fallback()` degrades to a "manual review required" result |
| 5 | ReACT framework | system prompt with REASONING PHASE and ACTION PHASE, Risk Analyst output integrated into the prompt, Who/What/When/Where/Why |
| 6 | Regulatory-compliant narratives | <= 120 words enforced (one automatic rewrite, then `ValueError("... exceeds 120 word limit")`), default BSA/AML citations guaranteed, `_validate_narrative_compliance` checks subject / amounts / timeframe / terminology |
| 7 | Two-stage workflow with human gate | notebook 03: CSV -> screening -> Risk Analyst -> **interactive approve/reject** -> Compliance Officer **only for approved cases** -> SAR file |
| 8 | Audit trails & documentation | SAR JSON in `outputs/filed_sars/` (named `SAR_<date>_<id>_<customer>_case<id>_<timestamp>.json`, includes both agents' decisions + human decision + SHA-256 checksum); JSONL audit log, run summary and metrics JSON in `outputs/audit_logs/`; this document |

## 5. Human-in-the-loop gate (notebook 03)

- **Interactive** (live notebook / terminal): review panel + `input()` (yes/no, optional reviewer notes, re-prompts on invalid answers).
- **Non-interactive** (`jupyter nbconvert --execute`, CI): automatic fallback controlled by `AUTO_DECISIONS`:
  - unset or `policy` - approve High/Critical risk with confidence >= 0.60, reject the rest
  - `approve_all` / `reject_all`
  - `approve,reject,approve,...` - explicit list, cycled per case
- Every decision (human or automatic, with its source) is written to the audit log (`agent_type: "HumanReviewer"`) and embedded in the SAR.

## 6. Cost & efficiency metrics (notebook 03, Step 5)

API call counts per agent, prompt/completion tokens, estimated USD cost (price table in `foundation_sar.MODEL_PRICING_PER_1M`), per-call latency, throughput, cost *with* vs *without* the human gate (compliance calls avoided on rejected cases), screening savings (customers never sent to the LLM), and an assumption-based analyst-effort estimate (assumptions are editable constants). Saved to `outputs/audit_logs/workflow_metrics_<run>.json`.

## 7. Customizations beyond the starter

Retries with backoff, graceful fallback analysis, token/cost tracking, one-rewrite word-limit recovery, rule-based pre-screening, SAR checksums and masked SSN, offline simulation client, `pytest.ini` (collects `tests/` only), and fixes to `test_scenarios.py` (it used a non-existent `created_at` field and `date` / missing `method` keys).

## 8. Notes for running live in the Udacity workspace

- Run notebooks from the `notebooks/` folder (paths are relative: `../data`, `../src`, `../outputs`).
- Notebook 03 makes about 8 Risk Analyst + up to 8 Compliance Officer calls (default `TRACE_TOP_N=8`); lower `TRACE_TOP_N` to save credits.
- With the default policy the number of approved/rejected cases depends on the model's answers; use `AUTO_DECISIONS=approve,reject,...` to force a mix. The end-to-end test cell always demonstrates both paths deterministically.
- Outputs generated in offline-simulation mode are labelled (`"llm_mode": "offline"`) - regenerate with the real key before submitting.
