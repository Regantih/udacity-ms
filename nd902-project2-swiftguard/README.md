# SWIFTGuard - Multi-Agent SWIFT Transaction Processing (nd902 Project 2)

Author: Hemanth Reganti

SWIFTGuard is a multi-agent pipeline that validates, corrects, screens for fraud and reports on SWIFT payment
messages. It chains four agentic workflow patterns and writes three report sets (`clean_transactions`,
`fraud_flagged_transactions`, `high_value_transactions`) as JSON and Markdown.

## The four workflow patterns

| Step | Pattern | File | What it does |
|---|---|---|---|
| 1 | **Evaluator-Optimizer** | `agents/evaluator_optimizer.py` | An evaluator checks each message against SWIFT rules (message type, BIC format, reference length, amount/currency, ...). Invalid messages go to an optimizer LLM that proposes a correction, and the loop repeats until the message is valid or the iteration limit is reached. |
| 2 | **Parallelization** | `agents/parallelization.py` | Fraud screening runs several independent fraud agents concurrently on every message, and a `FraudAggAgent` combines their scores into a fraud status and a decision (APPROVE / HOLD / REJECT). |
| 3 | **Prompt Chaining** | `agents/prompt_chaining.py` | A five-step chain in which each step receives the outputs of the earlier steps: Junior Analyst -> Technical Analyst -> Risk Assessor -> Compliance Officer -> Final Reviewer. The chain produces the batch summary and final decisions. |
| 4 | **Orchestrator-Worker** | `agents/orchestrator_worker.py` | An orchestrator LLM analyses each report set, plans the tasks (fraud analysis, compliance check, amount verification, pattern detection, ...) and dispatches them to worker agents. The worker results are assembled into the final reports. |

## Fraud detection agents (parallelization step)

1. `FraudAmountDetectionAgent` - flags unusual or very large amounts.
2. `FraudPatternDetectionAgent` - flags suspicious patterns in the message fields.
3. **`HighRiskCountryAgent` (custom third fraud agent)** - `agents/workflow_agents/base_agents.py`. It scores
   **geographic / corridor risk**: it reads the country code embedded in the sender and receiver BICs (characters 5-6)
   and raises the risk score when either side is in a high-risk jurisdiction (IR, KP, SY, MM, AF, YE, CU, VE; +0.6 each)
   or an elevated-risk jurisdiction (RU, BY, LB, NG; +0.3 each). A large (> 100,000) cross-border payment on a risky
   corridor adds a further +0.2. The score is capped at 1.0 and its reasons are merged by `FraudAggAgent` together with
   the amount and pattern agents.

## Project layout

```
nd902-project2-swiftguard/
├── main.py                     Pipeline entry point (runs all four patterns, writes reports)
├── config.py                   Model / endpoint / output settings (key read from OPENAI_API_KEY env var only)
├── generate_swift_messages.py  Synthetic SWIFT message generator (with injected error/fraud scenarios)
├── agents/                     The four workflow patterns
│   └── workflow_agents/base_agents.py   Base agents incl. the custom HighRiskCountryAgent
├── models/                     Bank and SWIFT message models
├── services/                   OpenAI client, LLM service, offline mock LLM, message generator
├── tests/test_swiftguard.py    Test suite
├── pyproject.toml
└── outputs/                    Verification outputs (see below)
```

## Running

```bash
pip install ".[dev]"
pytest -v                      # offline: uses the local mock LLM when no OPENAI_API_KEY is set
python main.py                 # reports -> outputs/
```

Live (Udacity / Vocareum): export `OPENAI_API_KEY` (a `voc-...` key; the base URL defaults to
`https://openai.vocareum.com/v1`). The default model is `gpt-4o-mini` (override with `OPENAI_MODEL`).
Other options: `OPENAI_API_BASE`, `SWIFT_USE_MOCK_LLM=1`, `SWIFT_RANDOM_SEED=<int>`, `SWIFT_OUTPUT_DIR=<dir>`.
No API key is stored in this repository.

## Report reconciliation (revision after review 4919101)

The reviewer found that the clean-batch overview (8 transactions; USD 7,545,641.99, CAD 965.73) disagreed with the
LLM-written executive summary (USD 6,000,000.00). The fix in `agents/orchestrator_worker.py`:

* `compute_batch_metrics()` is the single source of truth. It computes the transaction count, Decimal currency-by-currency
  totals, counts by currency, message types, fraud status/decision (risk) counts, country and corridor counts, and flags
  duplicate or missing transaction ids, directly from the records. The same object feeds the overview, the executive
  summary, the JSON report and the Markdown report of every report set.
* The summary worker receives these facts in its prompt (AUTHORITATIVE BATCH FACTS ... MUST be quoted verbatim).
* `validate_report_consistency()` (alias `reconcile_report()`) runs inside `build_report()`, before anything is saved:
  every worker's findings are checked against the transactions assigned to it (hallucinated ids dropped, omitted assigned
  ids restored, amounts corrected from the records), and the executive summary and summary-report section must contain the
  computed transaction count and every currency total with no conflicting figures. Otherwise the authoritative
  code-computed sentence is prepended and contradicting figures are redacted. The result is re-verified, and
  `reconciliation_verified` plus the computed totals are stored in each report JSON, each Markdown report and
  `pipeline_summary.json`. `save_report()` refuses to write a report that failed reconciliation.
* Tests: `tests/test_swiftguard.py` adds reconciliation tests for mixed currencies, the exact reviewed clean batch,
  duplicate transaction ids, missing ids, hallucinated/omitted worker findings, wrong worker amounts and deliberately
  inconsistent LLM summaries. `models/swift_message.py` now uses Pydantic `ConfigDict`, so pytest runs without
  deprecation warnings.

## Verification outputs (outputs/)

The original live outputs (Udacity workspace, gpt-4o-mini via Vocareum) are the ones the reviewer examined. After the
reconciliation fix, the files in `outputs/` were regenerated with `SWIFT_RANDOM_SEED=7 python main.py` using the
offline mock LLM (no API key on the build machine), so the transaction amounts differ from the original live run; the
reconciliation logic is identical for live and mock runs. Each report shows the computed facts in its overview and
executive summary and ends with a "Reconciliation (pre-save consistency check)" section, and `pipeline_summary.json`
records `reconciliation_verified: true` for every report.

Results: 108/108 tests passed with zero warnings; all generated reports reconciled before saving.
