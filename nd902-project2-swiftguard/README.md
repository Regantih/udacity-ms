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
└── outputs/                    Live verification outputs (Udacity workspace, gpt-4o-mini via Vocareum)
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

## Live verification (outputs/)

The files in [`outputs/`](outputs/) were produced by `python main.py` run live in the Udacity workspace against
`gpt-4o-mini` through the Vocareum endpoint:

* `outputs/main_stdout.log` - full console output of the live run (all four patterns)
* `outputs/pipeline_summary.json` - LLM mode, validation/fraud status counts, prompt-chain log, report list
* `outputs/report_clean_transactions.{json,md}`
* `outputs/report_fraud_flagged_transactions.{json,md}`
* `outputs/report_high_value_transactions.{json,md}`

Results: 88/88 tests passed; 10 messages generated, all 10 valid after the evaluator-optimizer step; fraud status
8 CLEAN / 2 FRAUDULENT; decisions 3 APPROVE / 5 HOLD / 2 REJECT; all orchestrator tasks completed with zero failures;
all three report sets generated.
