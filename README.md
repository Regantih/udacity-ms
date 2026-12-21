# udacity-ms

Udacity MS in Artificial Intelligence - Agentic AI for Financial Services (nd902)

## Projects

| Project | Folder | Status |
|---|---|---|
| Project 1: TRACE - SAR Processing System | [nd902-project1-trace/](nd902-project1-trace/) | Complete |
| Project 2: SWIFTGuard - Multi-Agent SWIFT Transaction Processing | [nd902-project2-swiftguard/](nd902-project2-swiftguard/) | Ready for submission |
| Project 3: FinTool Analyst - Agentic EDGAR-RAG with Multi-Tool Coordination | [nd902-project3-fintool-analyst/](nd902-project3-fintool-analyst/) | Ready for submission |
| Project 4: Agentic Alpha - AI Trading System | [nd902-project4-agentic-alpha/](nd902-project4-agentic-alpha/) | Ready for submission |

## Project 1 (TRACE)

A two-agent system (Risk Analyst + Compliance Officer) that detects suspicious activity and files Suspicious Activity Reports.

- 30/30 unit tests passing (`pytest -v`)
- 3 executed notebooks in [nd902-project1-trace/notebooks/](nd902-project1-trace/notebooks/)
- 3 live SAR JSON filings in [nd902-project1-trace/outputs/filed_sars/](nd902-project1-trace/outputs/filed_sars/)
- Audit logs in [nd902-project1-trace/outputs/audit_logs/](nd902-project1-trace/outputs/audit_logs/)
- Details: [nd902-project1-trace/README.md](nd902-project1-trace/README.md) and [IMPLEMENTATION_SUMMARY.md](nd902-project1-trace/IMPLEMENTATION_SUMMARY.md)

## Project 2 (SWIFTGuard)

A multi-agent SWIFT payment pipeline using four workflow patterns: Evaluator-Optimizer (validation and correction),
Parallelization (fraud screening with the amount, pattern and custom `HighRiskCountryAgent` fraud agents),
Prompt Chaining (five-step analyst chain) and Orchestrator-Worker (report generation).

- 88/88 tests passing
- Live run on `gpt-4o-mini` (Vocareum) with 3 report sets in [nd902-project2-swiftguard/outputs/](nd902-project2-swiftguard/outputs/)
- Details: [nd902-project2-swiftguard/README.md](nd902-project2-swiftguard/README.md)

## Project 3 (FinTool Analyst)

A 6-tool agentic financial analyst: 3 SEC 10-K document (RAG) tools for AAPL, GOOGL and TSLA, plus database (NL-to-SQL),
market data and PII-protection function tools, coordinated by an LLM router with multi-source synthesis and automatic
PII masking.

- 150 passed, 1 skipped, 0 failed (`pytest tests`)
- Live-executed walkthrough notebook: [nd902-project3-fintool-analyst/financial_agent_walkthrough.ipynb](nd902-project3-fintool-analyst/financial_agent_walkthrough.ipynb)
- Live run log: [nd902-project3-fintool-analyst/artifacts/live_stdout.log](nd902-project3-fintool-analyst/artifacts/live_stdout.log)
- Details: [nd902-project3-fintool-analyst/README.md](nd902-project3-fintool-analyst/README.md)

## Project 4 (Agentic Alpha)

A Streamlit AI trading system with PydanticAI agents (Market Analyst, Strategy, Risk Manager, Regulatory, Supervisor)
plus a custom Trading Signal Agent (Option A) that returns a validated `TradingDecision`, using market, Fibonacci and
sentiment tools with audit logging.

- 82 tests passing
- Live verification and Streamlit screenshots in [nd902-project4-agentic-alpha/artifacts/](nd902-project4-agentic-alpha/artifacts/)
- Details: [nd902-project4-agentic-alpha/README.md](nd902-project4-agentic-alpha/README.md)






































