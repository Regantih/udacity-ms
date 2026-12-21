# AI Trading System - Setup Instructions

## Overview
This AI Trading System has been converted to use configuration files instead of environment variables, making it completely portable and downloadable.

## Quick Setup

### 1. **Get your OpenAI API Key**
- Go to [OpenAI Platform](https://platform.openai.com/api-keys)
- Create a new API key
- Copy the key (starts with `sk-proj-` or `sk-`)

### 2. **Configure API Keys (environment variables - never hardcode keys)**
```bash
export OPENAI_API_KEY="sk-..."      # or a Udacity Vocareum key ("voc-...")
export OPENAI_API_BASE="https://openai.vocareum.com/v1"   # optional - set automatically for voc- keys
export OPENAI_MODEL="gpt-4o-mini"   # optional - default is gpt-4o-mini
```
`app/config.py` reads these variables; no `.env` file or key is stored in the project.

### 3. **Install Dependencies**
```bash
pip install -r requirements.txt
```

### 4. **Run the tests (offline, no API key needed)**
```bash
pip install pytest
pytest tests/test_agentic_alpha.py -v
```

### 5. **Run the Application**
```bash
streamlit run app/main.py --server.port 5000 --server.address 0.0.0.0
```

## File Structure
```
AI-Trading-System/
├── app/
│   ├── config.py          # ← Configure your API keys here
│   ├── main.py            # Main Streamlit application
│   ├── agents/            # AI trading agents
│   ├── models/            # Data models
│   ├── tools/             # Trading tools
│   ├── storage/           # Data storage
│   └── data/              # Market data handlers
├── requirements.txt       # Python dependencies
└── SETUP_INSTRUCTIONS.md  # This file
```

## Optional Configuration

### Additional API Keys (Optional)
- **Tavily API** (for news sentiment): Add your key to `Config.TAVILY_API_KEY`
- **Alpha Vantage** (backup market data): Add your key to `Config.ALPHA_VANTAGE_API_KEY`
- **Anthropic Claude** (alternative AI): Add your key to `Config.ANTHROPIC_API_KEY`

### Database Configuration
- Default: Uses CSV files for storage
- For PostgreSQL: Update `Config.DATABASE_URL` with your database connection string

## Features

### Individual AI Agent Control
- **📈 Market Analyst**: Analyzes market data and technical indicators
- **🎯 Strategy Agent**: Develops trading strategies (needs loaded stock data; runs independently)
- **⚠️ Risk Manager**: Assesses trading risks (needs loaded stock data; runs independently)
- **🏛️ Regulatory Agent**: Checks compliance (requires Market + Strategy)
- **🎯 Supervisor Agent**: Makes final decisions (requires ALL other agents)
- **🚦 Trading Signal Agent**: Typed PydanticAI agent returning a validated `TradingDecision` (BUY/SELL/HOLD + LOW/MEDIUM/HIGH risk) - needs loaded stock data only

### Dependency System
- Each agent checks if required prerequisite agents have run
- Clear error messages tell you which agents to run first
- Progress tracking shows completion status

### Trade Execution
- Separate "Execute Trade" button saves results to database
- No automatic database updates during analysis
- Full control over when trades are recorded

## Usage Flow
1. **Load Stock Data** - Enter symbol (e.g., AAPL, MSFT) and click "Load Stock Data"
2. **Run Agents** - Click individual agent buttons in the sidebar in order
3. **Review Analysis** - Each agent provides detailed analysis results
4. **Execute Trade** - Click "Execute Trade" to save final decision to database

## Troubleshooting

### "Model initialization issue"
- Check that `OPENAI_API_KEY` is exported in the shell that launches Streamlit
- Ensure your API key is valid and has sufficient credits

### "Please load stock data first"
- Click "Load Stock Data" in the sidebar before running agents
- Make sure the stock symbol is valid

### Database connection errors
- The system will work with CSV storage even if database connection fails
- For PostgreSQL, ensure your `DATABASE_URL` is correct in config.py

## Offline Usage
- The system can work offline using demo data
- CSV storage works without internet connection
- Only AI analysis requires internet for API calls

## Download and Portability
- All configuration is in files (no environment variables)
- Complete system can be zipped and moved to any computer
- Just install Python dependencies and add your API key

---

🚀 **Ready to trade!** The system is now completely portable and ready for download.

---

# Agentic Alpha - Implementation Notes (nd902 Project 4)

## Option A: custom Trading Signal Agent with typed `TradingDecision` output

The **Trading Signal Agent** (`app/agents/pydantic_agents.py`, sidebar button "Trading Signal Agent" in `app/main.py`)
is a PydanticAI agent whose `output_type` is the Pydantic model `TradingDecision` (`app/models/trading_models.py`).
Its answer is validated by Pydantic before it is shown or stored:

* `symbol`: stock symbol
* `decision`: `BUY` / `SELL` / `HOLD`
* `confidence`: 0..1
* `rationale`: explanation of the decision
* `risk_level`: `LOW` / `MEDIUM` / `HIGH`
* `position_size_percent` (0..100), `entry_price`, `exit_price` (optional)

It only needs loaded stock data and uses the market-data, Fibonacci and sentiment tools.

## Regulatory Agent integration

The **Regulatory Agent** checks compliance (SEC Regulation M checks via `check_regulation_m_compliance`, volume-spike
analysis), returns `compliance_status` / `recommendation` / `confidence` / `violations`, and writes a `REGULATORY`
entry to the audit trail (`save_compliance_audit`, `get_audit_history`). It requires the Market Analyst and Strategy
Agent to have run first and feeds the Supervisor Agent's final decision.

## Tools

Market and analysis tools live in `app/tools/pydantic_market_tools.py`: `get_stock_data` (price info plus RSI, MACD,
Bollinger bands, trend and volume analysis), `calculate_fibonacci_levels` (0% / 23.6% / 38.2% / 50% / 61.8% / 100%
retracement levels with a signal), `analyze_market_sentiment`, `check_regulation_m_compliance`. Storage/audit tools live
in `app/tools/pydantic_storage_tools.py` and `app/tools/storage_tools.py`. If Yahoo Finance is unavailable the tools fall
back to demo data.

## Reliability fix

The PydanticAI agents build a fresh OpenAI HTTP client/model per run (`_make_fresh_client_model` in
`app/agents/pydantic_agents.py`), which fixes the `bound to a different event loop` error that Streamlit could hit when
several agents were run back-to-back. Regression tests cover this in `tests/test_agentic_alpha.py`.

## Live verification (artifacts/)

* [`artifacts/live_verification.txt`](artifacts/live_verification.txt) - live AAPL run on `gpt-4o-mini` via the Vocareum
  endpoint: `get_stock_data`, `calculate_fibonacci_levels` (price near the 61.8% level, signal HOLD), the Trading Signal
  Agent returning a typed `TradingDecision` (HOLD, MEDIUM risk, confidence 0.6), the Regulatory Agent
  (`COMPLIANT` / `APPROVED`, confidence 0.85, no violations) and the audit log entry it wrote.
* [`artifacts/streamlit_live.png`](artifacts/streamlit_live.png) and
  [`artifacts/streamlit_live_viewport.png`](artifacts/streamlit_live_viewport.png) - screenshots of the live Streamlit app.
* Test suite: 82 tests passing (`pytest tests/test_agentic_alpha.py -v`, offline).
