# Agentic EDGAR-RAG with Multi-Tool Coordination - Starter Code

## 🎯 Project Overview

In this project, you'll build a sophisticated **6-tool agentic system** that intelligently coordinates between document analysis, database queries, and real-time market data to provide comprehensive financial insights.

## 📊 Grading Rubric

Please review the **[GRADING_RUBRIC.md](GRADING_RUBRIC.md)** file for detailed evaluation criteria and requirements. The rubric covers:
- Document Tools Implementation
- Function Tools Implementation  
- Agent Coordinator Implementation
- System Integration & Testing
- Code Quality & Documentation

Understanding the rubric before starting will help you meet all project requirements and excel in your submission.

## 🏗️ What You'll Build

**Final System Architecture:**
- **3 Document Tools**: Individual SEC 10-K filing analysis for Apple, Google, and Tesla
- **3 Function Tools**: Database SQL queries, real-time market data, and PII protection
- **Smart Routing**: LLM-based intelligent tool selection with automatic coordination
- **Multi-Source Synthesis**: Combining information from multiple data sources

## 📋 Getting Started

### 1. Environment Setup

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### 2. Initialize Database

```bash
# Run the provided database setup script
python data/build_database.py
```

This creates a SQLite database with sample customer portfolio data that you'll integrate with your agent.

### 3. Verify Vocareum API Setup (Critical!)

**Before starting development**, verify that LlamaIndex is correctly configured for Vocareum:

```bash
# Run the Vocareum setup verification test
python tests/test_vocareum_setup_for_llama_index.py
```

This test validates:
- ✅ Environment variables are set correctly
- ✅ LlamaIndex components import successfully
- ✅ OpenAI models initialize with api_base parameter (required for Vocareum)
- ✅ All helper modules have the correct configuration

**Important**: In Vocareum environment, LlamaIndex requires explicit `api_base` parameter configuration. The test file shows you the correct pattern to use in your implementations. Review the test code to understand how to properly initialize OpenAI models with Vocareum's custom endpoint.

### 4. Project Structure

```
starter_code/
├── README.md                          # This file
├── GRADING_RUBRIC.md                  # 📊 Detailed evaluation criteria
├── requirements.txt                   # Python dependencies
├── .env.example                       # Environment template
├── build_database.py                  # Database setup (provided)
├── financial_agent_walkthrough.ipynb  # 🚧 Complete testing walkthrough
├── helper_modules/                    # 🚧 Script directory - YOUR CODE HERE
│   ├── document_tools.py              # Document processing scripts
│   ├── function_tools.py              # SQL, market data, PII scripts
│   └── agent_coordinator.py           # Multi-tool coordination scripts
├── tests/                             # Testing and validation
│   ├── test_vocareum_setup_for_llama_index.py  # Vocareum API setup verification
│   └── ... (other test files)
├── notebooks/                         # 🚧 Testing and examples
│   └── test_agent.ipynb               # Individual component testing
└── data/
    ├── financial.db                   # SQLite database (created by build_database.py)
    └── 10k_documents/                 # SEC filing PDFs (provided)
        ├── AAPL_10K_2024.pdf
        ├── GOOGL_10K_2024.pdf
        └── TSLA_10K_2024.pdf
```

## 🛠️ Implementation Guide

The three core scripts in your **script directory** (`helper_modules/`) form the foundation of your agentic system. Each script contains strategic `# YOUR CODE HERE` placeholders where you'll implement key functionality.

### Step 1: Document Tools (helper_modules/document_tools.py)
**Your Task**: Complete the DocumentToolsManager class for individual RAG systems

**Implementation Areas**:
- Complete `_configure_settings()`: Set up LlamaIndex configurations for optimal performance
- Complete `build_document_tools()`: Create individual QueryEngineTools for each company's 10-K filing

**Key Learning Goals**:
- PDF document processing with LlamaIndex
- Vector embedding and indexing strategies  
- Query engine creation for document retrieval
- Tool naming and metadata configuration

**What's Provided**:
- Class structure and method signatures
- Document loading utilities and chunking guidance
- Index creation templates with helpful comments
- Specific hints about Settings configuration

**Test Your Work**: Run the document tools test to validate your implementation

### Step 2: Function Tools (helper_modules/function_tools.py)  
**Your Task**: Complete the FunctionToolsManager class for database and market data functionality

**Implementation Areas**:
- Complete `create_function_tools()`: Build three core tools:
  - Database query tool: Natural language to SQL converter
  - Market search tool: Real-time market data fetcher
  - PII protection tool: Privacy protection system

**Key Learning Goals**:
- Natural language to SQL conversion using LLM
- Real-time API integration (Yahoo Finance)
- Privacy protection and data masking techniques
- FunctionTool creation and parameter validation

**What's Provided**:
- Database schema reference and example queries
- API integration templates with error handling patterns
- PII detection patterns and masking examples (abc@gmail.com → ***@gmail.com)
- Function structure with TODO markers for implementation

**Test Your Work**: Run the function tools test to validate each tool independently

### Step 3: Agent Coordination (helper_modules/agent_coordinator.py)
**Your Task**: Complete the AgentCoordinator class for intelligent multi-tool orchestration

**Implementation Areas**:
- Complete `_configure_settings()`: Set up LLM and embedding models with Vocareum compatibility
- Complete `_create_tools()`: Initialize document and function tools using helper modules
- Complete `_route_query()`: Implement intelligent LLM-based tool routing
- Complete `query()`: Main query processing with multi-tool coordination and result synthesis

**Key Learning Goals**:
- LLM-based intelligent tool routing and selection
- Multi-tool coordination and result synthesis
- Automatic PII detection and protection workflow
- Response formatting from multiple data sources

**What's Provided**:
- Complete class structure with helper methods
- Tool management and status tracking
- Error handling framework
- PII field detection patterns

**Test Your Work**: Run the agent coordinator test to validate routing and synthesis

### Step 4: Validation & Testing (financial_agent_walkthrough.ipynb)
**Your Task**: Once you complete the script directory, run this comprehensive walkthrough

**Testing Scenarios**:
- Individual tool functionality verification
- Multi-tool coordination examples
- PII protection validation  
- Complex financial analysis workflows

**What It Provides**:
- Complete testing framework for your implementations
- Example queries demonstrating system capabilities
- Performance validation and debugging guidance

## 📚 Learning Checkpoints

**Checkpoint 1**: Script directory foundation (helper_modules/)
- Complete `document_tools.py`: Each document tool can answer company-specific questions
- Complete `function_tools.py`: SQL tool generates valid queries, market data tool fetches prices, PII tool masks information  
- Complete `agent_coordinator.py`: Router correctly selects tools and synthesizes multi-source results

**Checkpoint 2**: Complete integration and testing
- Run the walkthrough notebook to validate your script implementations
- Verify tool coordination works across multiple data sources
- Confirm PII protection operates correctly during queries
- Demonstrate sophisticated multi-tool query capabilities

## 🎓 Success Criteria

By completion, your agent should handle queries like:
- "What are Apple's main business risks according to their 10-K filing?"
- "Show me customers who own Tesla stock and current TSLA price"
- "Compare my Google customers' holdings with GOOGL's revenue segments"
- "Analyze Tesla: customer holdings, stock price, and supply chain risks"

## 📖 Additional Resources

- [LlamaIndex Documentation](https://docs.llamaindex.ai/)
- [OpenAI API Reference](https://platform.openai.com/docs/)
- [Yahoo Finance API](https://pypi.org/project/yfinance/)
- [SQLite Documentation](https://www.sqlite.org/docs.html)

## 🚀 Ready to Build?

Start with the **script directory** (`helper_modules/`) and work through each component systematically:

1. **Begin with `document_tools.py`** - Foundation RAG systems for document analysis
2. **Continue to `function_tools.py`** - Database and market data integration  
3. **Complete `agent_coordinator.py`** - Multi-tool orchestration and routing
4. **Test with `financial_agent_walkthrough.ipynb`** - Comprehensive validation of your script implementations

The provided database, documents, and test frameworks give you a solid foundation to build upon!

**Remember**: Focus on understanding how each script component contributes to multi-tool coordination and agentic AI principles. The `# YOUR CODE HERE` sections guide you through implementing sophisticated AI agent patterns.


---

# Implementation Summary (completed project)

All TODO / "YOUR CODE HERE" sections are implemented; no placeholders remain.

## Architecture

~~~
helper_modules/
├── fintool_config.py     Shared config: api_base (OPENAI_API_BASE -> Vocareum default), model names,
│                         TTLCache, CircuitBreaker, retry_call
├── document_tools.py     DocumentToolsManager: PDF -> chunks (SentenceSplitter) -> VectorStoreIndex ->
│                         QueryEngineTool per company ({SYMBOL}_10k_filing_tool); index cache per session
├── function_tools.py     FunctionToolsManager: database_query_tool (NL->SQL, 3 attempts with error feedback,
│                         read-only), finance_market_search_tool (yfinance -> Yahoo chart API -> local DB
│                         fallback, 60 s cache, circuit breaker), pii_protection_tool (column based masking)
└── agent_coordinator.py  AgentCoordinator: LLM routing (JSON tool indices, keyword fallback), parallel tool
                          execution, automatic PII protection of database results, LLM synthesis for
                          multi-tool answers (single tool answers are passed through unchanged), metrics
~~~

Tool flow for a query: **route** (LLM chooses tools using the routing guidelines) -> **execute** (in parallel when
several) -> **PII protection** (database results with PII columns are masked automatically) ->
**single tool: return as is / several tools: LLM synthesis**.

PII masks: email `abc@gmail.com -> ***@gmail.com`, phone `123-456-7890 -> ***-***-7890`, first/last name `John -> ****`,
address `-> *** (address masked)`, SSN `-> ***-**-6789`, plus a notice listing the masked fields. Detection is by column name, with
content patterns (email / SSN / phone) as a safety net. If masking fails the raw data is withheld (fail closed).

## Vocareum / OpenAI configuration

* `OPENAI_API_KEY` is read from the environment / `.env` (git-ignored) - it is never hard-coded, logged or printed.
* `api_base` is passed to both `OpenAI()` and `OpenAIEmbedding()` in all three modules: `OPENAI_API_BASE` if set, otherwise
  `https://openai.vocareum.com/v1` (a regular `sk-` key without override uses the standard OpenAI endpoint).
* Models: `gpt-4o-mini` (temperature 0) by default and `text-embedding-ada-002`. `gpt-4o-mini` is the default because
  Udacity's Vocareum proxy rejects `gpt-3.5-turbo` for current keys. Override the chat model with `LLM_MODEL=<model>`
  in the environment / `.env` - no code change needed.

## Testing

~~~bash
python data/build_database.py                      # once: creates data/financial.db
python tests/test_vocareum_setup_for_llama_index.py
python tests/test_document_tools.py
python tests/test_function_tools.py
python tests/test_agent_coordinator.py
python -m pytest tests -v                          # everything, incl. tests/test_fintool_rubric.py
~~~

* `tests/test_fintool_rubric.py` has one test class per rubric section (documents, SQL, market, PII, coordinator, integration,
  best practices) and also executes the walkthrough notebook.
* Without `OPENAI_API_KEY` the suite starts `tests/mock_openai_server.py` (a local OpenAI-compatible server) automatically.
  With a real Vocareum key the same tests run live (mock-specific assertions are skipped).
  Force the mock with `FINTOOL_USE_MOCK=1`; test the live Yahoo API with `FINTOOL_LIVE_MARKET=1`.
* Notes on the provided test scripts: `FunctionTool.call()` returns a `ToolOutput` object, so `test_function_tools.py` now uses
  `str(result).lower()`; the stray docstring fragment that made that file a SyntaxError was repaired; the Vocareum
  setup test now adds the project root and `helper_modules/` to `sys.path`.

## Notebook

`financial_agent_walkthrough.ipynb` runs top to bottom (document, database, market, PII, dual and triple tool demos).
Run it from this directory (`starter_code/`) so `data/` is found. The committed notebook is the **live-executed** version:
all 14 code cells were executed top to bottom against the live Vocareum endpoint (`gpt-4o-mini`) with no errors, and it
contains no API keys. The console log of that live run is in [`artifacts/live_stdout.log`](artifacts/live_stdout.log).
