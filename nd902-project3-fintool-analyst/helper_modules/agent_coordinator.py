"""
Agent Coordinator Module - Complete Financial Agent with Modular Architecture

This module provides the complete financial agent functionality with intelligent routing,
tool coordination, and backward compatibility. It replaces both modern_financial_agent.py
and financial_agent.py by providing all functionality in a single coordinated system.

Learning Objectives:
- Understand multi-tool coordination and intelligent routing
- Implement LLM-based decision making for tool selection
- Learn result synthesis from multiple data sources
- Build modular agent architecture
- Master PII protection in agent workflows

Key Features:
- Multi-tool coordination with intelligent (LLM) routing and a keyword fallback router
- Document analysis (10-K filings) for Apple, Google, Tesla
- Database queries with SQL auto-generation and automatic PII protection
- Real-time market data from Yahoo Finance
- Multi-tool synthesis with an LLM (single-tool answers are passed through unchanged)
- Parallel tool execution, per-query metrics, graceful degradation on tool failures
- Modular architecture using helper modules

Vocareum note:
    _configure_settings() passes api_base (OPENAI_API_BASE, defaulting to
    https://openai.vocareum.com/v1) to OpenAI() and OpenAIEmbedding().
"""

import os
import re
import json
import time
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Any, Tuple, Optional
from pathlib import Path

# LlamaIndex imports
from llama_index.core import Settings
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# Environment setup
from dotenv import load_dotenv
load_dotenv()

# Shared configuration + PII helpers (package import first, top-level import as fallback)
try:
    from .fintool_config import resolve_api_base, get_llm_model, get_embedding_model
    from .function_tools import pii_type_for_column, parse_column_names
except ImportError:  # pragma: no cover - when helper_modules/ itself is on sys.path
    from fintool_config import resolve_api_base, get_llm_model, get_embedding_model
    from function_tools import pii_type_for_column, parse_column_names

# Configure logging
logging.basicConfig(level=logging.WARNING, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# Keyword vocabularies for the fallback (non-LLM) router
DOCUMENT_KEYWORDS = ("10-k", "10k", "filing", "annual report", "risk factor", "risks", "business segment",
                     "segment", "strategy", "competition", "competitor", "supply chain", "products",
                     "services", "revenue source", "revenue sources", "how do they generate", "md&a",
                     "legal proceeding", "operations", "business model", "business", "main revenue")
DATABASE_KEYWORDS = ("customer", "client", "portfolio", "holding", "holdings", "own ", "owns", "our ",
                     "database", "investment profile", "risk tolerance", "account balance", "who owns",
                     "email", "phone", "pii", "sensitive", "personal")
MARKET_KEYWORDS = ("price", "stock price", "trading", "volume", "quote", "market cap", "performance",
                   "current stock", "share price", "market data", "ticker", "live", "stock prices")
COMPANY_KEYWORDS = {"AAPL": ("apple", "aapl", "iphone"),
                    "GOOGL": ("google", "alphabet", "googl"),
                    "TSLA": ("tesla", "tsla")}


class AgentCoordinator:
    """
    Complete Financial Agent with Dynamic Multi-Tool Coordination

    This class combines the functionality of the original modern_financial_agent.py
    and financial_agent.py into a single coordinated system using modular architecture.

    Architecture:
    - Document Tools (3): Individual SEC 10-K filing analysis for Apple, Google, Tesla
    - Function Tools (3): Database SQL queries, real-time market data, PII protection
    - Intelligent Routing: LLM-based tool selection and result synthesis
    - Backward Compatibility: Works with existing notebooks and code
    """

    def __init__(self, companies: List[str] = None, verbose: bool = False):
        """
        Initialize the complete financial agent with modular architecture.

        Args:
            companies: List of company symbols (default: ["AAPL", "GOOGL", "TSLA"])
            verbose: Whether to show detailed operation information
        """
        self.companies = companies if companies is not None else ["AAPL", "GOOGL", "TSLA"]
        self.verbose = verbose
        self.project_root = Path.cwd()  # Use current working directory

        # Company metadata
        self.company_info = {
            "AAPL": {"name": "Apple Inc.", "sector": "Technology"},
            "GOOGL": {"name": "Alphabet Inc.", "sector": "Technology"},
            "TSLA": {"name": "Tesla Inc.", "sector": "Automotive"}
        }

        # Storage for tools and engines
        self.document_tools = []
        self.function_tools = []
        self.llm = None

        # Usage metrics (queries, tool usage, routing fallbacks, PII applications, latency)
        self.metrics = {"queries": 0, "tool_calls": {}, "routing_fallbacks": 0,
                        "pii_protections": 0, "tool_errors": 0, "total_seconds": 0.0}

        self._configure_settings()

        # Don't auto-initialize tools - create them lazily when first needed
        self._tools_initialized = False

        if self.verbose:
            print("✅ Financial Agent Coordinator Initialized")
            print(f"   Companies: {self.companies}")
            print(f"   Tools will be created automatically when first query is made")

    def _configure_settings(self):
        """Configure LlamaIndex settings with Vocareum API compatibility

        - OpenAI LLM "gpt-3.5-turbo" (temperature=0) used for routing and synthesis
        - OpenAIEmbedding "text-embedding-ada-002"
        - api_base: OPENAI_API_BASE environment variable, defaulting to the Vocareum
          endpoint https://openai.vocareum.com/v1 (required by LlamaIndex on Vocareum)
        - Sets Settings.llm / Settings.embed_model and stores the LLM in self.llm
        """
        # api_base = os.getenv("OPENAI_API_BASE", "https://openai.vocareum.com/v1")
        api_base = resolve_api_base()
        llm_model = get_llm_model()
        embed_model = get_embedding_model()

        self.llm = OpenAI(model=llm_model, temperature=0, api_base=api_base)
        Settings.llm = self.llm
        Settings.embed_model = OpenAIEmbedding(model=embed_model, api_base=api_base)

        self.api_base = api_base
        if self.verbose:
            print(f"   🔧 Coordinator LLM: {llm_model}, embeddings: {embed_model}, "
                  f"api_base={api_base or 'OpenAI default'}")

    def setup(self, document_tools: List = None, function_tools: List = None):
        """
        Setup all components using the modular architecture.

        Args:
            document_tools: Optional pre-created document tools
            function_tools: Optional pre-created function tools

        This method initializes all tools and sets up the routing system.
        If tools are not provided, they will be created automatically.
        """
        if self.verbose:
            print("🔧 Setting up Advanced Financial Agent (Modular Architecture)...")

        try:
            if document_tools is not None and function_tools is not None:
                # Use provided tools
                self.document_tools = document_tools
                self.function_tools = function_tools
            else:
                # Create tools automatically
                self._create_tools()

            self._tools_initialized = True

            if self.verbose:
                status = self.get_status()
                print(f"✅ Setup complete: {status['document_tools']} document tools, {status['function_tools']} function tools")
                print(f"🎯 System ready: {'✅' if status['ready'] else '❌'}")

        except Exception as e:
            logger.error(f"Setup failed: {e}")
            if self.verbose:
                print(f"❌ Setup failed: {e}")

    def _create_tools(self):
        """Create all tools automatically using helper modules

        Uses DocumentToolsManager (3 QueryEngineTools: one per 10-K) and
        FunctionToolsManager (database, market, PII FunctionTools) and stores the
        results in self.document_tools and self.function_tools.  The two groups are built
        independently so a failure in one (e.g. embeddings API down) does not prevent
        the other from working.
        """
        try:
            from .document_tools import DocumentToolsManager
            from .function_tools import FunctionToolsManager
        except ImportError:  # pragma: no cover - when helper_modules/ itself is on sys.path
            from document_tools import DocumentToolsManager
            from function_tools import FunctionToolsManager

        # Function tools first: cheap and never needs embeddings
        try:
            self.function_manager = FunctionToolsManager(verbose=self.verbose)
            self.function_tools = self.function_manager.create_function_tools()
        except Exception as e:
            logger.error(f"Function tools creation failed: {e}")
            if self.verbose:
                print(f"❌ Function tools creation failed: {e}")

        # Document tools: builds the vector indices (embedding calls)
        try:
            self.document_manager = DocumentToolsManager(companies=self.companies, verbose=self.verbose)
            self.document_tools = self.document_manager.build_document_tools()
        except Exception as e:
            logger.error(f"Document tools creation failed: {e}")
            if self.verbose:
                print(f"❌ Document tools creation failed: {e}")

        # The managers each (re)configure Settings; make sure the coordinator's LLM wins
        Settings.llm = self.llm

    # ----------------------------------------------------------------------------------
    # PII protection coordination
    # ----------------------------------------------------------------------------------
    def _check_and_apply_pii_protection(self, tool_name: str, result: str) -> str:
        """Check if database results need PII protection and apply it automatically

        This method automatically detects when database queries return sensitive information
        and applies appropriate PII protection using the PII protection tool from function_tools.

        Args:
            tool_name: Name of the tool that generated the result
            result: Raw result string from the tool

        Returns:
            Protected result string with PII masked if necessary
        """

        # Only apply to database query results
        if "database_query_tool" not in tool_name:
            return result

        # Check if result contains column information
        if "COLUMNS:" not in result:
            return result

        # Extract column names from the "COLUMNS: [...]" line
        match = re.search(r"COLUMNS:\s*(\[.*?\])", result, re.DOTALL)
        if not match:
            return result
        columns = parse_column_names(match.group(1))

        # Detect PII fields using _detect_pii_fields()
        pii_fields = self._detect_pii_fields(columns)
        if not pii_fields:
            return result  # nothing sensitive -> no protection overhead

        # Find and use the pii_protection_tool
        pii_tool = next((t for t in self.function_tools if t.metadata.name == "pii_protection_tool"), None)
        if pii_tool is None:
            logger.warning("PII detected (%s) but pii_protection_tool is not available", sorted(pii_fields))
            return ("⚠️ PII protection tool unavailable - sensitive columns detected "
                    f"({', '.join(sorted(pii_fields))}); raw results withheld for privacy.")

        try:
            if self.verbose:
                print(f"   🔒 PII fields detected: {sorted(pii_fields)} -> applying pii_protection_tool")
            protected = str(pii_tool.fn(result, str(columns)))
            self.metrics["pii_protections"] += 1
            return protected
        except Exception as e:  # fail closed: never leak raw PII if masking breaks
            logger.error(f"PII protection failed: {e}")
            return f"⚠️ PII protection failed ({e}); raw results withheld for privacy."

    def _detect_pii_fields(self, field_names: list) -> set:
        """Detect which fields contain PII based on field names

        This method identifies potentially sensitive database fields that need protection.

        Args:
            field_names: List of database column names

        Returns:
            Set of field names that contain PII (email, phone, first/last/customer names,
            address, SSN, date of birth, account numbers)
        """
        return {field for field in field_names if pii_type_for_column(field)}

    # ----------------------------------------------------------------------------------
    # Routing
    # ----------------------------------------------------------------------------------
    def _all_tools(self) -> List[Any]:
        """All tools the router may choose from (document + function tools)."""
        return list(self.document_tools) + list(self.function_tools)

    def _routable_tools(self) -> List[Any]:
        """Tools offered to the router. pii_protection_tool is applied automatically, not routed."""
        return [t for t in self._all_tools() if t.metadata.name != "pii_protection_tool"]

    def _simple_routing(self, query: str) -> List[Any]:
        """Keyword based fallback router (used when the LLM router fails). Returns tool objects."""
        q = f" {query.lower()} "
        tools = self._routable_tools()
        by_name = {t.metadata.name: t for t in tools}
        mentioned = [sym for sym, words in COMPANY_KEYWORDS.items() if any(w in q for w in words)]
        wants_docs = any(k in q for k in DOCUMENT_KEYWORDS)
        wants_db = any(k in q for k in DATABASE_KEYWORDS)
        wants_market = any(k in q for k in MARKET_KEYWORDS)

        selected: List[Any] = []
        if wants_docs or (mentioned and not (wants_db or wants_market)):
            for sym in (mentioned or self.companies):
                tool = by_name.get(f"{sym}_10k_filing_tool")
                if tool is not None:
                    selected.append(tool)
        if wants_db and "database_query_tool" in by_name:
            selected.append(by_name["database_query_tool"])
        if wants_market and "finance_market_search_tool" in by_name:
            selected.append(by_name["finance_market_search_tool"])
        if not selected:
            # Safe default: customer/internal data lives in the database
            default = by_name.get("database_query_tool")
            if default is not None:
                selected.append(default)
        return selected

    def _build_routing_prompt(self, query: str, tools: List[Any]) -> str:
        """Prompt that lists the tools, the routing guidelines and the required answer format."""
        tool_lines = "\n".join(f"{i}. {t.metadata.name}: {t.metadata.description}" for i, t in enumerate(tools))
        return f"""You are the routing component of a financial analyst agent. Choose which tools are needed to answer the user's query.

AVAILABLE TOOLS:
{tool_lines}

ROUTING GUIDELINES:
- Customer, client, portfolio, holdings, "who owns", investment profile or internal data -> database_query_tool
- Current stock price, trading volume, price change or live market information -> finance_market_search_tool
- A company's business, segments, revenue sources, risk factors, strategy, competition or supply chain
  according to its SEC 10-K filing -> the matching company tool (AAPL_10k_filing_tool, GOOGL_10k_filing_tool, TSLA_10k_filing_tool)
- Select ALL tools needed for multi-part questions (e.g. 10-K facts + stock price + customer holdings), but no unnecessary ones
- Only select the 10-K tool of a company the query is about; never use an unrelated company's filing
- PII masking is applied automatically to database results - do not select any PII tool

USER QUERY: {query}

Respond with ONLY a JSON array of the tool numbers to use, for example [0, 3]. No explanation."""

    @staticmethod
    def _parse_tool_indices(text: str, count: int) -> List[int]:
        """Parse an LLM routing answer like '[0, 3]' or 'tools 0 and 3' into valid unique indices."""
        match = re.search(r"\[[^\]]*\]", text)
        candidates: List[int] = []
        if match:
            try:
                candidates = [int(x) for x in json.loads(match.group())]
            except (ValueError, TypeError):
                candidates = [int(x) for x in re.findall(r"\d+", match.group())]
        else:
            candidates = [int(x) for x in re.findall(r"\d+", text)]
        indices: List[int] = []
        for i in candidates:
            if 0 <= i < count and i not in indices:
                indices.append(i)
        return indices

    def _intelligent_routing(self, query: str) -> List[Any]:
        """LLM based router. Returns the selected tool objects (raises if the LLM answer is unusable)."""
        tools = self._routable_tools()
        if not tools:
            return []
        if self.llm is None:
            raise RuntimeError("LLM not configured")
        response = self.llm.complete(self._build_routing_prompt(query, tools))
        indices = self._parse_tool_indices(str(response), len(tools))
        if not indices:
            raise ValueError(f"Router returned no valid tool indices: {str(response)[:80]!r}")
        return [tools[i] for i in indices]

    @staticmethod
    def _run_tool(tool: Any, query: str) -> str:
        """Run one tool and return its answer as a string."""
        if hasattr(tool, "query_engine"):              # QueryEngineTool (10-K RAG)
            return str(tool.query_engine.query(query))
        if hasattr(tool, "fn") and tool.fn is not None:  # FunctionTool
            return str(tool.fn(query))
        return str(tool.call(query))

    def _execute_tool(self, tool: Any, query: str) -> Tuple[str, str, Any]:
        """Execute one tool with error handling, metrics and automatic PII protection."""
        name = tool.metadata.name
        started = time.time()
        try:
            result = self._run_tool(tool, query)
            result = self._check_and_apply_pii_protection(name, result)
        except Exception as e:
            self.metrics["tool_errors"] += 1
            logger.error(f"Tool {name} failed: {e}")
            result = f"Tool {name} could not answer ({type(e).__name__}: {e})"
        self.metrics["tool_calls"][name] = self.metrics["tool_calls"].get(name, 0) + 1
        if self.verbose:
            print(f"   ⏱️ {name} finished in {time.time() - started:.1f}s")
        return (name, tool.metadata.description, result)

    def _route_query(self, query: str) -> List[Tuple[str, str, Any]]:
        """Use LLM to intelligently route query to appropriate tools

        This method analyzes the user's query and determines which tools are needed
        to provide a complete answer, then executes those tools and returns results.

        Args:
            query: User's natural language query

        Returns:
            List of tuples: (tool_name, tool_description, result)
        """
        # 1-2. Descriptions of all tools + LLM routing prompt are built in _intelligent_routing
        if not self._all_tools():
            if self.verbose:
                print("   ⚠️ No tools available for routing")
            return []

        # 3-4. LLM decides; fall back to keyword routing if the LLM is unavailable/unparseable
        try:
            selected = self._intelligent_routing(query)
            if self.verbose:
                print(f"   🧭 LLM routing selected: {[t.metadata.name for t in selected]}")
        except Exception as e:
            self.metrics["routing_fallbacks"] += 1
            logger.warning(f"LLM routing failed, using keyword routing: {e}")
            selected = self._simple_routing(query)
            if self.verbose:
                print(f"   ⚠️ LLM routing failed ({e}); keyword routing selected: "
                      f"{[t.metadata.name for t in selected]}")

        # 5-6. Execute the selected tools (in parallel when several) + PII protection per result
        if len(selected) > 1:
            with ThreadPoolExecutor(max_workers=len(selected)) as pool:
                return list(pool.map(lambda t: self._execute_tool(t, query), selected))
        return [self._execute_tool(t, query) for t in selected]

    # ----------------------------------------------------------------------------------
    # Synthesis + main entry point
    # ----------------------------------------------------------------------------------
    def _synthesize_results(self, question: str, results: List[Any]) -> str:
        """Combine results from several tools into one answer with the LLM.

        results items are (tool_name, description, result) tuples or {'tool':..., 'result':...} dicts.
        Falls back to a clearly sectioned concatenation if the LLM call fails.
        """
        sections = []
        for item in results:
            if isinstance(item, dict):
                name, content = item.get("tool", "tool"), item.get("result", "")
            else:
                name, content = item[0], item[2]
            sections.append((str(name), str(content)))
        joined = "\n\n".join(f"=== SOURCE: {name} ===\n{content}" for name, content in sections)

        prompt = f"""You are a senior financial analyst. Answer the user's question using ONLY the information gathered from the tools below.

QUESTION: {question}

TOOL RESULTS:
{joined}

INSTRUCTIONS:
- Combine the sources into one clear, well structured answer; mention which source (10-K filing, customer database, market data) each fact comes from.
- Use the exact numbers from the tool results; do not invent data. If a source did not contain something, say so.
- Keep any masked personal data (e.g. ***@example.com) masked and keep privacy notices. Never try to reveal masked values.
- Be concise and professional."""
        try:
            return str(self.llm.complete(prompt)).strip() or joined
        except Exception as e:
            logger.error(f"Synthesis failed: {e}")
            return f"(Automatic synthesis unavailable: {e})\n\n{joined}"

    def query(self, question: str, verbose: bool = None) -> str:
        """Process query with dynamic tool routing and result synthesis

        This is the main entry point for the financial agent. It handles:
        1. Tool routing and selection using LLM
        2. Multi-tool execution
        3. Result synthesis for comprehensive answers
        4. Automatic PII protection

        Args:
            question: User's financial question
            verbose: Whether to show detailed processing info

        Returns:
            Comprehensive answer synthesized from relevant tools
        """

        # Use instance verbose if parameter not provided
        if verbose is None:
            verbose = self.verbose

        # Ensure tools are initialized
        if not self._tools_initialized:
            self.setup()
            self._tools_initialized = True

        if verbose:
            print(f"🎯 Query: {question}")

        started = time.time()
        previous_verbose, self.verbose = self.verbose, verbose
        try:
            # 1. Route query to appropriate tools using _route_query()
            results = self._route_query(question)
        finally:
            self.verbose = previous_verbose
        self.metrics["queries"] += 1

        if not results:
            return ("I could not find any available tool to answer this question. "
                    "Check that the data files and API key are configured (see get_status()).")

        # 2. Display tool selection info if verbose
        if verbose:
            print(f"🛠️ Tools used: {[name for name, _desc, _res in results]}")

        # 3. If single tool result, return it directly
        if len(results) == 1:
            answer = str(results[0][2])
        else:
            # 4. If multiple tool results, synthesize using LLM
            if verbose:
                print("🧩 Synthesizing results from multiple tools...")
            answer = self._synthesize_results(question, results)

        self.metrics["total_seconds"] += time.time() - started
        # 5. Return comprehensive answer
        return answer

    def list_available_tools(self) -> List[Dict[str, str]]:
        """List every tool (name, type, description) for display / debugging."""
        listing = []
        for tool in self.document_tools:
            listing.append({"name": tool.metadata.name, "type": "document", "description": tool.metadata.description})
        for tool in self.function_tools:
            listing.append({"name": tool.metadata.name, "type": "function", "description": tool.metadata.description})
        return listing

    def get_available_tools(self) -> Dict[str, Any]:
        """
        Get information about available tools with full compatibility.

        Returns:
            Dictionary with comprehensive tool information
        """
        return {
            "document_tools": ["apple", "google", "tesla"] if len(self.document_tools) >= 3 else [],
            "function_tools": ["sql", "market", "pii"] if len(self.function_tools) >= 3 else [],
            "total_tools": len(self.document_tools) + len(self.function_tools),
            "document_tool_count": len(self.document_tools),
            "function_tool_count": len(self.function_tools)
        }

    def get_status(self) -> Dict[str, Any]:
        """
        Get comprehensive agent status with full compatibility.

        Returns:
            Dictionary with detailed status information
        """
        tool_count = len(self.document_tools) + len(self.function_tools)
        system_ready = len(self.document_tools) >= 3 and len(self.function_tools) >= 3

        return {
            "companies": self.companies,
            "document_tools": len(self.document_tools),
            "function_tools": len(self.function_tools),
            "total_tools": tool_count,
            "ready": system_ready,
            "architecture": "modular",
            "coordinator_ready": system_ready,
            "available_companies": ['AAPL', 'GOOGL', 'TSLA'],
            "capabilities": [
                "Document analysis (10-K filings)",
                "Database queries (customer portfolios)",
                "Real-time market data",
                "PII protection",
                "Multi-tool coordination",
                "Intelligent routing"
            ],
            "system_ready": system_ready,
            "metrics": dict(self.metrics)
        }
