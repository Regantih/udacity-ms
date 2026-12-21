"""
Function Tools Module - Database queries, market data, and PII protection

This module provides function-based tools for SQL generation, market data retrieval,
and PII protection. These are the core business logic tools that enable the agent
to access database information and current market data.

Learning Objectives:
- Understand function tool creation with LlamaIndex
- Implement database querying with SQL generation
- Create market data retrieval tools
- Build PII protection mechanisms
- Learn about real-time API integration

Key Concepts:
1. FunctionTool Creation: Wrap Python functions as LlamaIndex tools
2. SQL Generation: Use LLM to generate SQL from natural language
3. Database Operations: Execute SQL queries and format results
4. API Integration: Fetch real-time market data (yfinance / Yahoo Finance chart API)
5. PII Protection: Automatically mask sensitive information

Tools created by FunctionToolsManager.create_function_tools():
    database_query_tool        natural language -> SQL (with retry) -> formatted rows + COLUMNS line
    finance_market_search_tool live quotes with caching, circuit breaker and DB fallback
    pii_protection_tool        column-aware masking of emails, phones, names, addresses, SSNs

Vocareum note:
    _configure_settings() passes api_base (OPENAI_API_BASE, defaulting to
    https://openai.vocareum.com/v1) to OpenAI() and OpenAIEmbedding().
"""

import ast
import logging
import os
import re
import sqlite3
import random
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# LlamaIndex imports
from llama_index.core import Settings
from llama_index.core.tools import FunctionTool
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# Environment setup
from dotenv import load_dotenv
load_dotenv()

# Shared configuration (works both as package import and as top-level module import)
try:
    from .fintool_config import (resolve_api_base, get_llm_model, get_embedding_model,
                                 TTLCache, CircuitBreaker, retry_call)
except ImportError:  # pragma: no cover - when helper_modules/ itself is on sys.path
    from fintool_config import (resolve_api_base, get_llm_model, get_embedding_model,
                                TTLCache, CircuitBreaker, retry_call)

# Configure logging
logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

# Natural-language company names / tickers -> ticker symbol (market data tool)
COMPANY_SYMBOLS: Dict[str, str] = {
    "apple": "AAPL", "aapl": "AAPL", "iphone": "AAPL", "macbook": "AAPL",
    "google": "GOOGL", "alphabet": "GOOGL", "googl": "GOOGL", "goog": "GOOGL", "youtube": "GOOGL",
    "tesla": "TSLA", "tsla": "TSLA", "cybertruck": "TSLA",
    "microsoft": "MSFT", "msft": "MSFT",
    "amazon": "AMZN", "amzn": "AMZN",
    "nvidia": "NVDA", "nvda": "NVDA",
    "meta": "META", "facebook": "META",
}
COMPANY_NAMES: Dict[str, str] = {
    "AAPL": "Apple Inc.", "GOOGL": "Alphabet Inc.", "TSLA": "Tesla Inc.",
    "MSFT": "Microsoft Corp.", "AMZN": "Amazon.com Inc.", "NVDA": "NVIDIA Corp.", "META": "Meta Platforms Inc.",
}
DEFAULT_SYMBOLS = ["AAPL", "GOOGL", "TSLA"]

# Statements that must never be executed by the NL->SQL tool (read-only guard)
FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|truncate|reindex)\b",
    re.IGNORECASE)

MAX_SQL_ATTEMPTS = 3          # initial attempt + 2 retries with error feedback
MAX_RESULT_ROWS = 50          # keep tool output compact for the LLM

# PII column patterns (checked in order, first match wins) -> masking type
PII_COLUMN_PATTERNS: List[Tuple[str, List[str]]] = [
    ("email", ["email", "e_mail"]),
    ("ssn", ["ssn", "social_security", "social_sec", "tax_id", "taxpayer"]),
    ("phone", ["phone", "mobile", "cell", "fax", "telephone"]),
    ("first_name", ["first_name", "firstname", "fname", "given_name", "forename"]),
    ("last_name", ["last_name", "lastname", "lname", "surname", "family_name"]),
    ("name", ["customer_name", "full_name", "client_name", "contact_name", "person_name",
              "account_holder", "holder_name", "owner_name"]),
    ("address", ["address", "street", "zip", "postal", "postcode"]),
    ("dob", ["date_of_birth", "birth_date", "birthdate", "dob"]),
    ("account", ["account_number", "account_no", "acct_number", "iban", "card_number", "routing"]),
]

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
PHONE_RE = re.compile(r"(?<![\d.])(?:\+?1[-.\s]?)?(?:\(\d{3}\)\s?|\d{3}[-.\s])?\d{3}[-.\s]\d{4}(?!\d)")
NAME_LABEL_RE = re.compile(r"(\b(?:Customer|Client|Name|Full Name)\s*[:=]\s*)([A-Z][a-zA-Z'\-]+(?:\s+[A-Z][a-zA-Z'\-]+){0,2})")


def pii_type_for_column(column: str) -> Optional[str]:
    """Return the PII category of a column name (email, phone, ...) or None if not PII."""
    col = str(column).strip().strip("'\"").lower()
    for pii_type, patterns in PII_COLUMN_PATTERNS:
        if any(p in col for p in patterns):
            return pii_type
    return None


def mask_digits_keep_last4(value: str) -> str:
    """Mask a phone-like string: every digit group becomes *** except the last 4 digits.

    123-456-7890 -> ***-***-7890,   555-1234 -> ***-1234,   (214) 555-0123 -> (***) ***-0123
    """
    groups = list(re.finditer(r"\d+", value))
    if not groups:
        return "*" * len(value)
    out, last_idx = [], len(groups) - 1
    pos = 0
    for i, m in enumerate(groups):
        out.append(value[pos:m.start()])
        digits = m.group()
        if i == last_idx:
            out.append("*" * max(len(digits) - 4, 0) + digits[-4:] if len(digits) > 4 else digits)
        else:
            out.append("***")
        pos = m.end()
    out.append(value[pos:])
    return "".join(out)


def mask_value_by_type(pii_type: str, value: Any) -> str:
    """Apply the masking strategy that fits the PII type (pure function, easy to unit test).

    email      abc@gmail.com    -> ***@gmail.com
    phone      123-456-7890     -> ***-***-7890
    first/last John             -> ****            (one * per character)
    name       John Doe         -> **** ***
    address    12 Main St       -> *** (address masked)
    ssn        123-45-6789      -> ***-**-6789
    dob        1990-05-17       -> ****-**-**
    account    1234567890       -> ******7890
    """
    if value is None:
        return "None"
    text = str(value)
    if "*" in text and pii_type in ("email", "phone", "ssn", "dob", "account", "first_name", "last_name", "name"):
        return text  # already masked - keeps the tool idempotent
    if pii_type == "email":
        if "@" in text:
            return "***@" + text.split("@", 1)[1]
        return "***"
    if pii_type == "phone":
        return mask_digits_keep_last4(text)
    if pii_type in ("first_name", "last_name"):
        return "*" * max(len(text), 4)
    if pii_type == "name":
        return " ".join("*" * max(len(w), 4) for w in text.split()) or "****"
    if pii_type == "address":
        return "*** (address masked)"
    if pii_type == "ssn":
        digits = re.sub(r"\D", "", text)
        return "***-**-" + digits[-4:] if len(digits) >= 4 else "***-**-****"
    if pii_type == "dob":
        return re.sub(r"\d", "*", text)
    if pii_type == "account":
        digits = re.sub(r"\s", "", text)
        return "*" * max(len(digits) - 4, 0) + digits[-4:]
    return "*" * max(len(text), 4)


def parse_column_names(column_names: Any) -> List[str]:
    """Turn "['a', 'b']" / "a, b" / ['a', 'b'] into a clean list of column names."""
    if column_names is None:
        return []
    if isinstance(column_names, (list, tuple, set)):
        return [str(c).strip() for c in column_names]
    text = str(column_names).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return [str(c).strip() for c in parsed]
        if isinstance(parsed, str):
            text = parsed
    except (ValueError, SyntaxError):
        pass
    return [c.strip().strip("[]'\" ") for c in text.split(",") if c.strip().strip("[]'\" ")]


class FunctionToolsManager:
    """Manager for all function tools - Database, market data, and PII protection"""

    def __init__(self, verbose: bool = False):
        """Initialize function tools manager

        Args:
            verbose: Whether to print detailed progress information
        """
        self.verbose = verbose
        self.project_root = Path.cwd()
        self.db_path = self.project_root / "data" / "financial.db"

        # LLM used for SQL generation (set in _configure_settings)
        self.llm = None

        # Resilience helpers for the market data tool (cache quotes 60s, trip after 3 failures)
        self.market_cache = TTLCache(ttl_seconds=60)
        self.market_breaker = CircuitBreaker(failure_threshold=3, reset_seconds=60)

        # Lightweight usage metrics (shown in coordinator status / notebooks)
        self.metrics = {"db_queries": 0, "db_retries": 0, "db_failures": 0,
                        "market_requests": 0, "market_cache_hits": 0, "market_fallbacks": 0,
                        "pii_fields_masked": 0}

        # Database schema for SQL generation
        self.db_schema = self._get_database_schema()

        # Storage for tools
        self.function_tools = []

        self._configure_settings()

        if self.verbose:
            print("✅ Function Tools Manager Initialized")

    def _configure_settings(self):
        """Configure LlamaIndex settings (Vocareum compatible)

        - LLM: OpenAI "gpt-3.5-turbo", temperature=0, stored in self.llm for SQL generation
        - Embeddings: OpenAI "text-embedding-ada-002"
        - Both receive api_base: the OPENAI_API_BASE environment variable, defaulting to
          the Vocareum endpoint https://openai.vocareum.com/v1
        - Settings.llm / Settings.embed_model are set globally, like in document_tools.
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
            print(f"   🔧 Function tools LLM: {llm_model}, api_base={api_base or 'OpenAI default'}")

    # ----------------------------------------------------------------------------------
    # Schema
    # ----------------------------------------------------------------------------------
    def _get_database_schema(self) -> str:
        """Get enhanced database schema with relationships for SQL generation

        The table/column list is introspected from the real SQLite file (so the prompt can
        never drift from the database) and combined with relationship hints and example
        joins that help the LLM generate better SQL.

        Returns:
            String containing detailed database schema with table relationships
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Get table names to verify database connection
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
            tables = [row[0] for row in cursor.fetchall()]
            if not tables:
                conn.close()
                return "Schema error: database contains no tables. Run data/build_database.py first."

            lines = ["Enhanced Database Schema with Relationships (SQLite):", ""]
            for table in tables:
                cursor.execute(f"PRAGMA table_info({table})")
                cols = cursor.fetchall()
                cursor.execute(f"SELECT COUNT(*) FROM {table}")
                count = cursor.fetchone()[0]
                lines.append(f"TABLE: {table} ({count} rows)")
                for _cid, name, ctype, notnull, _default, pk in cols:
                    flags = []
                    if pk:
                        flags.append("PRIMARY KEY")
                    if name.endswith("_id"):
                        flags.append(f"FOREIGN KEY -> {name[:-3]}s.id")
                    if name == "symbol" and table != "companies":
                        flags.append("FOREIGN KEY -> companies.symbol")
                    lines.append(f"- {name} ({ctype or 'TEXT'}{', ' + ', '.join(flags) if flags else ''})")
                lines.append("")
            conn.close()

            lines.append("""COMMON QUERY PATTERNS & JOINS:

1. Customer holdings with names:
   SELECT c.first_name, c.last_name, ph.symbol, ph.shares, ph.current_value
   FROM customers c
   JOIN portfolio_holdings ph ON c.id = ph.customer_id

2. Holdings with company information:
   SELECT ph.symbol, co.name, ph.shares, ph.current_value, co.sector
   FROM portfolio_holdings ph
   JOIN companies co ON ph.symbol = co.symbol

3. Holdings with the LATEST market price (market_data has one row per symbol per day):
   SELECT ph.symbol, ph.shares, ph.current_value, md.close_price
   FROM portfolio_holdings ph
   JOIN market_data md ON ph.symbol = md.symbol
   WHERE md.date = (SELECT MAX(date) FROM market_data WHERE symbol = ph.symbol)

4. Complete customer portfolio view:
   SELECT c.first_name, c.last_name, co.name, ph.shares, ph.current_value, co.sector
   FROM customers c
   JOIN portfolio_holdings ph ON c.id = ph.customer_id
   JOIN companies co ON ph.symbol = co.symbol

5. Aggregation: customers per investment profile
   SELECT investment_profile, COUNT(*) AS customer_count, AVG(total_portfolio_value) AS avg_portfolio_value
   FROM customers GROUP BY investment_profile

KEY TIPS:
- Use LIKE '%Tesla%' or LIKE '%Apple%' for company name searches
- Use symbol = 'TSLA', 'AAPL', 'GOOGL' for exact stock matches
- JOIN portfolio_holdings with customers to get customer names
- JOIN with companies to get full company names and sectors
- JOIN with market_data (latest date only) to get current prices and volumes
- Only SELECT statements are allowed (read-only database access)
""")
            return "\n".join(lines)

        except Exception as e:
            return f"Schema error: {e}\n\nFallback basic schema available."

    # ----------------------------------------------------------------------------------
    # 1. Database tool logic (natural language -> SQL -> rows)
    # ----------------------------------------------------------------------------------
    @staticmethod
    def clean_sql(raw_sql: str) -> str:
        """Strip markdown fences / prose from an LLM answer and keep the first statement."""
        sql = str(raw_sql or "").strip()
        fence = chr(96) * 3  # markdown code fence
        fenced = re.search(fence + r"(?:sql)?\s*(.*?)" + fence, sql, re.IGNORECASE | re.DOTALL)
        if fenced:
            sql = fenced.group(1).strip()
        # Drop any prose before the first SELECT/WITH
        start = re.search(r"\b(select|with)\b", sql, re.IGNORECASE)
        if start:
            sql = sql[start.start():]
        # Keep only the first statement
        sql = sql.split(";")[0].strip()
        return sql

    def generate_sql(self, query_text: str, error_context: str = None) -> str:
        """Generate SQL query from natural language using LLM (error_context drives retries)"""
        prompt = f"""You are an expert SQLite analyst. Convert the user's question into ONE valid SQLite SELECT statement.

{self.db_schema}

RULES:
- Return ONLY the SQL statement, no explanations and no markdown.
- Use only tables and columns that exist in the schema above.
- Use explicit JOINs when information lives in several tables; use GROUP BY for aggregations.
- Use LIKE for fuzzy text matching and exact symbols (e.g. symbol = 'TSLA') for stocks.
- Only read data (SELECT). Never modify the database.
"""
        if error_context:
            prompt += f"""
YOUR PREVIOUS ATTEMPT FAILED. Fix it.
{error_context}
"""
        prompt += f"""
QUESTION: {query_text}

SQL:"""
        response = self.llm.complete(prompt)
        return self.clean_sql(str(response))

    def execute_sql(self, sql_query: str) -> Tuple[bool, Optional[list], Optional[list], str]:
        """Execute SQL (read-only) and return (success, results, column_names, error)"""
        if not sql_query or not re.match(r"^\s*(select|with)\b", sql_query, re.IGNORECASE):
            return False, None, None, "Only SELECT statements are allowed"
        if FORBIDDEN_SQL.search(sql_query):
            return False, None, None, "Query contains a forbidden (non read-only) keyword"
        if not Path(self.db_path).exists():
            return False, None, None, f"Database not found at {self.db_path}. Run data/build_database.py first."
        conn = None
        try:
            # Open read-only so even a clever statement cannot change data
            conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
            cursor = conn.cursor()
            cursor.execute(sql_query)
            rows = cursor.fetchall()
            columns = [d[0] for d in cursor.description] if cursor.description else []
            return True, rows, columns, ""
        except Exception as e:
            return False, None, None, str(e)
        finally:
            if conn is not None:
                conn.close()

    @staticmethod
    def format_db_results(sql: str, rows: list, columns: list) -> str:
        """Format rows as dicts (one per line) followed by an explicit COLUMNS line."""
        lines = [f"SQL Query: {sql}", "Database Results:"]
        if not rows:
            lines.append("No rows returned.")
        for row in rows[:MAX_RESULT_ROWS]:
            lines.append(str(dict(zip(columns, row))))
        if len(rows) > MAX_RESULT_ROWS:
            lines.append(f"... showing first {MAX_RESULT_ROWS} of {len(rows)} rows")
        lines.append(f"COLUMNS: {columns}")
        return "\n".join(lines)

    def run_database_query(self, query: str) -> str:
        """Natural language -> SQL -> execute, retrying with the error as feedback."""
        self.metrics["db_queries"] += 1
        error_context, last_sql, last_error = None, "", ""
        for attempt in range(1, MAX_SQL_ATTEMPTS + 1):
            try:
                last_sql = self.generate_sql(query, error_context)
            except Exception as e:  # LLM/API failure
                last_error = f"SQL generation failed: {e}"
                logger.warning("SQL generation attempt %d failed: %s", attempt, e)
                break
            success, rows, columns, error = self.execute_sql(last_sql)
            if success:
                if self.verbose:
                    print(f"   💾 SQL (attempt {attempt}): {last_sql}")
                return self.format_db_results(last_sql, rows, columns)
            last_error = error
            self.metrics["db_retries"] += 1
            if self.verbose:
                print(f"   ⚠️ SQL attempt {attempt} failed: {error}")
            error_context = f"Previous SQL: {last_sql}\nDatabase error: {error}"
        self.metrics["db_failures"] += 1
        return (f"Database query failed after {MAX_SQL_ATTEMPTS} attempts.\n"
                f"Last SQL: {last_sql}\nLast database message: {last_error}")

    # ----------------------------------------------------------------------------------
    # 2. Market data tool logic
    # ----------------------------------------------------------------------------------
    @staticmethod
    def detect_symbols(query: str) -> List[str]:
        """Identify ticker symbols mentioned in a natural-language query (names or tickers)."""
        found: List[str] = []
        for token in re.findall(r"[A-Za-z]+", query or ""):
            symbol = COMPANY_SYMBOLS.get(token.lower())
            # single-word names like "meta" are ambiguous: only accept them when capitalised/upper
            if symbol and symbol not in found:
                found.append(symbol)
        return found

    def _fetch_yfinance(self, symbol: str) -> Dict[str, Any]:
        """Primary live source: yfinance (last 5 trading days -> price, previous close, volume, market cap)."""
        import yfinance as yf  # imported lazily so the rest of the module works without it
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="5d", timeout=10)
        if hist is None or len(hist) == 0:
            raise ValueError("no price history returned")
        price = float(hist["Close"].iloc[-1])
        prev = float(hist["Close"].iloc[-2]) if len(hist) > 1 else price
        volume = int(hist["Volume"].iloc[-1])
        market_cap = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")   # fast_info is deprecated in recent yfinance releases
                market_cap = ticker.fast_info.get("market_cap")
        except Exception:
            pass
        return {"price": price, "previous_close": prev, "volume": volume,
                "market_cap": market_cap, "source": "Yahoo Finance (yfinance)"}

    def _fetch_yahoo_chart(self, symbol: str) -> Dict[str, Any]:
        """Secondary live source: Yahoo Finance v8 chart REST API (used if yfinance fails)."""
        import requests
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        resp.raise_for_status()
        meta = resp.json()["chart"]["result"][0]["meta"]
        price = float(meta["regularMarketPrice"])
        prev = float(meta.get("chartPreviousClose") or meta.get("previousClose") or price)
        return {"price": price, "previous_close": prev, "volume": int(meta.get("regularMarketVolume") or 0),
                "market_cap": meta.get("marketCap"), "source": "Yahoo Finance chart API"}

    def _fetch_database_fallback(self, symbol: str) -> Dict[str, Any]:
        """Last recorded close from market_data (clearly labelled as NOT live)."""
        success, rows, _cols, error = self.execute_sql(
            f"SELECT close_price, volume, market_cap, date FROM market_data WHERE symbol = '{symbol}' "
            f"ORDER BY date DESC LIMIT 2")
        if not success or not rows:
            raise ValueError(error or "no fallback data in database")
        price, volume, market_cap, date = rows[0]
        prev = rows[1][0] if len(rows) > 1 else price
        return {"price": float(price), "previous_close": float(prev), "volume": int(volume or 0),
                "market_cap": market_cap, "source": f"local database (last recorded close on {date})",
                "fallback": True}

    def get_real_stock_data(self, symbol: str) -> Dict[str, Any]:
        """Fetch stock data for one symbol: cache -> yfinance -> Yahoo chart API -> database fallback.

        Returns a dict with success flag, price, previous_close, change, change_pct, volume ...
        """
        symbol = symbol.upper()
        cached = self.market_cache.get(symbol)
        if cached is not None:
            self.metrics["market_cache_hits"] += 1
            return cached

        self.metrics["market_requests"] += 1
        data, errors = None, []
        if self.market_breaker.allow():
            for fetcher in (self._fetch_yfinance, self._fetch_yahoo_chart):
                try:
                    data = retry_call(lambda f=fetcher: f(symbol), attempts=2, base_delay=0.5)
                    self.market_breaker.record_success()
                    break
                except Exception as e:
                    errors.append(f"{fetcher.__name__}: {e}")
            if data is None:
                self.market_breaker.record_failure()
        else:
            errors.append("circuit breaker open (live API temporarily skipped)")

        if data is None:
            # Graceful degradation: use the last recorded close from the local database
            self.metrics["market_fallbacks"] += 1
            try:
                data = self._fetch_database_fallback(symbol)
            except Exception as e:
                errors.append(f"database fallback: {e}")
                return {"success": False, "symbol": symbol, "error": "; ".join(errors)}

        data["success"] = True
        data["symbol"] = symbol
        data["change"] = data["price"] - data["previous_close"]
        data["change_pct"] = (data["change"] / data["previous_close"] * 100) if data["previous_close"] else 0.0
        if not data.get("fallback"):
            self.market_cache.set(symbol, data)
        return data

    @staticmethod
    def format_stock_data(data: Dict[str, Any]) -> str:
        """Human readable one-block summary of a quote."""
        symbol = data["symbol"]
        sign = "+" if data["change"] >= 0 else "-"
        text = (f"{symbol} ({COMPANY_NAMES.get(symbol, symbol)}): "
                f"price $" + f"{data['price']:,.2f}"
                + f" | change {sign}$" + f"{abs(data['change']):,.2f} ({sign}{abs(data['change_pct']):.2f}%)"
                + f" | volume {data['volume']:,}")
        if data.get("market_cap"):
            text += f" | market cap $" + f"{float(data['market_cap']):,.0f}"
        text += f" | source: {data['source']}"
        if data.get("fallback"):
            text += " | NOTE: live data unavailable, showing last recorded value"
        return text

    def run_market_search(self, query: str) -> str:
        """Identify companies in the query, fetch quotes and format the answer."""
        symbols = self.detect_symbols(query)
        if not symbols:
            if re.search(r"\b(stock|stocks|price|prices|market|markets|share|shares|quote|quotes)\b", query or "", re.I):
                symbols = list(DEFAULT_SYMBOLS)  # generic market question -> the tracked companies
            else:
                return ("No supported company found in the query. "
                        f"Supported companies: {', '.join(sorted(set(COMPANY_SYMBOLS.values())))}")
        lines, failures = ["Market Data:"], []
        for symbol in symbols:
            data = self.get_real_stock_data(symbol)
            if data.get("success"):
                lines.append(self.format_stock_data(data))
            else:
                failures.append(f"{symbol}: {data.get('error')}")
        for failure in failures:
            lines.append(f"Market data unavailable for {failure}")
        return "\n".join(lines)

    # ----------------------------------------------------------------------------------
    # 3. PII protection tool logic
    # ----------------------------------------------------------------------------------
    @staticmethod
    def detect_pii_fields(field_names: list) -> set:
        """Detect which fields contain PII based on field names"""
        return {f for f in field_names if pii_type_for_column(f)}

    @staticmethod
    def mask_field_value(field_name: str, value: str) -> str:
        """Apply appropriate masking based on field type"""
        pii_type = pii_type_for_column(field_name)
        if pii_type is None:
            return str(value)
        return mask_value_by_type(pii_type, value)

    def run_pii_protection(self, database_results: str, column_names: str = "") -> str:
        """Mask PII in database results using the column names (and content patterns as a safety net)."""
        text = str(database_results)
        columns = parse_column_names(column_names)
        # COLUMNS: [...] embedded in the text is used when no explicit columns were given
        if not columns:
            m = re.search(r"COLUMNS:\s*(\[.*?\])", text, re.DOTALL)
            if m:
                columns = parse_column_names(m.group(1))
        pii_columns = self.detect_pii_fields(columns)
        masked_types: Set[str] = set()
        masked_fields: Set[str] = set()
        out_lines: List[str] = []

        for line in text.split("\n"):
            stripped = line.strip()
            if stripped.startswith("COLUMNS:") or stripped.startswith("SQL Query:"):
                out_lines.append(line)   # metadata, never contains row values
                continue
            new_line = line
            row = None
            if stripped.startswith("{") and stripped.endswith("}"):
                try:
                    row = ast.literal_eval(stripped)
                except (ValueError, SyntaxError):
                    row = None
            if isinstance(row, dict):
                # Structured row: mask by column name
                for key in list(row.keys()):
                    if self.detect_pii_fields([key]):
                        before = str(row[key])
                        row[key] = self.mask_field_value(key, row[key])
                        if str(row[key]) != before:
                            masked_fields.add(str(key))
                            masked_types.add(pii_type_for_column(key))
                new_line = str(row)
            else:
                # Free text "field: value" / "field = value" for the PII columns
                for col in pii_columns:
                    pattern = re.compile(r"(['\"]?" + re.escape(col) + r"['\"]?\s*[:=]\s*)(['\"]?)([^,}\n'\"]+)(['\"]?)", re.I)
                    def _sub(m, col=col):
                        masked = self.mask_field_value(col, m.group(3).strip())
                        if masked != m.group(3).strip():
                            masked_fields.add(col)
                            masked_types.add(pii_type_for_column(col))
                        return m.group(1) + m.group(2) + masked + m.group(4)
                    new_line = pattern.sub(_sub, new_line)
                # Content based safety net: emails, SSNs, labelled names and (if phone-like column) phones
                def _mask_email(m):
                    masked_fields.add("email"); masked_types.add("email")
                    return mask_value_by_type("email", m.group())
                new_line = EMAIL_RE.sub(_mask_email, new_line)
                def _mask_ssn(m):
                    masked_fields.add("ssn"); masked_types.add("ssn")
                    return mask_value_by_type("ssn", m.group())
                new_line = SSN_RE.sub(_mask_ssn, new_line)
                def _mask_name(m):
                    masked_fields.add("name"); masked_types.add("name")
                    return m.group(1) + mask_value_by_type("name", m.group(2))
                new_line = NAME_LABEL_RE.sub(_mask_name, new_line)
                if any(pii_type_for_column(c) == "phone" for c in columns) or re.search(r"phone|tel", new_line, re.I):
                    def _mask_phone(m):
                        masked_fields.add("phone"); masked_types.add("phone")
                        return mask_digits_keep_last4(m.group())
                    new_line = PHONE_RE.sub(_mask_phone, new_line)
            out_lines.append(new_line)

        self.metrics["pii_fields_masked"] += len(masked_fields)
        if not masked_fields:
            return text + "\n🔒 PII protection checked: no sensitive fields detected, data returned unchanged."
        protected = "\n".join(out_lines)
        notice = ("\n🔒 PII protection applied: masked fields -> " + ", ".join(sorted(masked_fields))
                  + ". Sensitive values are partially hidden for privacy/compliance.")
        return protected + notice

    # ----------------------------------------------------------------------------------
    # Direct (non-LlamaIndex) entry points - same behaviour as the FunctionTools below
    # ----------------------------------------------------------------------------------
    def database_query_tool(self, query: str) -> str:
        """Run a natural language database question directly (without wrapping in a FunctionTool)."""
        try:
            return self.run_database_query(query)
        except Exception as e:
            return f"Database system failure: {e}"

    def finance_market_search_tool(self, query: str) -> str:
        """Run a market data search directly (without wrapping in a FunctionTool)."""
        try:
            return self.run_market_search(query)
        except Exception as e:
            return f"Market data unavailable: {e}"

    def pii_protection_tool(self, database_results: str, column_names: str = "") -> str:
        """Mask PII in database results directly (without wrapping in a FunctionTool)."""
        try:
            return self.run_pii_protection(database_results, column_names)
        except Exception as e:
            return f"PII protection could not be completed ({e}); output withheld for safety."

    # ----------------------------------------------------------------------------------
    # Tool factory
    # ----------------------------------------------------------------------------------
    def create_function_tools(self):
        """Create function tools for database, market data, and PII protection

        This method creates three main function tools:
        1. Database Query Tool - Generates and executes SQL queries
        2. Market Search Tool - Fetches real-time stock data
        3. PII Protection Tool - Masks sensitive information

        Returns:
            List of FunctionTool objects
        """
        if self.verbose:
            print("🛠️ Creating function tools...")

        # Clear existing tools
        self.function_tools = []

        # 1. DATABASE QUERY TOOL
        def database_query_tool(query: str) -> str:
            """Generate and execute SQL queries for customer/portfolio database

            This tool takes a natural language query, converts it to SQL using
            the LLM, executes it against the database, and returns formatted results.

            Args:
                query: Natural language question about the database

            Returns:
                String containing SQL query and formatted results
            """
            try:
                return self.run_database_query(query)
            except Exception as e:
                return f"Database system failure: {e}"

        # 2. MARKET DATA TOOL
        def finance_market_search_tool(query: str) -> str:
            """Get real current stock prices and market information

            This tool fetches real-time stock data from Yahoo Finance
            for Apple (AAPL), Tesla (TSLA), and Google (GOOGL) and other major tickers.

            Args:
                query: Natural language query mentioning companies

            Returns:
                String containing current market data
            """
            try:
                return self.run_market_search(query)
            except Exception as e:
                return f"Market data unavailable: {e}"

        # 3. PII PROTECTION TOOL
        def pii_protection_tool(database_results: str, column_names: str = "") -> str:
            """Automatically mask PII fields in database results

            This tool identifies and masks personally identifiable information
            in database query results based on column names and content patterns.

            Args:
                database_results: Raw database results string
                column_names: String list of column names, e.g. "['first_name', 'email']"

            Returns:
                String with PII fields masked for privacy protection
            """
            try:
                return self.run_pii_protection(database_results, column_names)
            except Exception as e:
                return f"PII protection could not be completed ({e}); output withheld for safety."

        # Wrap each function with FunctionTool.from_defaults() - names/descriptions drive routing
        self.function_tools = [
            FunctionTool.from_defaults(
                fn=database_query_tool,
                name="database_query_tool",
                description=("Query the internal SQLite database of OUR customers, their portfolio holdings, "
                             "companies, financial metrics and historical market_data using natural language "
                             "(converted to SQL with joins/aggregations). Use for questions about customers, "
                             "who owns which stock, portfolio values, investment profiles and risk tolerance. "
                             "Returns the SQL, rows and a COLUMNS line."),
            ),
            FunctionTool.from_defaults(
                fn=finance_market_search_tool,
                name="finance_market_search_tool",
                description=("Get real-time stock market data (current price, price change, percent change, "
                             "trading volume) from Yahoo Finance for companies such as Apple (AAPL), Google/Alphabet "
                             "(GOOGL) and Tesla (TSLA). Use for current/live stock price and market questions."),
            ),
            FunctionTool.from_defaults(
                fn=pii_protection_tool,
                name="pii_protection_tool",
                description=("Mask personally identifiable information (email, phone, first/last name, address, SSN) "
                             "in database results given the column names, using field-specific masks and adding a "
                             "privacy notice. Apply to customer data before showing it to users."),
            ),
        ]

        if self.verbose:
            print("   ✅ Function tools created")

        return self.function_tools

    def get_tools(self):
        """Get all function tools

        Returns:
            List of FunctionTool objects
        """
        return self.function_tools
