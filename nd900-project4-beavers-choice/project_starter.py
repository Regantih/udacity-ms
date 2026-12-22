import pandas as pd
import numpy as np
import os
import time
import dotenv
import ast
from sqlalchemy.sql import text
from datetime import datetime, timedelta
from typing import Dict, List, Union
from sqlalchemy import create_engine, Engine

# Create an SQLite database
db_engine = create_engine("sqlite:///munder_difflin.db")

# List containing the different kinds of papers 
paper_supplies = [
    # Paper Types (priced per sheet unless specified)
    {"item_name": "A4 paper",                         "category": "paper",        "unit_price": 0.05},
    {"item_name": "Letter-sized paper",              "category": "paper",        "unit_price": 0.06},
    {"item_name": "Cardstock",                        "category": "paper",        "unit_price": 0.15},
    {"item_name": "Colored paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Glossy paper",                     "category": "paper",        "unit_price": 0.20},
    {"item_name": "Matte paper",                      "category": "paper",        "unit_price": 0.18},
    {"item_name": "Recycled paper",                   "category": "paper",        "unit_price": 0.08},
    {"item_name": "Eco-friendly paper",               "category": "paper",        "unit_price": 0.12},
    {"item_name": "Poster paper",                     "category": "paper",        "unit_price": 0.25},
    {"item_name": "Banner paper",                     "category": "paper",        "unit_price": 0.30},
    {"item_name": "Kraft paper",                      "category": "paper",        "unit_price": 0.10},
    {"item_name": "Construction paper",               "category": "paper",        "unit_price": 0.07},
    {"item_name": "Wrapping paper",                   "category": "paper",        "unit_price": 0.15},
    {"item_name": "Glitter paper",                    "category": "paper",        "unit_price": 0.22},
    {"item_name": "Decorative paper",                 "category": "paper",        "unit_price": 0.18},
    {"item_name": "Letterhead paper",                 "category": "paper",        "unit_price": 0.12},
    {"item_name": "Legal-size paper",                 "category": "paper",        "unit_price": 0.08},
    {"item_name": "Crepe paper",                      "category": "paper",        "unit_price": 0.05},
    {"item_name": "Photo paper",                      "category": "paper",        "unit_price": 0.25},
    {"item_name": "Uncoated paper",                   "category": "paper",        "unit_price": 0.06},
    {"item_name": "Butcher paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Heavyweight paper",                "category": "paper",        "unit_price": 0.20},
    {"item_name": "Standard copy paper",              "category": "paper",        "unit_price": 0.04},
    {"item_name": "Bright-colored paper",             "category": "paper",        "unit_price": 0.12},
    {"item_name": "Patterned paper",                  "category": "paper",        "unit_price": 0.15},

    # Product Types (priced per unit)
    {"item_name": "Paper plates",                     "category": "product",      "unit_price": 0.10},  # per plate
    {"item_name": "Paper cups",                       "category": "product",      "unit_price": 0.08},  # per cup
    {"item_name": "Paper napkins",                    "category": "product",      "unit_price": 0.02},  # per napkin
    {"item_name": "Disposable cups",                  "category": "product",      "unit_price": 0.10},  # per cup
    {"item_name": "Table covers",                     "category": "product",      "unit_price": 1.50},  # per cover
    {"item_name": "Envelopes",                        "category": "product",      "unit_price": 0.05},  # per envelope
    {"item_name": "Sticky notes",                     "category": "product",      "unit_price": 0.03},  # per sheet
    {"item_name": "Notepads",                         "category": "product",      "unit_price": 2.00},  # per pad
    {"item_name": "Invitation cards",                 "category": "product",      "unit_price": 0.50},  # per card
    {"item_name": "Flyers",                           "category": "product",      "unit_price": 0.15},  # per flyer
    {"item_name": "Party streamers",                  "category": "product",      "unit_price": 0.05},  # per roll
    {"item_name": "Decorative adhesive tape (washi tape)", "category": "product", "unit_price": 0.20},  # per roll
    {"item_name": "Paper party bags",                 "category": "product",      "unit_price": 0.25},  # per bag
    {"item_name": "Name tags with lanyards",          "category": "product",      "unit_price": 0.75},  # per tag
    {"item_name": "Presentation folders",             "category": "product",      "unit_price": 0.50},  # per folder

    # Large-format items (priced per unit)
    {"item_name": "Large poster paper (24x36 inches)", "category": "large_format", "unit_price": 1.00},
    {"item_name": "Rolls of banner paper (36-inch width)", "category": "large_format", "unit_price": 2.50},

    # Specialty papers
    {"item_name": "100 lb cover stock",               "category": "specialty",    "unit_price": 0.50},
    {"item_name": "80 lb text paper",                 "category": "specialty",    "unit_price": 0.40},
    {"item_name": "250 gsm cardstock",                "category": "specialty",    "unit_price": 0.30},
    {"item_name": "220 gsm poster paper",             "category": "specialty",    "unit_price": 0.35},
]

# Given below are some utility functions you can use to implement your multi-agent system

def generate_sample_inventory(paper_supplies: list, coverage: float = 0.4, seed: int = 137) -> pd.DataFrame:
    """
    Generate inventory for exactly a specified percentage of items from the full paper supply list.

    This function randomly selects exactly `coverage` × N items from the `paper_supplies` list,
    and assigns each selected item:
    - a random stock quantity between 200 and 800,
    - a minimum stock level between 50 and 150.

    The random seed ensures reproducibility of selection and stock levels.

    Args:
        paper_supplies (list): A list of dictionaries, each representing a paper item with
                               keys 'item_name', 'category', and 'unit_price'.
        coverage (float, optional): Fraction of items to include in the inventory (default is 0.4, or 40%).
        seed (int, optional): Random seed for reproducibility (default is 137).

    Returns:
        pd.DataFrame: A DataFrame with the selected items and assigned inventory values, including:
                      - item_name
                      - category
                      - unit_price
                      - current_stock
                      - min_stock_level
    """
    # Ensure reproducible random output
    np.random.seed(seed)

    # Calculate number of items to include based on coverage
    num_items = int(len(paper_supplies) * coverage)

    # Randomly select item indices without replacement
    selected_indices = np.random.choice(
        range(len(paper_supplies)),
        size=num_items,
        replace=False
    )

    # Extract selected items from paper_supplies list
    selected_items = [paper_supplies[i] for i in selected_indices]

    # Construct inventory records
    inventory = []
    for item in selected_items:
        inventory.append({
            "item_name": item["item_name"],
            "category": item["category"],
            "unit_price": item["unit_price"],
            "current_stock": np.random.randint(200, 800),  # Realistic stock range
            "min_stock_level": np.random.randint(50, 150)  # Reasonable threshold for reordering
        })

    # Return inventory as a pandas DataFrame
    return pd.DataFrame(inventory)

def init_database(db_engine: Engine, seed: int = 137) -> Engine:    
    """
    Set up the Munder Difflin database with all required tables and initial records.

    This function performs the following tasks:
    - Creates the 'transactions' table for logging stock orders and sales
    - Loads customer inquiries from 'quote_requests.csv' into a 'quote_requests' table
    - Loads previous quotes from 'quotes.csv' into a 'quotes' table, extracting useful metadata
    - Generates a random subset of paper inventory using `generate_sample_inventory`
    - Inserts initial financial records including available cash and starting stock levels

    Args:
        db_engine (Engine): A SQLAlchemy engine connected to the SQLite database.
        seed (int, optional): A random seed used to control reproducibility of inventory stock levels.
                              Default is 137.

    Returns:
        Engine: The same SQLAlchemy engine, after initializing all necessary tables and records.

    Raises:
        Exception: If an error occurs during setup, the exception is printed and raised.
    """
    try:
        # ----------------------------
        # 1. Create an empty 'transactions' table schema
        # ----------------------------
        transactions_schema = pd.DataFrame({
            "id": [],
            "item_name": [],
            "transaction_type": [],  # 'stock_orders' or 'sales'
            "units": [],             # Quantity involved
            "price": [],             # Total price for the transaction
            "transaction_date": [],  # ISO-formatted date
        })
        transactions_schema.to_sql("transactions", db_engine, if_exists="replace", index=False)

        # Set a consistent starting date
        initial_date = datetime(2025, 1, 1).isoformat()

        # ----------------------------
        # 2. Load and initialize 'quote_requests' table
        # ----------------------------
        quote_requests_df = pd.read_csv("quote_requests.csv")
        quote_requests_df["id"] = range(1, len(quote_requests_df) + 1)
        quote_requests_df.to_sql("quote_requests", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 3. Load and transform 'quotes' table
        # ----------------------------
        quotes_df = pd.read_csv("quotes.csv")
        quotes_df["request_id"] = range(1, len(quotes_df) + 1)
        quotes_df["order_date"] = initial_date

        # Unpack metadata fields (job_type, order_size, event_type) if present
        if "request_metadata" in quotes_df.columns:
            quotes_df["request_metadata"] = quotes_df["request_metadata"].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else x
            )
            quotes_df["job_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("job_type", ""))
            quotes_df["order_size"] = quotes_df["request_metadata"].apply(lambda x: x.get("order_size", ""))
            quotes_df["event_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("event_type", ""))

        # Retain only relevant columns
        quotes_df = quotes_df[[
            "request_id",
            "total_amount",
            "quote_explanation",
            "order_date",
            "job_type",
            "order_size",
            "event_type"
        ]]
        quotes_df.to_sql("quotes", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 4. Generate inventory and seed stock
        # ----------------------------
        inventory_df = generate_sample_inventory(paper_supplies, seed=seed)

        # Seed initial transactions
        initial_transactions = []

        # Add a starting cash balance via a dummy sales transaction
        initial_transactions.append({
            "item_name": None,
            "transaction_type": "sales",
            "units": None,
            "price": 50000.0,
            "transaction_date": initial_date,
        })

        # Add one stock order transaction per inventory item
        for _, item in inventory_df.iterrows():
            initial_transactions.append({
                "item_name": item["item_name"],
                "transaction_type": "stock_orders",
                "units": item["current_stock"],
                "price": item["current_stock"] * item["unit_price"],
                "transaction_date": initial_date,
            })

        # Commit transactions to database
        pd.DataFrame(initial_transactions).to_sql("transactions", db_engine, if_exists="append", index=False)

        # Save the inventory reference table
        inventory_df.to_sql("inventory", db_engine, if_exists="replace", index=False)

        return db_engine

    except Exception as e:
        print(f"Error initializing database: {e}")
        raise

def create_transaction(
    item_name: str,
    transaction_type: str,
    quantity: int,
    price: float,
    date: Union[str, datetime],
) -> int:
    """
    This function records a transaction of type 'stock_orders' or 'sales' with a specified
    item name, quantity, total price, and transaction date into the 'transactions' table of the database.

    Args:
        item_name (str): The name of the item involved in the transaction.
        transaction_type (str): Either 'stock_orders' or 'sales'.
        quantity (int): Number of units involved in the transaction.
        price (float): Total price of the transaction.
        date (str or datetime): Date of the transaction in ISO 8601 format.

    Returns:
        int: The ID of the newly inserted transaction.

    Raises:
        ValueError: If `transaction_type` is not 'stock_orders' or 'sales'.
        Exception: For other database or execution errors.
    """
    try:
        # Convert datetime to ISO string if necessary
        date_str = date.isoformat() if isinstance(date, datetime) else date

        # Validate transaction type
        if transaction_type not in {"stock_orders", "sales"}:
            raise ValueError("Transaction type must be 'stock_orders' or 'sales'")

        # Prepare transaction record as a single-row DataFrame
        transaction = pd.DataFrame([{
            "item_name": item_name,
            "transaction_type": transaction_type,
            "units": quantity,
            "price": price,
            "transaction_date": date_str,
        }])

        # Insert the record into the database
        transaction.to_sql("transactions", db_engine, if_exists="append", index=False)

        # Fetch and return the ID of the inserted row
        result = pd.read_sql("SELECT last_insert_rowid() as id", db_engine)
        return int(result.iloc[0]["id"])

    except Exception as e:
        print(f"Error creating transaction: {e}")
        raise

def get_all_inventory(as_of_date: str) -> Dict[str, int]:
    """
    Retrieve a snapshot of available inventory as of a specific date.

    This function calculates the net quantity of each item by summing 
    all stock orders and subtracting all sales up to and including the given date.

    Only items with positive stock are included in the result.

    Args:
        as_of_date (str): ISO-formatted date string (YYYY-MM-DD) representing the inventory cutoff.

    Returns:
        Dict[str, int]: A dictionary mapping item names to their current stock levels.
    """
    # SQL query to compute stock levels per item as of the given date
    query = """
        SELECT
            item_name,
            SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END) as stock
        FROM transactions
        WHERE item_name IS NOT NULL
        AND transaction_date <= :as_of_date
        GROUP BY item_name
        HAVING stock > 0
    """

    # Execute the query with the date parameter
    result = pd.read_sql(query, db_engine, params={"as_of_date": as_of_date})

    # Convert the result into a dictionary {item_name: stock}
    return dict(zip(result["item_name"], result["stock"]))

def get_stock_level(item_name: str, as_of_date: Union[str, datetime]) -> pd.DataFrame:
    """
    Retrieve the stock level of a specific item as of a given date.

    This function calculates the net stock by summing all 'stock_orders' and 
    subtracting all 'sales' transactions for the specified item up to the given date.

    Args:
        item_name (str): The name of the item to look up.
        as_of_date (str or datetime): The cutoff date (inclusive) for calculating stock.

    Returns:
        pd.DataFrame: A single-row DataFrame with columns 'item_name' and 'current_stock'.
    """
    # Convert date to ISO string format if it's a datetime object
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # SQL query to compute net stock level for the item
    stock_query = """
        SELECT
            item_name,
            COALESCE(SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END), 0) AS current_stock
        FROM transactions
        WHERE item_name = :item_name
        AND transaction_date <= :as_of_date
    """

    # Execute query and return result as a DataFrame
    return pd.read_sql(
        stock_query,
        db_engine,
        params={"item_name": item_name, "as_of_date": as_of_date},
    )

def get_supplier_delivery_date(input_date_str: str, quantity: int) -> str:
    """
    Estimate the supplier delivery date based on the requested order quantity and a starting date.

    Delivery lead time increases with order size:
        - ≤10 units: same day
        - 11–100 units: 1 day
        - 101–1000 units: 4 days
        - >1000 units: 7 days

    Args:
        input_date_str (str): The starting date in ISO format (YYYY-MM-DD).
        quantity (int): The number of units in the order.

    Returns:
        str: Estimated delivery date in ISO format (YYYY-MM-DD).
    """
    # Debug log (comment out in production if needed)
    print(f"FUNC (get_supplier_delivery_date): Calculating for qty {quantity} from date string '{input_date_str}'")

    # Attempt to parse the input date
    try:
        input_date_dt = datetime.fromisoformat(input_date_str.split("T")[0])
    except (ValueError, TypeError):
        # Fallback to current date on format error
        print(f"WARN (get_supplier_delivery_date): Invalid date format '{input_date_str}', using today as base.")
        input_date_dt = datetime.now()

    # Determine delivery delay based on quantity
    if quantity <= 10:
        days = 0
    elif quantity <= 100:
        days = 1
    elif quantity <= 1000:
        days = 4
    else:
        days = 7

    # Add delivery days to the starting date
    delivery_date_dt = input_date_dt + timedelta(days=days)

    # Return formatted delivery date
    return delivery_date_dt.strftime("%Y-%m-%d")

def get_cash_balance(as_of_date: Union[str, datetime]) -> float:
    """
    Calculate the current cash balance as of a specified date.

    The balance is computed by subtracting total stock purchase costs ('stock_orders')
    from total revenue ('sales') recorded in the transactions table up to the given date.

    Args:
        as_of_date (str or datetime): The cutoff date (inclusive) in ISO format or as a datetime object.

    Returns:
        float: Net cash balance as of the given date. Returns 0.0 if no transactions exist or an error occurs.
    """
    try:
        # Convert date to ISO format if it's a datetime object
        if isinstance(as_of_date, datetime):
            as_of_date = as_of_date.isoformat()

        # Query all transactions on or before the specified date
        transactions = pd.read_sql(
            "SELECT * FROM transactions WHERE transaction_date <= :as_of_date",
            db_engine,
            params={"as_of_date": as_of_date},
        )

        # Compute the difference between sales and stock purchases
        if not transactions.empty:
            total_sales = transactions.loc[transactions["transaction_type"] == "sales", "price"].sum()
            total_purchases = transactions.loc[transactions["transaction_type"] == "stock_orders", "price"].sum()
            return float(total_sales - total_purchases)

        return 0.0

    except Exception as e:
        print(f"Error getting cash balance: {e}")
        return 0.0


def generate_financial_report(as_of_date: Union[str, datetime]) -> Dict:
    """
    Generate a complete financial report for the company as of a specific date.

    This includes:
    - Cash balance
    - Inventory valuation
    - Combined asset total
    - Itemized inventory breakdown
    - Top 5 best-selling products

    Args:
        as_of_date (str or datetime): The date (inclusive) for which to generate the report.

    Returns:
        Dict: A dictionary containing the financial report fields:
            - 'as_of_date': The date of the report
            - 'cash_balance': Total cash available
            - 'inventory_value': Total value of inventory
            - 'total_assets': Combined cash and inventory value
            - 'inventory_summary': List of items with stock and valuation details
            - 'top_selling_products': List of top 5 products by revenue
    """
    # Normalize date input
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # Get current cash balance
    cash = get_cash_balance(as_of_date)

    # Get current inventory snapshot
    inventory_df = pd.read_sql("SELECT * FROM inventory", db_engine)
    inventory_value = 0.0
    inventory_summary = []

    # Compute total inventory value and summary by item
    for _, item in inventory_df.iterrows():
        stock_info = get_stock_level(item["item_name"], as_of_date)
        stock = stock_info["current_stock"].iloc[0]
        item_value = stock * item["unit_price"]
        inventory_value += item_value

        inventory_summary.append({
            "item_name": item["item_name"],
            "stock": stock,
            "unit_price": item["unit_price"],
            "value": item_value,
        })

    # Identify top-selling products by revenue
    top_sales_query = """
        SELECT item_name, SUM(units) as total_units, SUM(price) as total_revenue
        FROM transactions
        WHERE transaction_type = 'sales' AND transaction_date <= :date
        GROUP BY item_name
        ORDER BY total_revenue DESC
        LIMIT 5
    """
    top_sales = pd.read_sql(top_sales_query, db_engine, params={"date": as_of_date})
    top_selling_products = top_sales.to_dict(orient="records")

    return {
        "as_of_date": as_of_date,
        "cash_balance": cash,
        "inventory_value": inventory_value,
        "total_assets": cash + inventory_value,
        "inventory_summary": inventory_summary,
        "top_selling_products": top_selling_products,
    }


def search_quote_history(search_terms: List[str], limit: int = 5) -> List[Dict]:
    """
    Retrieve a list of historical quotes that match any of the provided search terms.

    The function searches both the original customer request (from `quote_requests`) and
    the explanation for the quote (from `quotes`) for each keyword. Results are sorted by
    most recent order date and limited by the `limit` parameter.

    Args:
        search_terms (List[str]): List of terms to match against customer requests and explanations.
        limit (int, optional): Maximum number of quote records to return. Default is 5.

    Returns:
        List[Dict]: A list of matching quotes, each represented as a dictionary with fields:
            - original_request
            - total_amount
            - quote_explanation
            - job_type
            - order_size
            - event_type
            - order_date
    """
    conditions = []
    params = {}

    # Build SQL WHERE clause using LIKE filters for each search term
    for i, term in enumerate(search_terms):
        param_name = f"term_{i}"
        conditions.append(
            f"(LOWER(qr.response) LIKE :{param_name} OR "
            f"LOWER(q.quote_explanation) LIKE :{param_name})"
        )
        params[param_name] = f"%{term.lower()}%"

    # Combine conditions; fallback to always-true if no terms provided
    where_clause = " AND ".join(conditions) if conditions else "1=1"

    # Final SQL query to join quotes with quote_requests
    query = f"""
        SELECT
            qr.response AS original_request,
            q.total_amount,
            q.quote_explanation,
            q.job_type,
            q.order_size,
            q.event_type,
            q.order_date
        FROM quotes q
        JOIN quote_requests qr ON q.request_id = qr.id
        WHERE {where_clause}
        ORDER BY q.order_date DESC
        LIMIT {limit}
    """

    # Execute parameterized query
    with db_engine.connect() as conn:
        result = conn.execute(text(query), params)
        return [dict(row._mapping) for row in result]


########################
# YOUR MULTI AGENT STARTS HERE
########################
########################
########################

import json
import re
import sys

from smolagents import OpenAIServerModel, ToolCallingAgent, tool

# ---------------------------------------------------------------------------
# Environment and model setup
# ---------------------------------------------------------------------------
# API keys are read only from the environment (or a local, git-ignored .env file).
# No secret is hard-coded in this file.
dotenv.load_dotenv()

MODEL_ID = os.getenv("BEAVERS_MODEL_ID", "gpt-4o-mini")
OPENAI_API_BASE = os.getenv("OPENAI_BASE_URL", "https://openai.vocareum.com/v1")

# Upper bound on LLM reasoning steps per agent run (prevents runaway loops).
ORCHESTRATOR_MAX_STEPS = 12
SPECIALIST_MAX_STEPS = 9
# Retries for transient LLM / network errors (no deterministic fallback afterwards).
LLM_MAX_ATTEMPTS = 3


def get_api_key() -> str | None:
    """Return the OpenAI-compatible API key from the environment, if present."""
    return os.getenv("UDACITY_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")


def build_model() -> OpenAIServerModel:
    """Create the smolagents model shared by all agents (gpt-4o-mini via the Udacity proxy)."""
    return OpenAIServerModel(
        model_id=MODEL_ID,
        api_base=OPENAI_API_BASE,
        api_key=get_api_key() or "missing-api-key",
        temperature=0,
    )


class LLMServiceError(RuntimeError):
    """Raised when an LLM call fails after retries. There is no deterministic fallback."""


# ---------------------------------------------------------------------------
# Catalog and business constants
# ---------------------------------------------------------------------------
CATALOG: Dict[str, Dict] = {item["item_name"]: item for item in paper_supplies}
_CATALOG_LOWER = {name.lower(): name for name in CATALOG}

RETAIL_MARKUP = 1.40  # retail price = catalog cost x markup
BULK_DISCOUNT_TIERS = [(5000, 0.15), (2000, 0.10), (1000, 0.07), (500, 0.05), (100, 0.03)]
MAX_RESTOCK_CASH_SHARE = 0.80  # never spend more than this share of cash on supplier restocks
SHEETS_PER_REAM = 500
DEFAULT_MIN_STOCK = 100

CATALOG_TEXT = "\n".join(
    "- {name} ({category}, cost ${price:.2f}/unit)".format(
        name=item["item_name"], category=item["category"], price=item["unit_price"])
    for item in paper_supplies
)


def canonical_catalog_name(name: str | None) -> str | None:
    """Return the exact catalog name if `name` matches one (case-insensitive), else None."""
    if not name:
        return None
    return _CATALOG_LOWER.get(str(name).strip().lower())


def _iso_date(value: str | None) -> str | None:
    """Validate an ISO date string (YYYY-MM-DD); return None if invalid/empty."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).strip()[:10]).strftime("%Y-%m-%d")
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Shared request state. Agents communicate through structured JSON messages that are
# also kept here so tools can validate business rules before writing to the database.
# ---------------------------------------------------------------------------
class RequestState:
    """State for a single customer request."""

    def reset(self, request_text: str, request_date: str | None) -> None:
        self.request_text = request_text
        self.request_date = request_date
        self.recorded_request: Dict | None = None
        self.inventory_report: Dict | None = None
        self.restock_plan: Dict[str, Dict] = {}
        self.quote: Dict | None = None
        self.fulfillment: Dict | None = None
        self.delegations: List[Dict] = []
        self.helper_calls: Dict[str, int] = {}
        self.llm_error: str | None = None

    def log_helper(self, name: str) -> None:
        self.helper_calls[name] = self.helper_calls.get(name, 0) + 1


STATE = RequestState()
STATE.reset("", None)


def _stock(item_name: str, as_of: str) -> int:
    STATE.log_helper("get_stock_level")
    df = get_stock_level(item_name, as_of)
    if df.empty:
        return 0
    return int(df["current_stock"].iloc[0] or 0)


def _min_stock_levels() -> Dict[str, int]:
    try:
        df = pd.read_sql("SELECT item_name, min_stock_level FROM inventory", db_engine)
        return {r.item_name: int(r.min_stock_level) for r in df.itertuples()}
    except Exception:
        return {}


def _as_of() -> str:
    return STATE.request_date or datetime.now().strftime("%Y-%m-%d")


def _requested_lines() -> List[Dict]:
    return (STATE.recorded_request or {}).get("items", [])


def _carried_lines() -> List[Dict]:
    return [ln for ln in _requested_lines() if ln.get("catalog_item")]


def _json(data) -> str:
    return json.dumps(data, default=str)


# ===========================================================================
# ORCHESTRATOR TOOLS
# ===========================================================================
@tool
def record_customer_request(items_json: str, delivery_deadline: str, event_context: str,
                            customer_requirements: str) -> str:
    """
    Record your own reading of the customer request (request understanding done by you, the LLM).
    Provide every requested line item with the exact catalog item name it maps to, or mark it as
    not carried. Call this before delegating to specialist agents.

    Args:
        items_json: JSON list of the requested items you extracted, e.g. [{"requested_item": "A4 glossy paper", "catalog_item": "Glossy paper", "quantity": 200, "unit": "sheets", "not_carried_reason": ""}]. Use the exact catalog names from your instructions. If an item is not in the catalog (e.g. A3/A5 sizes, balloons, tickets, cardboard), set catalog_item to "" and explain why in not_carried_reason. Convert reams to sheets (1 ream = 500 sheets).
        delivery_deadline: The requested delivery date as YYYY-MM-DD, or "" if the customer gave none.
        event_context: The event or purpose mentioned by the customer (e.g. "ceremony", "conference"), or "".
        customer_requirements: Any other requirements stated by the customer (quality, colors, sizes, biodegradable, etc.), or "".
    """
    try:
        raw_items = json.loads(items_json) if items_json else []
    except (json.JSONDecodeError, TypeError) as exc:
        return _json({"status": "error", "issues": [f"items_json is not valid JSON ({exc}). Resend it."]})
    if isinstance(raw_items, dict):
        raw_items = [raw_items]
    if not isinstance(raw_items, list):
        return _json({"status": "error", "issues": ["items_json must be a JSON list."]})

    items: List[Dict] = []
    issues: List[str] = []
    merged: Dict[str, Dict] = {}
    for raw in raw_items:
        if not isinstance(raw, dict):
            continue
        try:
            qty = int(round(float(str(raw.get("quantity", 0)).replace(",", ""))))
        except (TypeError, ValueError):
            qty = 0
        requested = str(raw.get("requested_item") or raw.get("description") or "").strip()
        unit = str(raw.get("unit") or "units").strip()
        given_catalog = str(raw.get("catalog_item") or "").strip()
        reason = str(raw.get("not_carried_reason") or "").strip()
        catalog_item = canonical_catalog_name(given_catalog)
        if given_catalog and catalog_item is None:
            issues.append(
                f"catalog_item '{given_catalog}' is not an exact catalog name. Re-record the request using an "
                f"exact name from the catalog, or catalog_item \"\" with not_carried_reason if we do not carry it."
            )
            continue
        if qty <= 0:
            issues.append(f"Item '{requested or given_catalog}' has no valid positive quantity.")
            continue
        if catalog_item and catalog_item in merged:
            merged[catalog_item]["quantity"] += qty
            continue
        line = {
            "requested_item": requested or given_catalog,
            "catalog_item": catalog_item,
            "quantity": qty,
            "unit": unit,
            "not_carried_reason": "" if catalog_item else (reason or "we do not carry this item"),
        }
        if catalog_item:
            merged[catalog_item] = line
        items.append(line)

    if issues:
        return _json({"status": "error", "issues": issues})

    deadline_raw = (delivery_deadline or "").strip()
    deadline = _iso_date(deadline_raw)
    if deadline_raw and deadline is None:
        return _json({"status": "error",
                      "issues": [f"delivery_deadline '{deadline_raw}' is not YYYY-MM-DD. Resend it in that format."]})

    # A changed request invalidates earlier specialist results for this request.
    STATE.inventory_report = None
    STATE.restock_plan = {}
    STATE.quote = None
    STATE.recorded_request = {
        "request_date": STATE.request_date,
        "delivery_deadline": deadline,
        "event_context": (event_context or "").strip(),
        "customer_requirements": (customer_requirements or "").strip(),
        "items": items,
    }
    return _json({
        "status": "recorded",
        "request_date": STATE.request_date,
        "delivery_deadline": deadline,
        "items": items,
        "not_carried_items": [ln["requested_item"] for ln in items if not ln["catalog_item"]],
    })


# ===========================================================================
# INVENTORY & RESTOCKING AGENT TOOLS
# ===========================================================================
@tool
def list_catalog_items() -> str:
    """
    List every product Beaver's Choice sells (exact catalog names, categories and unit costs).
    """
    return _json([{"item_name": i["item_name"], "category": i["category"], "unit_cost": i["unit_price"]}
                  for i in paper_supplies])


@tool
def check_item_stock(item_name: str) -> str:
    """
    Check the current stock of one catalog item as of the request date, and the requested quantity.

    Args:
        item_name: Exact catalog item name.
    """
    item = canonical_catalog_name(item_name)
    if item is None:
        return _json({"status": "error", "issues": [f"'{item_name}' is not an exact catalog item name."]})
    as_of = _as_of()
    stock = _stock(item, as_of)
    requested = sum(ln["quantity"] for ln in _carried_lines() if ln["catalog_item"] == item)
    min_level = _min_stock_levels().get(item, DEFAULT_MIN_STOCK)
    return _json({
        "item_name": item,
        "as_of_date": as_of,
        "stock_on_hand": stock,
        "requested_quantity": requested,
        "shortfall": max(0, requested - stock),
        "stock_after_sale": stock - requested,
        "minimum_stock_level": min_level,
        "in_inventory_table": item in _min_stock_levels(),
    })


@tool
def get_all_inventory_snapshot() -> str:
    """
    Get a snapshot of all items currently in stock (positive stock) as of the request date.
    """
    as_of = _as_of()
    STATE.log_helper("get_all_inventory")
    snapshot = get_all_inventory(as_of)
    return _json({"as_of_date": as_of, "items_in_stock": len(snapshot),
                  "inventory": {k: int(v) for k, v in snapshot.items()}})


@tool
def estimate_supplier_delivery_date(item_name: str, quantity: int) -> str:
    """
    Estimate when a supplier restock of the given quantity would arrive if ordered on the request date,
    and compare it with the customer's delivery deadline.

    Args:
        item_name: Exact catalog item name.
        quantity: Number of units to restock from the supplier.
    """
    item = canonical_catalog_name(item_name)
    if item is None:
        return _json({"status": "error", "issues": [f"'{item_name}' is not an exact catalog item name."]})
    try:
        qty = int(quantity)
    except (TypeError, ValueError):
        qty = 0
    if qty <= 0:
        return _json({"status": "error", "issues": ["quantity must be a positive integer."]})
    as_of = _as_of()
    STATE.log_helper("get_supplier_delivery_date")
    arrival = get_supplier_delivery_date(as_of, qty)
    deadline = (STATE.recorded_request or {}).get("delivery_deadline")
    return _json({
        "item_name": item,
        "restock_quantity": qty,
        "order_date": as_of,
        "estimated_supplier_arrival": arrival,
        "customer_deadline": deadline,
        "arrives_by_deadline": (arrival <= deadline) if deadline else True,
    })


@tool
def check_cash_balance() -> str:
    """
    Check the company's current cash balance as of the request date (internal use only).
    """
    as_of = _as_of()
    STATE.log_helper("get_cash_balance")
    return _json({"as_of_date": as_of, "cash_balance": round(get_cash_balance(as_of), 2)})


@tool
def order_restock_from_supplier(item_name: str, quantity: int) -> str:
    """
    Plan a supplier restock for an item that is short (or would fall below its minimum stock level).
    The restock is validated (affordability, supplier lead time vs. deadline) and booked when the order
    is fulfilled. Returns the plan or the reason it cannot be placed.

    Args:
        item_name: Exact catalog item name.
        quantity: Number of units to restock from the supplier.
    """
    item = canonical_catalog_name(item_name)
    if item is None:
        return _json({"status": "error", "issues": [f"'{item_name}' is not an exact catalog item name."]})
    try:
        qty = int(quantity)
    except (TypeError, ValueError):
        qty = 0
    if qty <= 0:
        return _json({"status": "error", "issues": ["quantity must be a positive integer."]})
    as_of = _as_of()
    unit_cost = float(CATALOG[item]["unit_price"])
    cost = round(qty * unit_cost, 2)
    STATE.log_helper("get_supplier_delivery_date")
    arrival = get_supplier_delivery_date(as_of, qty)
    deadline = (STATE.recorded_request or {}).get("delivery_deadline")
    STATE.log_helper("get_cash_balance")
    cash = get_cash_balance(as_of)
    planned_other = sum(p["cost"] for k, p in STATE.restock_plan.items() if k != item)
    issues = []
    if deadline and arrival > deadline:
        issues.append(f"supplier delivery {arrival} is after the customer's deadline {deadline}")
    if planned_other + cost > cash * MAX_RESTOCK_CASH_SHARE:
        issues.append("the supplier restock is not affordable at this time")
    if issues:
        return _json({"status": "rejected", "item_name": item, "restock_quantity": qty, "issues": issues})
    STATE.restock_plan[item] = {"item_name": item, "quantity": qty, "cost": cost,
                                "supplier_arrival": arrival}
    return _json({"status": "planned", "item_name": item, "restock_quantity": qty,
                  "restock_cost": cost, "supplier_arrival": arrival,
                  "total_planned_restock_cost": round(planned_other + cost, 2)})


# ===========================================================================
# QUOTING & PRICING AGENT TOOLS
# ===========================================================================
@tool
def lookup_catalog_prices(item_names_json: str) -> str:
    """
    Look up catalog unit costs and retail unit prices for catalog items.

    Args:
        item_names_json: JSON list of exact catalog item names, e.g. ["Glossy paper", "Cardstock"]. Use [] for all requested items.
    """
    try:
        names = json.loads(item_names_json) if item_names_json else []
    except (json.JSONDecodeError, TypeError):
        names = [n.strip() for n in str(item_names_json).split(",") if n.strip()]
    if isinstance(names, str):
        names = [names]
    if not names:
        names = [ln["catalog_item"] for ln in _carried_lines()]
    prices, unknown = [], []
    for n in names:
        item = canonical_catalog_name(n)
        if item is None:
            unknown.append(n)
            continue
        cost = float(CATALOG[item]["unit_price"])
        prices.append({"item_name": item, "unit_cost": cost,
                       "retail_unit_price": round(cost * RETAIL_MARKUP, 4)})
    return _json({"prices": prices, "unknown_items": unknown,
                  "bulk_discount_tiers": [{"min_total_units": m, "discount": r} for m, r in BULK_DISCOUNT_TIERS]})


@tool
def search_historical_quotes(search_terms_json: str) -> str:
    """
    Search historical quotes for similar past requests (for pricing reference).

    Args:
        search_terms_json: JSON list of search terms, e.g. ["glossy", "cardstock", "ceremony"].
    """
    try:
        terms = json.loads(search_terms_json) if search_terms_json else []
    except (json.JSONDecodeError, TypeError):
        terms = [t.strip() for t in str(search_terms_json).split(",") if t.strip()]
    if isinstance(terms, str):
        terms = [terms]
    terms = [str(t) for t in terms if str(t).strip()][:5] or ["paper"]
    matches, seen = [], set()
    for term in terms:
        STATE.log_helper("search_quote_history")
        try:
            results = search_quote_history([term], limit=3)
        except Exception:
            results = []
        for h in results:
            key = h.get("original_request")
            if key in seen:
                continue
            seen.add(key)
            matches.append({
                "total_amount": h.get("total_amount"),
                "job_type": h.get("job_type"),
                "order_size": h.get("order_size"),
                "event_type": h.get("event_type"),
                "quote_explanation": str(h.get("quote_explanation") or "")[:300],
            })
    amounts = [float(m["total_amount"]) for m in matches if m.get("total_amount") is not None]
    return _json({"search_terms": terms, "matches": matches[:8], "match_count": len(matches),
                  "average_historical_amount": round(sum(amounts) / len(amounts), 2) if amounts else None})


def _bulk_discount_rate(total_units: int) -> float:
    for min_units, rate in BULK_DISCOUNT_TIERS:
        if total_units >= min_units:
            return rate
    return 0.0


@tool
def calculate_quote_with_bulk_discount() -> str:
    """
    Calculate the official quote for the recorded request: retail price per line, subtotal, bulk
    discount based on total units, and total. Stores the quote for order fulfillment.
    """
    if STATE.recorded_request is None:
        return _json({"status": "error", "issues": ["No customer request has been recorded yet."]})
    carried = _carried_lines()
    if not carried:
        return _json({"status": "error", "issues": ["The recorded request has no catalog items to quote."]})
    lines = []
    for ln in carried:
        unit_price = round(float(CATALOG[ln["catalog_item"]]["unit_price"]) * RETAIL_MARKUP, 4)
        lines.append({"item_name": ln["catalog_item"], "quantity": int(ln["quantity"]),
                      "unit_price": unit_price, "line_total": round(unit_price * int(ln["quantity"]), 2)})
    total_units = sum(q["quantity"] for q in lines)
    subtotal = round(sum(q["line_total"] for q in lines), 2)
    rate = _bulk_discount_rate(total_units)
    discount = round(subtotal * rate, 2)
    STATE.quote = {
        "lines": lines,
        "total_units": total_units,
        "subtotal": subtotal,
        "discount_rate": rate,
        "discount_amount": discount,
        "total": round(subtotal - discount, 2),
        "excluded_not_carried": [ln["requested_item"] for ln in _requested_lines() if not ln["catalog_item"]],
    }
    return _json({"status": "quoted", **STATE.quote})


# ===========================================================================
# ORDER FULFILLMENT & FINANCIAL AGENT TOOLS
# ===========================================================================
def _split_fulfillable_lines():
    """Partition requested lines into supplyable quote lines vs excluded items (uncarried or unstockable)."""
    req = STATE.recorded_request
    if req is None:
        return [], [], ["no customer request has been recorded"]
    if not req["items"]:
        return [], [], ["we could not identify any specific items and quantities in your request"]
    if req.get("delivery_deadline") and STATE.request_date and req["delivery_deadline"] < STATE.request_date:
        return [], [], [f"the requested delivery date {req['delivery_deadline']} is before the request date {STATE.request_date}"]
    if STATE.quote is None:
        return [], [], ["no quote has been prepared for this order"]

    as_of = _as_of()
    excluded = [
        f"'{ln['requested_item']}' - {ln['not_carried_reason']}"
        for ln in req["items"] if not ln["catalog_item"]
    ]
    supplyable = []
    for q in STATE.quote["lines"]:
        item = q["item_name"]
        stock = _stock(item, as_of)
        planned = STATE.restock_plan.get(item, {}).get("quantity", 0)
        if stock + planned >= int(q["quantity"]):
            supplyable.append(q)
        else:
            excluded.append(f"'{item}' (requested {q['quantity']}, available + planned restock {stock + planned})")
    if not supplyable:
        return [], excluded, excluded or ["no requested items can be supplied by the deadline"]
    return supplyable, excluded, []


@tool
def record_customer_sale(decision: str, decline_reasons_json: str) -> str:
    """
    Finalize the order: either fulfill it (full or partial fulfillment of all supplyable carried items,
    booking planned supplier restocks and recording sales at quoted prices) or decline it.
    Fulfillment succeeds whenever at least one carried item can be supplied by the deadline (with
    current stock plus any planned restock); uncarried or unstockable items are excluded and not charged.

    Args:
        decision: "fulfill" (or "partial_fulfill") to complete the sale, or "decline" to decline the order.
        decline_reasons_json: JSON list of customer-friendly reasons when declining or noting excluded items. Use [] when fully fulfilling.
    """
    if STATE.fulfillment is not None:
        return _json({"status": "already_finalized", **STATE.fulfillment})
    decision = (decision or "").strip().lower()
    try:
        reasons = json.loads(decline_reasons_json) if decline_reasons_json else []
    except (json.JSONDecodeError, TypeError):
        reasons = [decline_reasons_json] if decline_reasons_json else []
    if isinstance(reasons, str):
        reasons = [reasons]
    reasons = [str(r) for r in reasons if str(r).strip()]

    if decision.startswith("decline"):
        STATE.fulfillment = {"fulfilled": False, "decision": "declined",
                             "reasons": reasons or ["we are unable to fulfill this order as requested"]}
        return _json({"status": "declined", **STATE.fulfillment})
    if not (decision.startswith("fulfil") or decision.startswith("partial") or decision.startswith("accept") or decision.startswith("confirm")):
        return _json({"status": "error", "issues": ["decision must be 'fulfill', 'partial_fulfill', or 'decline'."]})

    supplyable, excluded, blockers = _split_fulfillable_lines()
    if blockers:
        return _json({"status": "cannot_fulfill", "issues": blockers,
                      "hint": "Resolve via restocking if possible, otherwise call again with decision 'decline'."})

    as_of = _as_of()
    STATE.log_helper("get_cash_balance")
    cash_before = get_cash_balance(as_of)
    supplyable_names = {q["item_name"] for q in supplyable}
    restock_ids = []
    used_arrivals = [as_of]
    for item_name, plan in STATE.restock_plan.items():
        if item_name in supplyable_names:
            STATE.log_helper("create_transaction")
            restock_ids.append(create_transaction(plan["item_name"], "stock_orders", int(plan["quantity"]),
                                                  float(plan["cost"]), as_of))
            used_arrivals.append(plan["supplier_arrival"])

    total_units = sum(int(q["quantity"]) for q in supplyable)
    subtotal = round(sum(float(q["line_total"]) for q in supplyable), 2)
    disc_rate = _bulk_discount_rate(total_units)
    disc_amt = round(subtotal * disc_rate, 2)
    final_total = round(subtotal - disc_amt, 2)
    factor = 1.0 - disc_rate

    sale_ids = []
    for q in supplyable:
        STATE.log_helper("create_transaction")
        sale_ids.append(create_transaction(q["item_name"], "sales", int(q["quantity"]),
                                          round(float(q["line_total"]) * factor, 2), as_of))
    STATE.log_helper("get_cash_balance")
    cash_after = get_cash_balance(as_of)
    is_partial = len(excluded) > 0
    STATE.fulfillment = {
        "fulfilled": True,
        "decision": "partially_fulfilled" if is_partial else "fulfilled",
        "fulfilled_lines": supplyable,
        "excluded_items": excluded,
        "subtotal": subtotal,
        "discount_rate": disc_rate,
        "discount_amount": disc_amt,
        "final_total": final_total,
        "reasons": reasons,
        "sale_transaction_ids": sale_ids,
        "restock_transaction_ids": restock_ids,
        "cash_before": round(cash_before, 2),
        "cash_after": round(cash_after, 2),
        "delivery_date": max(used_arrivals),
    }
    return _json({"status": STATE.fulfillment["decision"], **STATE.fulfillment, "quote_total": final_total})


@tool
def generate_financial_summary() -> str:
    """
    Generate the company's financial summary as of the request date: cash balance, inventory value,
    total assets and top-selling products (internal use only).
    """
    as_of = _as_of()
    STATE.log_helper("generate_financial_report")
    report = generate_financial_report(as_of)
    return _json({
        "as_of_date": as_of,
        "cash_balance": round(report["cash_balance"], 2),
        "inventory_value": round(report["inventory_value"], 2),
        "total_assets": round(report["total_assets"], 2),
        "top_selling_products": report["top_selling_products"],
    })


# ===========================================================================
# LLM AGENTS
# ===========================================================================
REPORT_FORMAT = (
    'Finish by calling final_answer with ONLY a JSON object of this form: '
    '{"status": "<feasible|partially_feasible|infeasible|quoted|fulfilled|declined|needs_follow_up|...>", '
    '"findings": ["..."], "recommendations": ["..."], "issues": ["..."], "metrics": {<exact figures>}}. '
    "Base every figure on tool results; never invent numbers."
)

INVENTORY_INSTRUCTIONS = f"""You are the Inventory & Restocking Agent of Beaver's Choice Paper Company.
You receive a structured delegation from the Sales Orchestrator describing the recorded customer request
(items with exact catalog names, quantities, request date and delivery deadline).
Your job: decide whether the order can be supplied on time. Autonomously choose among your tools, and
normally use several of them: get_all_inventory_snapshot, check_item_stock (for each requested item),
estimate_supplier_delivery_date (when stock is short), check_cash_balance (before restocking),
order_restock_from_supplier (to restock a shortfall, typically the shortfall plus enough to restore the
minimum stock level), and list_catalog_items when unsure about an item.
IMPORTANT: Whenever a carried item has a shortfall (current_stock < requested_quantity), ALWAYS call
estimate_supplier_delivery_date for the shortfall (or shortfall plus minimum stock buffer), check cash
with check_cash_balance, and if supplier delivery is on or before the customer's deadline and affordable,
ALWAYS call order_restock_from_supplier so the item can be fulfilled on time!
Restock only items we carry and only if the supplier can deliver by the deadline and it is affordable.
Items marked not carried cannot be supplied.
{REPORT_FORMAT}
In metrics include per-item stock, shortfalls, planned restocks with supplier arrival dates, and the
earliest delivery date."""

QUOTING_INSTRUCTIONS = f"""You are the Quoting & Pricing Agent of Beaver's Choice Paper Company.
You receive a structured delegation from the Sales Orchestrator with the recorded customer request.
Your job: prepare an accurate quote with bulk discounts. Autonomously choose among your tools, and
normally use several: lookup_catalog_prices, check_item_stock, search_historical_quotes (use terms from
the item names and event context), and calculate_quote_with_bulk_discount (always call this to produce
the official quote). Compare the official quote with historical quotes and comment on it.
{REPORT_FORMAT}
In metrics include line items, quantities, unit prices, subtotal, discount rate, discount amount,
total and the historical average if available."""

FULFILLMENT_INSTRUCTIONS = f"""You are the Order Fulfillment & Financial Agent of Beaver's Choice Paper Company.
You receive a structured delegation from the Sales Orchestrator including the inventory and quoting
reports. Your job: decide whether to fulfill or decline the order, then record the outcome.
Autonomously choose among your tools, and normally use several: check_item_stock, check_cash_balance,
record_customer_sale (decision "fulfill" or "decline"), and generate_financial_summary after recording.
If all requested items can be supplied by the deadline, call record_customer_sale with decision "fulfill".
If some requested items are carried and can be supplied (via stock or planned restock) while other items are
not carried or cannot meet the deadline, call record_customer_sale with decision "partial_fulfill" so the
available items are fulfilled and the unavailable items are excluded and not charged.
Decline (decision "decline") only when NO requested items can be supplied by the deadline or record_customer_sale returns cannot_fulfill.
{REPORT_FORMAT}
In metrics include the decision, transaction counts, delivery date and the financial summary figures."""

ORCHESTRATOR_INSTRUCTIONS = f"""You are the Sales Orchestrator of Beaver's Choice Paper Company. You handle one
customer request end to end by delegating to specialist agents and reasoning over their structured reports.

Catalog of products we sell (exact names):
{CATALOG_TEXT}

Step A - Understand the request yourself (do not guess; read the text carefully): extract every requested
product, quantity and unit, the delivery deadline, the event context and any special requirements. Map each
product to an exact catalog name above (e.g. "A4 glossy paper" -> "Glossy paper", "8.5\"x11\" colored paper"
-> "Colored paper", "printer paper" -> "A4 paper" or "Standard copy paper" as appropriate, "poster board" ->
"Large poster paper (24x36 inches)", "streamers" -> "Party streamers", "table napkins" -> "Paper napkins").
Products we do not carry (e.g. A3 or A5 sizes, balloons, tickets, cardboard) get catalog_item "" with a
not_carried_reason. Convert reams to sheets (1 ream = {SHEETS_PER_REAM} sheets). Then call record_customer_request.
If it returns errors, correct your arguments and call it again.

Step B - Delegate using delegate_to_inventory_agent, delegate_to_quoting_agent and
delegate_to_order_fulfillment_agent. YOU decide which specialist to call, in which order, and whether to
re-delegate or follow up, based on the structured JSON reports they return (status, findings,
recommendations, issues, metrics). Typically inventory feasibility and a quote are needed before fulfillment,
but if a report shows a problem (e.g. items not carried, deadline impossible), you may decline through the
fulfillment agent or ask a specialist a follow-up question. If some requested items are available or restockable by the deadline while others are not carried or
short, instruct the fulfillment agent to partially fulfill the available items (decision "partial_fulfill")
and clearly note the excluded items in your reply. Decline the whole order only if no items can be supplied
by the deadline. MANDATORY: Every single request MUST call delegate_to_order_fulfillment_agent before you
give your final answer so the outcome is recorded.

Step C - Write the final customer-facing reply as your final answer (plain text, not JSON):
- If fulfilled: thank the customer, confirm the order, list each item with quantity, unit price and line
  total, the subtotal, the bulk discount (or note that 100+ units qualify), the total, and the estimated
  delivery date versus the requested date.
- If declined: politely explain the clear reasons, do not charge anything, and offer alternatives.
- Always give a rationale. Never reveal internal cash balances, costs, margins, supplier details,
  transaction IDs or errors.
If a specialist reports an LLM failure, say that the request could not be processed automatically and a
sales representative will follow up."""


def _extract_json_report(text) -> Dict | None:
    """Parse a specialist's final answer as a JSON report, if possible."""
    if isinstance(text, dict):
        return text
    s = str(text or "").strip()
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(s[start:end + 1])
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def _run_agent_with_retry(agent, task: str):
    """Run an LLM agent, retrying transient failures; raise LLMServiceError if all attempts fail."""
    last_exc = None
    for attempt in range(1, LLM_MAX_ATTEMPTS + 1):
        try:
            return agent.run(task)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            print(f"  [LLM] {agent.name} attempt {attempt}/{LLM_MAX_ATTEMPTS} failed: "
                  f"{type(exc).__name__}: {str(exc)[:200]}", flush=True)
            if attempt < LLM_MAX_ATTEMPTS:
                time.sleep(2 * attempt)
    raise LLMServiceError(f"{agent.name} failed after {LLM_MAX_ATTEMPTS} attempts: "
                          f"{type(last_exc).__name__}: {str(last_exc)[:200]}")


class AgentTeam:
    """Builds the LLM orchestrator and its three autonomous LLM specialist agents (smolagents)."""

    def __init__(self, model=None) -> None:
        self.model = model or build_model()
        common = dict(model=self.model, verbosity_level=-1)
        self.inventory_agent = ToolCallingAgent(
            tools=[list_catalog_items, check_item_stock, get_all_inventory_snapshot,
                   estimate_supplier_delivery_date, check_cash_balance, order_restock_from_supplier],
            name="inventory_agent", description="Inventory & restocking specialist.",
            instructions=INVENTORY_INSTRUCTIONS, max_steps=SPECIALIST_MAX_STEPS, **common)
        self.quoting_agent = ToolCallingAgent(
            tools=[lookup_catalog_prices, search_historical_quotes, calculate_quote_with_bulk_discount,
                   check_item_stock],
            name="quoting_agent", description="Quoting & pricing specialist.",
            instructions=QUOTING_INSTRUCTIONS, max_steps=SPECIALIST_MAX_STEPS, **common)
        self.fulfillment_agent = ToolCallingAgent(
            tools=[check_item_stock, check_cash_balance, record_customer_sale, generate_financial_summary],
            name="order_fulfillment_agent", description="Order fulfillment & financial specialist.",
            instructions=FULFILLMENT_INSTRUCTIONS, max_steps=SPECIALIST_MAX_STEPS, **common)

        team = self

        def _delegate(agent_key: str, agent, task_from_orchestrator: str) -> str:
            """Run a specialist LLM agent on a structured delegation and return its structured report."""
            delegation = {
                "to": agent.name,
                "task_from_orchestrator": task_from_orchestrator,
                "request_date": STATE.request_date,
                "recorded_request": STATE.recorded_request,
                "inventory_report": STATE.inventory_report if agent_key != "inventory" else None,
                "quote": STATE.quote,
                "fulfillment": STATE.fulfillment,
            }
            print(f"  [Orchestrator -> {agent.name}] {str(task_from_orchestrator)[:300]}", flush=True)
            try:
                answer = _run_agent_with_retry(agent, "Delegation message (JSON):\n" + _json(delegation))
            except LLMServiceError as exc:
                STATE.llm_error = str(exc)
                report = {"agent": agent.name, "status": "llm_failure", "findings": [],
                          "recommendations": [], "issues": [str(exc)], "metrics": {}}
                STATE.delegations.append(report)
                return _json(report)
            report = _extract_json_report(answer) or {
                "status": "unstructured_reply", "findings": [str(answer)], "recommendations": [],
                "issues": [], "metrics": {}}
            report.setdefault("agent", agent.name)
            # Attach authoritative system state so the orchestrator reasons over exact figures.
            report["system_state"] = {
                "inventory_restock_plan": list(STATE.restock_plan.values()),
                "quote": STATE.quote,
                "fulfillment": STATE.fulfillment,
            }
            if agent_key == "inventory":
                STATE.inventory_report = report
            STATE.delegations.append({"agent": agent.name, "status": report.get("status")})
            print(f"  [{agent.name} -> Orchestrator] status={report.get('status')} "
                  f"issues={report.get('issues')}", flush=True)
            return _json(report)

        @tool
        def delegate_to_inventory_agent(task: str) -> str:
            """
            Delegate to the Inventory & Restocking Agent (stock checks, restocking, supplier lead times).
            Returns its structured JSON report.

            Args:
                task: What you want the inventory agent to determine or follow up on.
            """
            if STATE.recorded_request is None:
                return _json({"status": "error", "issues": ["Call record_customer_request first."]})
            return _delegate("inventory", team.inventory_agent, task)

        @tool
        def delegate_to_quoting_agent(task: str) -> str:
            """
            Delegate to the Quoting & Pricing Agent (catalog prices, historical quotes, bulk discounts).
            Returns its structured JSON report.

            Args:
                task: What you want the quoting agent to determine or follow up on.
            """
            if STATE.recorded_request is None:
                return _json({"status": "error", "issues": ["Call record_customer_request first."]})
            return _delegate("quoting", team.quoting_agent, task)

        @tool
        def delegate_to_order_fulfillment_agent(task: str) -> str:
            """
            Delegate to the Order Fulfillment & Financial Agent (fulfill or decline and record the order).
            Returns its structured JSON report.

            Args:
                task: What you want the fulfillment agent to do, e.g. fulfill, or decline with reasons.
            """
            if STATE.recorded_request is None:
                return _json({"status": "error", "issues": ["Call record_customer_request first."]})
            return _delegate("fulfillment", team.fulfillment_agent, task)

        self.orchestrator = ToolCallingAgent(
            tools=[record_customer_request, list_catalog_items, delegate_to_inventory_agent,
                   delegate_to_quoting_agent, delegate_to_order_fulfillment_agent],
            name="orchestrator", description="Coordinates the sales team.",
            instructions=ORCHESTRATOR_INSTRUCTIONS, max_steps=ORCHESTRATOR_MAX_STEPS, **common)
        self.delegation_tools = [delegate_to_inventory_agent, delegate_to_quoting_agent,
                                 delegate_to_order_fulfillment_agent]

    @property
    def agents(self) -> list:
        return [self.orchestrator, self.inventory_agent, self.quoting_agent, self.fulfillment_agent]


# ---------------------------------------------------------------------------
# Customer-response safety filter (output validation only)
# ---------------------------------------------------------------------------
SENSITIVE_PATTERNS = [
    re.compile(p, re.I) for p in (
        r"cash", r"margin", r"markup", r"profit", r"\bcost", r"supplier", r"restock",
        r"stock_orders", r"traceback", r"exception", r"transaction id", r"munder_difflin\.db",
        r"api[_ ]key",
    )
]


def sanitize_response(text: str) -> str:
    """Drop lines that would leak internal financial/operational details."""
    safe = [line for line in str(text).splitlines()
            if line.strip().startswith("Reason") or not any(p.search(line) for p in SENSITIVE_PATTERNS)]
    return "\n".join(safe).strip()


LLM_FAILURE_REPLY = ("Thank you for your request. We could not process it automatically right now; "
                     "a sales representative will follow up with you shortly.")


def call_multi_agent_system(request_with_date: str, team: "AgentTeam | None" = None,
                            request_date: str | None = None) -> str:
    """
    Entry point: the LLM orchestrator receives the raw request and autonomously delegates to the
    specialist agents. There is NO deterministic fallback orchestration: if the LLM fails, the
    failure is reported explicitly.
    """
    STATE.reset(request_with_date, _iso_date(request_date))
    if team is None:
        STATE.llm_error = "No LLM agent team available (missing API key)."
        print(f"  [LLM ERROR] {STATE.llm_error}", flush=True)
        STATE.fulfillment = {"fulfilled": False, "decision": "llm_failure", "reasons": [STATE.llm_error]}
        return LLM_FAILURE_REPLY
    try:
        answer = _run_agent_with_retry(
            team.orchestrator,
            f"Handle this customer request and reply to the customer.\n"
            f"Request date: {STATE.request_date}\n\nCustomer request:\n{request_with_date}")
    except LLMServiceError as exc:
        STATE.llm_error = str(exc)
        print(f"  [LLM ERROR] Orchestrator failed: {exc}", flush=True)
        STATE.fulfillment = {"fulfilled": False, "decision": "llm_failure", "reasons": [str(exc)]}
        return LLM_FAILURE_REPLY
    if STATE.fulfillment is None:
        # The orchestrator ended without the fulfillment agent recording an outcome. Do not run any
        # deterministic completion; report it so the result is transparent.
        STATE.fulfillment = {"fulfilled": False, "decision": "not_finalized",
                             "reasons": ["the agent team did not record a fulfillment decision"]}
        print("  [WARN] Orchestrator finished without a recorded fulfillment decision.", flush=True)
    response = sanitize_response(str(answer or "")) or LLM_FAILURE_REPLY
    print(f"  [Trace] delegations: {STATE.delegations}", flush=True)
    return response


# Run your test scenarios by writing them here. Make sure to keep track of them.

def run_test_scenarios():

    print("Initializing Database...", flush=True)
    init_database(db_engine)  # starter bug fix: db_engine argument is required
    try:
        quote_requests_sample = pd.read_csv("quote_requests_sample.csv")
        quote_requests_sample["request_date"] = pd.to_datetime(
            quote_requests_sample["request_date"], format="%m/%d/%y", errors="coerce"
        )
        quote_requests_sample.dropna(subset=["request_date"], inplace=True)
        quote_requests_sample = quote_requests_sample.sort_values("request_date")
    except Exception as e:
        print(f"FATAL: Error loading test data: {e}")
        return

    # Get initial state
    initial_date = quote_requests_sample["request_date"].min().strftime("%Y-%m-%d")
    report = generate_financial_report(initial_date)
    current_cash = report["cash_balance"]
    current_inventory = report["inventory_value"]

    ############
    ############
    ############
    # INITIALIZE YOUR MULTI AGENT SYSTEM HERE
    ############
    ############
    ############
    team = None
    if get_api_key():
        try:
            team = AgentTeam()
            print(f"Initialized LLM multi-agent team: {[a.name for a in team.agents]} "
                  f"(smolagents ToolCallingAgent, model {MODEL_ID})", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"ERROR: could not initialize the LLM agents: {type(e).__name__}: {e}", flush=True)
    else:
        print("ERROR: no UDACITY_OPENAI_API_KEY / OPENAI_API_KEY found. The LLM agents cannot run; "
              "there is no deterministic fallback.", flush=True)

    results = []
    fulfilled_count = 0
    for idx, row in quote_requests_sample.iterrows():
        request_date = row["request_date"].strftime("%Y-%m-%d")

        print(f"\n=== Request {idx+1} ===", flush=True)
        print(f"Context: {row['job']} organizing {row['event']}")
        print(f"Request Date: {request_date}")
        print(f"Cash Balance: ${current_cash:.2f}")
        print(f"Inventory Value: ${current_inventory:.2f}", flush=True)

        # Process request
        request_with_date = f"{row['request']} (Date of request: {request_date})"

        ############
        ############
        ############
        # USE YOUR MULTI AGENT SYSTEM TO HANDLE THE REQUEST
        ############
        ############
        ############

        response = call_multi_agent_system(request_with_date, team=team, request_date=request_date)
        fulfilled = bool((STATE.fulfillment or {}).get("fulfilled"))
        status = "fulfilled" if fulfilled else "unfulfilled"
        fulfilled_count += int(fulfilled)

        # Update state
        report = generate_financial_report(request_date)
        current_cash = report["cash_balance"]
        current_inventory = report["inventory_value"]

        print(f"Status: {status} ({(STATE.fulfillment or {}).get('decision')})")
        print(f"Response: {response}")
        print(f"Updated Cash: ${current_cash:.2f}")
        print(f"Updated Inventory: ${current_inventory:.2f}", flush=True)

        results.append(
            {
                "request_id": idx + 1,
                "request_date": request_date,
                "cash_balance": current_cash,
                "inventory_value": current_inventory,
                "status": status,
                "response": response,
            }
        )

    # Final report
    final_date = quote_requests_sample["request_date"].max().strftime("%Y-%m-%d")
    final_report = generate_financial_report(final_date)
    print("\n===== FINAL FINANCIAL REPORT =====")
    print(f"Final Cash: ${final_report['cash_balance']:.2f}")
    print(f"Final Inventory: ${final_report['inventory_value']:.2f}")
    print(f"Requests fulfilled: {fulfilled_count}/{len(results)}", flush=True)

    # Save results
    pd.DataFrame(results).to_csv("test_results.csv", index=False)
    print("Saved test_results.csv", flush=True)
    return results


if __name__ == "__main__":
    results = run_test_scenarios()

