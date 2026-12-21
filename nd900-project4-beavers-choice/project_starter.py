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
########################
########################
# YOUR MULTI AGENT STARTS HERE
########################
########################
########################

import json
import re
import warnings

# ---------------------------------------------------------------------------
# Environment and model setup
# ---------------------------------------------------------------------------
# The API key is read from the environment (or a local .env file that is never
# committed). Nothing secret is hard-coded in this file.
dotenv.load_dotenv()

MODEL_ID = os.getenv("BEAVERS_MODEL_ID", "gpt-4o-mini")
OPENAI_API_BASE = os.getenv("OPENAI_BASE_URL", "https://openai.vocareum.com/v1")


def get_api_key() -> str | None:
    """Return the OpenAI-compatible API key from the environment, if present."""
    return os.getenv("UDACITY_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")


def build_model():
    """Create the smolagents model used by every agent (gpt-4o-mini via the Udacity proxy)."""
    from smolagents import OpenAIServerModel

    return OpenAIServerModel(
        model_id=MODEL_ID,
        api_base=OPENAI_API_BASE,
        api_key=get_api_key() or "missing-api-key",
    )


# ---------------------------------------------------------------------------
# Catalog knowledge (built from the starter paper_supplies list)
# ---------------------------------------------------------------------------
CATALOG: Dict[str, Dict] = {item["item_name"]: item for item in paper_supplies}

# Retail price = catalog unit price x markup.
RETAIL_MARKUP = 1.40
# Bulk discount tiers on the TOTAL number of units in an order: (min_units, discount_rate)
BULK_DISCOUNT_TIERS = [(5000, 0.15), (2000, 0.10), (1000, 0.07), (500, 0.05), (100, 0.03)]
# Never spend more than this share of available cash on supplier restocks.
MAX_RESTOCK_CASH_SHARE = 0.80
SHEETS_PER_REAM = 500

# Paper sizes we do not carry (the catalog only has A4 / letter / legal formats).
UNSUPPORTED_SIZES = {
    "a3": "A3 size",
    "a5": "A5 size",
    "a2": "A2 size",
    "a1": "A1 size",
    "a0": "A0 size",
    "a6": "A6 size",
}
# Products we do not sell at all.
NON_CATALOG_PRODUCTS = {
    "balloon": "balloons",
    "ticket": "tickets",
    "cardboard": "cardboard",
    "marker": "markers",
    "stapler": "staplers",
    "candle": "candles",
}

# Keyword -> exact catalog item. ORDER MATTERS: first match wins, so specific
# multi-word products come before generic paper types.
ITEM_KEYWORDS: List[tuple] = [
    ("washi", "Decorative adhesive tape (washi tape)"),
    ("adhesive tape", "Decorative adhesive tape (washi tape)"),
    ("streamer", "Party streamers"),
    ("napkin", "Paper napkins"),
    ("envelope", "Envelopes"),
    ("flyer", "Flyers"),
    ("flier", "Flyers"),
    ("plate", "Paper plates"),
    ("disposable cup", "Disposable cups"),
    ("cup", "Paper cups"),
    ("table cover", "Table covers"),
    ("tablecloth", "Table covers"),
    ("invitation", "Invitation cards"),
    ("sticky note", "Sticky notes"),
    ("notepad", "Notepads"),
    ("name tag", "Name tags with lanyards"),
    ("lanyard", "Name tags with lanyards"),
    ("party bag", "Paper party bags"),
    ("folder", "Presentation folders"),
    ("100 lb", "100 lb cover stock"),
    ("100lb", "100 lb cover stock"),
    ("cover stock", "100 lb cover stock"),
    ("80 lb", "80 lb text paper"),
    ("80lb", "80 lb text paper"),
    ("250 gsm", "250 gsm cardstock"),
    ("220 gsm", "220 gsm poster paper"),
    ("24x36", "Large poster paper (24x36 inches)"),
    ("24 x 36", "Large poster paper (24x36 inches)"),
    ('24" x 36', "Large poster paper (24x36 inches)"),
    ("poster board", "Large poster paper (24x36 inches)"),
    ("posterboard", "Large poster paper (24x36 inches)"),
    ("banner roll", "Rolls of banner paper (36-inch width)"),
    ("rolls of banner", "Rolls of banner paper (36-inch width)"),
    ("roll of banner", "Rolls of banner paper (36-inch width)"),
    ("banner", "Banner paper"),
    ("poster", "Poster paper"),
    ("photo", "Photo paper"),
    ("construction", "Construction paper"),
    ("crepe", "Crepe paper"),
    ("kraft", "Kraft paper"),
    ("butcher", "Butcher paper"),
    ("glitter", "Glitter paper"),
    ("wrapping", "Wrapping paper"),
    ("patterned", "Patterned paper"),
    ("letterhead", "Letterhead paper"),
    ("legal", "Legal-size paper"),
    ("glossy", "Glossy paper"),
    ("matte", "Matte paper"),
    ("heavyweight", "Heavyweight paper"),
    ("cardstock", "Cardstock"),
    ("card stock", "Cardstock"),
    ("recycled", "Recycled paper"),
    ("eco-friendly", "Eco-friendly paper"),
    ("eco friendly", "Eco-friendly paper"),
    ("uncoated", "Uncoated paper"),
    ("bright", "Bright-colored paper"),
    ("decorative", "Decorative paper"),
    ("colored", "Colored paper"),
    ("coloured", "Colored paper"),
    ("colorful", "Colored paper"),
    ("colourful", "Colored paper"),
]


def normalize_item_name(description: str) -> Dict:
    """
    Map a free-text item description from a customer to an exact catalog item name.

    Returns a dict with keys:
      - item_name: exact catalog name, or None when the item is not carried
      - reason: customer-safe explanation when item_name is None
    """
    desc = " " + description.lower().strip() + " "
    for key, label in UNSUPPORTED_SIZES.items():
        if re.search(rf"\b{key}\b", desc):
            return {"item_name": None, "reason": f"we do not carry {label} paper"}
    for key, label in NON_CATALOG_PRODUCTS.items():
        if key in desc:
            return {"item_name": None, "reason": f"we do not sell {label}"}
    for key, item in ITEM_KEYWORDS:
        if key in desc:
            return {"item_name": item, "reason": ""}
    # Generic printer / copy / writing paper -> A4, letter or standard copy paper
    if any(k in desc for k in ("printer", "printing", "copy paper", "writing paper")):
        if re.search(r"\bletter\b|8\.5", desc):
            return {"item_name": "Letter-sized paper", "reason": ""}
        if re.search(r"\ba4\b", desc):
            return {"item_name": "A4 paper", "reason": ""}
        if "standard" in desc:
            return {"item_name": "Standard copy paper", "reason": ""}
        return {"item_name": "A4 paper", "reason": ""}
    if re.search(r"\bletter[- ]sized?\b|8\.5", desc):
        return {"item_name": "Letter-sized paper", "reason": ""}
    if re.search(r"\ba4\b", desc):
        return {"item_name": "A4 paper", "reason": ""}
    return {"item_name": None, "reason": "we could not match it to an item in our catalog"}


# ---------------------------------------------------------------------------
# Deterministic request parsing (dates, quantities, items)
# ---------------------------------------------------------------------------
MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MONTH_RE = "|".join(sorted(MONTHS, key=len, reverse=True))
REQUEST_DATE_RE = re.compile(r"Date of request:\s*(\d{4}-\d{2}-\d{2})")
DEADLINE_TEXT_RE = re.compile(
    rf"\b(?:by|before|on|no later than)\s+({_MONTH_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})",
    re.I,
)
DEADLINE_ISO_RE = re.compile(r"\b(?:by|before|on|no later than)\s+(\d{4}-\d{2}-\d{2})", re.I)
DEADLINE_US_RE = re.compile(r"\b(?:by|before|on|no later than)\s+(\d{1,2})/(\d{1,2})/(\d{2,4})", re.I)

QTY_RE = re.compile(
    r"(?<![\w.$\"'x])(\d{1,3}(?:,\d{3})+|\d+)\s*"
    r"(sheets?|rolls?|reams?|packets?|packs?|boxes|box|units?|pieces?|pads?)?\s*"
    r"(?:of\s+)?",
    re.I,
)
SEGMENT_END_RE = re.compile(
    r"\b(for|we|i|please|thank|delivered|delivery|needed|need|ensure|confirm)\b|\.(?!\d)|;", re.I
)


def parse_request_date(text: str) -> str | None:
    """Extract the ISO request date appended by the evaluation loop."""
    m = REQUEST_DATE_RE.search(text)
    return m.group(1) if m else None


def parse_deadline(text: str) -> str | None:
    """Extract the customer's requested delivery date as ISO YYYY-MM-DD, if any."""
    m = DEADLINE_TEXT_RE.search(text)
    if m:
        try:
            return datetime(int(m.group(3)), MONTHS[m.group(1).lower()], int(m.group(2))).strftime("%Y-%m-%d")
        except ValueError:
            return None
    m = DEADLINE_ISO_RE.search(text)
    if m:
        return m.group(1)
    m = DEADLINE_US_RE.search(text)
    if m:
        year = int(m.group(3))
        year += 2000 if year < 100 else 0
        try:
            return datetime(year, int(m.group(1)), int(m.group(2))).strftime("%Y-%m-%d")
        except ValueError:
            return None
    return None


def extract_line_items(text: str) -> List[Dict]:
    """
    Find every (quantity, description) pair in a customer request.

    Handles bullets, comma lists, "and"/"along with" lists, thousands separators,
    sizes such as 8.5"x11" or 24" x 36", and percentages such as "100% recycled".
    """
    body = REQUEST_DATE_RE.sub(" ", text)
    matches = []
    for m in QTY_RE.finditer(body):
        rest = body[m.end():]
        if rest.startswith("%"):
            continue  # "100% recycled"
        if re.match(r"\s*[\"']?\s*x\s*\d", rest, re.I):
            continue  # "24 x 36" size
        if body[m.end(1): m.end(1) + 1] in ('"', "'"):
            continue  # 8.5"x11"
        if not m.group(2) and not rest[:1].isalpha():
            continue
        matches.append(m)

    items = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        segment = body[m.end(): end]
        stop = SEGMENT_END_RE.search(segment)
        if stop:
            segment = segment[: stop.start()]
        desc = re.sub(r"\s+", " ", segment).strip(" \n-,:.&")
        desc = re.sub(r"(,?\s*\b(and|along with|plus)\b)$", "", desc, flags=re.I).strip(" ,")
        if len(desc) < 3:
            continue
        qty = int(m.group(1).replace(",", ""))
        unit = (m.group(2) or "units").lower()
        if unit.startswith("ream"):
            qty *= SHEETS_PER_REAM
            unit = "sheets (converted from reams)"
        items.append({"quantity": qty, "unit": unit, "description": desc})
    return items


# ---------------------------------------------------------------------------
# Shared request context: the orchestrator and workers communicate through it
# ---------------------------------------------------------------------------
class RequestContext:
    """Holds all state for one customer request as it moves between agents."""

    def __init__(self) -> None:
        self.reset("", None)

    def reset(self, request_text: str, request_date: str | None) -> None:
        self.request_text = request_text
        self.request_date = request_date
        self.deadline: str | None = None
        self.lines: List[Dict] = []
        self.inventory: Dict | None = None
        self.quote: Dict | None = None
        self.fulfillment: Dict | None = None
        self.trace: List[str] = []
        self.helper_calls: Dict[str, int] = {}

    def log_helper(self, name: str) -> None:
        self.helper_calls[name] = self.helper_calls.get(name, 0) + 1


CTX = RequestContext()


def _stock(item_name: str, as_of: str) -> int:
    CTX.log_helper("get_stock_level")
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


# ---------------------------------------------------------------------------
# Intake (orchestrator responsibility): parse and normalize the request
# ---------------------------------------------------------------------------
def parse_request(request_text: str, llm_items: List[Dict] | None = None,
                  llm_deadline: str | None = None) -> Dict:
    """
    Orchestrator intake step. Combines the LLM's reading of the request (item
    descriptions, quantities, deadline) with deterministic parsing, then maps
    every item to an exact catalog name.
    """
    # Always parse the original customer request held in the context; the text an LLM
    # passes may be truncated or repeat the request (which would duplicate quantities).
    request_text = CTX.request_text or request_text
    CTX.request_date = CTX.request_date or parse_request_date(request_text)
    deadline = parse_deadline(request_text)
    if not deadline and llm_deadline:
        try:
            deadline = datetime.fromisoformat(str(llm_deadline)[:10]).strftime("%Y-%m-%d")
        except ValueError:
            deadline = None
    CTX.deadline = deadline

    raw_items = extract_line_items(request_text)
    # If the regex parser found nothing but the LLM extracted items, trust the LLM list.
    if not raw_items and llm_items:
        for it in llm_items:
            if not isinstance(it, dict):
                continue
            try:
                q = int(it.get("quantity", 0))
            except (TypeError, ValueError):
                q = 0
            if q > 0 and it.get("description"):
                raw_items.append({"quantity": q, "unit": "units", "description": str(it["description"])})

    lines = []
    for raw in raw_items:
        match = normalize_item_name(raw["description"])
        lines.append({**raw, "item_name": match["item_name"], "unmatched_reason": match["reason"]})

    # Merge duplicate catalog items (e.g. "A4 printer paper" requested twice)
    merged: Dict[str, Dict] = {}
    final_lines: List[Dict] = []
    for ln in lines:
        if ln["item_name"] and ln["item_name"] in merged:
            merged[ln["item_name"]]["quantity"] += ln["quantity"]
            continue
        if ln["item_name"]:
            merged[ln["item_name"]] = ln
        final_lines.append(ln)
    CTX.lines = final_lines
    CTX.trace.append("orchestrator: parsed request")
    return {
        "request_date": CTX.request_date,
        "delivery_deadline": CTX.deadline,
        "items": [
            {"requested": ln["description"], "quantity": ln["quantity"],
             "catalog_item": ln["item_name"] or f"NOT CARRIED ({ln['unmatched_reason']})"}
            for ln in final_lines
        ],
    }


# ---------------------------------------------------------------------------
# Inventory agent logic
# ---------------------------------------------------------------------------
def assess_inventory() -> Dict:
    """
    Inventory agent core logic: snapshot inventory, check each item's stock,
    decide reorders and validate supplier lead time against the deadline.
    Uses helpers: get_all_inventory, get_stock_level, get_supplier_delivery_date, get_cash_balance.
    """
    if CTX.inventory is not None:  # idempotent within one request
        return CTX.inventory
    if not CTX.lines and "orchestrator: parsed request" not in CTX.trace:
        parse_request(CTX.request_text)
    as_of = CTX.request_date
    CTX.log_helper("get_all_inventory")
    snapshot = get_all_inventory(as_of)
    CTX.log_helper("get_cash_balance")
    cash = get_cash_balance(as_of)
    min_levels = _min_stock_levels()

    issues: List[str] = []
    assessments: List[Dict] = []
    if not CTX.lines:
        issues.append("we could not identify any specific items and quantities in your request")
    if CTX.deadline and CTX.request_date and CTX.deadline < CTX.request_date:
        issues.append(f"the requested delivery date {CTX.deadline} is before the request date {CTX.request_date}")

    total_restock_cost = 0.0
    for ln in CTX.lines:
        if not ln["item_name"]:
            issues.append(f"'{ln['description']}' - {ln['unmatched_reason']}")
            assessments.append({**ln, "status": "not_carried"})
            continue
        item = ln["item_name"]
        qty = int(ln["quantity"])
        stock = _stock(item, as_of)
        unit_cost = float(CATALOG[item]["unit_price"])
        shortfall = max(0, qty - stock)
        reorder_qty = 0
        supplier_date = None
        if shortfall > 0:
            # Reorder the shortfall plus enough to restore the minimum stock level.
            reorder_qty = shortfall + max(min_levels.get(item, 100), 0)
            CTX.log_helper("get_supplier_delivery_date")
            supplier_date = get_supplier_delivery_date(as_of, reorder_qty)
            if CTX.deadline and supplier_date > CTX.deadline:
                issues.append(
                    f"{item}: the requested quantity exceeds what we can supply by {CTX.deadline}; "
                    f"the earliest we could deliver it is {supplier_date}"
                )
        else:
            # No shortfall, but restock if the sale would push stock below the minimum level.
            remaining = stock - qty
            min_level = min_levels.get(item, 0)
            if min_level and remaining < min_level:
                candidate = (min_level - remaining) + min_level  # refill to about 2x minimum
                CTX.log_helper("get_supplier_delivery_date")
                cand_date = get_supplier_delivery_date(as_of, candidate)
                if not CTX.deadline or cand_date <= CTX.deadline:
                    reorder_qty, supplier_date = candidate, cand_date
        restock_cost = round(reorder_qty * unit_cost, 2)
        total_restock_cost += restock_cost
        assessments.append({
            **ln,
            "status": "restock_required" if shortfall > 0 else "in_stock",
            "stock_on_hand": stock,
            "shortfall": shortfall,
            "reorder_qty": reorder_qty,
            "supplier_delivery_date": supplier_date,
            "restock_cost": restock_cost,
        })

    total_restock_cost = round(total_restock_cost, 2)
    if total_restock_cost > 0 and total_restock_cost > cash * MAX_RESTOCK_CASH_SHARE:
        issues.append("we cannot source the required supplies at this time")

    if issues:
        earliest = None
    else:
        dates = [as_of] + [a["supplier_delivery_date"] for a in assessments
                           if a.get("shortfall", 0) > 0 and a.get("supplier_delivery_date")]
        earliest = max(dates)

    CTX.inventory = {
        "assessments": assessments,
        "issues": issues,
        "feasible": not issues,
        "total_restock_cost": total_restock_cost,
        "earliest_delivery_date": earliest,
        "inventory_snapshot_items": len(snapshot),
    }
    CTX.trace.append("inventory_agent: assessed stock, reorders and lead times")
    return CTX.inventory


# ---------------------------------------------------------------------------
# Quoting agent logic
# ---------------------------------------------------------------------------
def bulk_discount_rate(total_units: int) -> float:
    """Return the bulk discount rate for an order with total_units units."""
    for min_units, rate in BULK_DISCOUNT_TIERS:
        if total_units >= min_units:
            return rate
    return 0.0


def prepare_quote() -> Dict:
    """
    Quoting agent core logic: price each carried item at retail, apply the bulk
    discount tier, and consult historical quotes for reference.
    Uses helper: search_quote_history.
    """
    if CTX.quote is not None:  # idempotent within one request
        return CTX.quote
    carried = [ln for ln in CTX.lines if ln["item_name"]]
    quote_lines = []
    for ln in carried:
        unit_price = round(float(CATALOG[ln["item_name"]]["unit_price"]) * RETAIL_MARKUP, 4)
        quote_lines.append({
            "item_name": ln["item_name"],
            "quantity": int(ln["quantity"]),
            "unit_price": unit_price,
            "line_total": round(unit_price * int(ln["quantity"]), 2),
        })
    total_units = sum(q["quantity"] for q in quote_lines)
    subtotal = round(sum(q["line_total"] for q in quote_lines), 2)
    rate = bulk_discount_rate(total_units)
    discount = round(subtotal * rate, 2)
    total = round(subtotal - discount, 2)

    history = []
    if carried:
        terms = sorted({w for ln in carried for w in ln["item_name"].lower().split()
                        if len(w) > 3 and w not in {"paper", "with"}})[:4]
        try:
            # search_quote_history ANDs the terms, so search each term separately and merge.
            seen = set()
            for term in (terms or ["paper"]):
                CTX.log_helper("search_quote_history")
                for h in search_quote_history([term], limit=3):
                    key = h.get("original_request")
                    if key not in seen:
                        seen.add(key)
                        history.append(h)
        except Exception:
            history = []
    hist_amounts = [float(h["total_amount"]) for h in history if h.get("total_amount") is not None]

    CTX.quote = {
        "lines": quote_lines,
        "total_units": total_units,
        "subtotal": subtotal,
        "discount_rate": rate,
        "discount_amount": discount,
        "total": total,
        "history_matches": len(history),
        "history_avg_amount": round(sum(hist_amounts) / len(hist_amounts), 2) if hist_amounts else None,
    }
    CTX.trace.append("quoting_agent: priced order with bulk discount")
    return CTX.quote


# ---------------------------------------------------------------------------
# Sales / fulfillment agent logic
# ---------------------------------------------------------------------------
def finalize_order() -> Dict:
    """
    Sales agent core logic: if inventory and quote allow it, record supplier
    restocks and sales, then verify the cash balance moved.
    Uses helpers: create_transaction, get_cash_balance, generate_financial_report.
    """
    if CTX.fulfillment is not None:  # idempotent: never book the same order twice
        return CTX.fulfillment
    inv, quote = CTX.inventory, CTX.quote
    if inv is None or quote is None:
        CTX.fulfillment = {"fulfilled": False, "reasons": ["we could not complete processing of this request"]}
        return CTX.fulfillment
    if not inv["feasible"]:
        CTX.fulfillment = {"fulfilled": False, "reasons": inv["issues"]}
        CTX.trace.append("sales_agent: order declined")
        return CTX.fulfillment

    as_of = CTX.request_date
    CTX.log_helper("get_cash_balance")
    cash_before = get_cash_balance(as_of)

    restock_ids = []
    for a in inv["assessments"]:
        if a.get("reorder_qty", 0) > 0:
            CTX.log_helper("create_transaction")
            restock_ids.append(create_transaction(
                a["item_name"], "stock_orders", int(a["reorder_qty"]), float(a["restock_cost"]), as_of))

    sale_ids = []
    factor = 1 - quote["discount_rate"]
    for q in quote["lines"]:
        CTX.log_helper("create_transaction")
        sale_ids.append(create_transaction(
            q["item_name"], "sales", int(q["quantity"]), round(q["line_total"] * factor, 2), as_of))

    CTX.log_helper("get_cash_balance")
    cash_after = get_cash_balance(as_of)
    CTX.log_helper("generate_financial_report")
    report = generate_financial_report(as_of)
    CTX.fulfillment = {
        "fulfilled": True,
        "reasons": [],
        "sale_transaction_ids": sale_ids,
        "restock_transaction_ids": restock_ids,
        "cash_before": cash_before,
        "cash_after": cash_after,
        "report_cash_balance": report["cash_balance"],
        "delivery_date": inv["earliest_delivery_date"],
    }
    CTX.trace.append("sales_agent: order fulfilled and transactions recorded")
    return CTX.fulfillment


# ---------------------------------------------------------------------------
# Customer-safe response composer
# ---------------------------------------------------------------------------
def _money(value: float) -> str:
    return "$" + f"{value:,.2f}"


SENSITIVE_PATTERNS = [
    re.compile(p, re.I) for p in (
        r"cash", r"margin", r"markup", r"profit", r"\bcost", r"supplier", r"reorder",
        r"restock", r"stock_orders", r"traceback", r"exception", r"\berror", r"transaction id",
        r"munder_difflin\.db", r"api[_ ]key",
    )
]


def compose_customer_response() -> str:
    """Build a polite, complete customer reply that never leaks internal data."""
    f = CTX.fulfillment or {"fulfilled": False, "reasons": ["we could not process this request"]}
    quote = CTX.quote
    header = f"Thank you for your request of {CTX.request_date}."
    if f["fulfilled"] and quote:
        lines = [header, "", "Good news - your order is confirmed! Order summary:"]
        for q in quote["lines"]:
            lines.append(f"  - {q['quantity']:,} x {q['item_name']} @ {_money(q['unit_price'])}"
                         f" = {_money(q['line_total'])}")
        lines.append(f"Subtotal: {_money(quote['subtotal'])}")
        if quote["discount_rate"] > 0:
            lines.append(
                f"Bulk discount ({quote['discount_rate'] * 100:.0f}% on {quote['total_units']:,} units): "
                f"-{_money(quote['discount_amount'])}")
        else:
            lines.append("Bulk discount: none (orders of 100+ units qualify for bulk savings)")
        lines.append(f"Total: {_money(quote['total'])}")
        delivery = f.get("delivery_date") or CTX.request_date
        if CTX.deadline:
            lines.append(f"Estimated delivery: {delivery} (requested by {CTX.deadline}).")
        else:
            lines.append(f"Estimated delivery: {delivery}.")
        lines.append("We appreciate your business and look forward to serving you again!")
        response = "\n".join(lines)
    else:
        reasons = f.get("reasons") or ["we could not process this request"]
        lines = [header, "", "We are sorry, but we are unable to fulfill this order as requested."]
        lines.append("Reason(s):")
        for r in reasons:
            lines.append(f"  - {r}")
        if quote and quote["lines"] and CTX.lines and all(ln["item_name"] for ln in CTX.lines):
            lines.append(f"For reference, the requested items would be quoted at {_money(quote['total'])} "
                         f"(including any bulk discount).")
        lines.append("No charge has been made. We would be happy to quote an alternative "
                     "(for example, substituting an item from our catalog or adjusting quantities or dates).")
        response = "\n".join(lines)
    return sanitize_response(response)


def sanitize_response(text: str) -> str:
    """Drop any line that would leak internal financial/operational details or errors."""
    safe = []
    for line in str(text).splitlines():
        if any(p.search(line) for p in SENSITIVE_PATTERNS) and not line.strip().startswith("Reason"):
            continue
        safe.append(line)
    return "\n".join(safe).strip()


# ---------------------------------------------------------------------------
# smolagents tools (thin wrappers over the logic above, per framework conventions)
# ---------------------------------------------------------------------------
from smolagents import ToolCallingAgent, tool  # noqa: E402


@tool
def parse_customer_request(request_text: str, items_json: str, delivery_deadline: str) -> str:
    """
    Intake tool for the orchestrator. Records the items, quantities and delivery deadline
    you read from the customer request, cross-checks them with a deterministic parser and
    maps each item to an exact catalog name.

    Args:
        request_text: The full customer request, including "(Date of request: YYYY-MM-DD)".
        items_json: JSON list of items you extracted, e.g. [{"description": "A4 glossy paper", "quantity": 200}]. Use [] if unsure.
        delivery_deadline: The requested delivery date as YYYY-MM-DD, or "" if none is stated.
    """
    try:
        llm_items = json.loads(items_json) if items_json else []
        if not isinstance(llm_items, list):
            llm_items = []
    except (json.JSONDecodeError, TypeError):
        llm_items = []
    return json.dumps(parse_request(request_text or CTX.request_text, llm_items, delivery_deadline or None))


@tool
def check_inventory_and_delivery() -> str:
    """
    Inventory agent tool. Takes a full inventory snapshot, checks stock for every requested
    item, decides reorders against minimum stock levels, estimates supplier delivery dates
    and checks whether reorders are affordable. Returns feasibility and customer-facing issues.
    """
    result = assess_inventory()
    return json.dumps({
        "feasible": result["feasible"],
        "issues": result["issues"],
        "earliest_delivery_date": result["earliest_delivery_date"],
        "items": [
            {"requested": a["description"], "catalog_item": a["item_name"], "quantity": a["quantity"],
             "status": a["status"], "expected_arrival": a.get("supplier_delivery_date")}
            for a in result["assessments"]
        ],
    })


@tool
def generate_quote() -> str:
    """
    Quoting agent tool. Prices every carried item, applies the bulk discount tier based on
    total units, and looks up similar historical quotes for reference. Returns the quote.
    """
    return json.dumps(prepare_quote())


@tool
def finalize_sale() -> str:
    """
    Sales agent tool. If the inventory assessment is feasible and a quote exists, records any
    supplier restocks and the sales transactions, verifies the cash balance, and marks the
    order fulfilled. Otherwise declines the order with the reasons. Never books an order twice.
    """
    f = finalize_order()
    return json.dumps({"fulfilled": f["fulfilled"], "reasons": f["reasons"],
                       "delivery_date": f.get("delivery_date")})


@tool
def compose_customer_reply() -> str:
    """
    Orchestrator tool. Produces the final customer-facing reply (confirmation with itemized
    quote, discount, total and delivery date, or a polite decline with clear reasons).
    """
    return compose_customer_response()


# ---------------------------------------------------------------------------
# Agent team (4 agents: orchestrator + inventory + quoting + sales)
# ---------------------------------------------------------------------------
INVENTORY_INSTRUCTIONS = (
    "You are the Inventory Agent of Beaver's Choice Paper Company. Your only job is to check "
    "inventory and delivery feasibility for the current request. Call check_inventory_and_delivery "
    "exactly once, then reply with a short factual summary of feasibility and any issues. "
    "Never invent stock numbers."
)
QUOTING_INSTRUCTIONS = (
    "You are the Quoting Agent of Beaver's Choice Paper Company. Call generate_quote exactly once "
    "and reply with the subtotal, bulk discount and total it returns. Always mention the bulk discount."
)
SALES_INSTRUCTIONS = (
    "You are the Sales Fulfillment Agent of Beaver's Choice Paper Company. Call finalize_sale exactly "
    "once and reply whether the order was fulfilled or declined, including the reasons if declined."
)
ORCHESTRATOR_INSTRUCTIONS = (
    "You are the Sales Orchestrator of Beaver's Choice Paper Company. Handle each customer request "
    "with these steps, in order:\n"
    "1. Read the request and call parse_customer_request with the items, quantities and delivery deadline you find.\n"
    "2. Ask the inventory_agent to assess inventory and delivery feasibility.\n"
    "3. Ask the quoting_agent to prepare the quote (with bulk discounts).\n"
    "4. Ask the sales_agent to finalize or decline the order.\n"
    "5. Call compose_customer_reply and return its output verbatim as your final answer.\n"
    "Never reveal internal cash balances, costs, margins, supplier details or errors to the customer."
)


class AgentTeam:
    """Creates and holds the orchestrator and its three worker agents."""

    def __init__(self, model=None) -> None:
        self.model = model or build_model()
        common = dict(model=self.model, verbosity_level=-1)
        self.inventory_agent = ToolCallingAgent(
            tools=[check_inventory_and_delivery], name="inventory_agent",
            description="Checks stock levels, reorder needs and supplier delivery dates for the current request. Input: a task description.",
            instructions=INVENTORY_INSTRUCTIONS, max_steps=4, **common)
        self.quoting_agent = ToolCallingAgent(
            tools=[generate_quote], name="quoting_agent",
            description="Prepares a price quote with bulk discounts using historical quotes. Input: a task description.",
            instructions=QUOTING_INSTRUCTIONS, max_steps=4, **common)
        self.sales_agent = ToolCallingAgent(
            tools=[finalize_sale], name="sales_agent",
            description="Finalizes (records transactions) or declines the current order. Input: a task description.",
            instructions=SALES_INSTRUCTIONS, max_steps=4, **common)
        self.orchestrator = ToolCallingAgent(
            tools=[parse_customer_request, compose_customer_reply],
            managed_agents=[self.inventory_agent, self.quoting_agent, self.sales_agent],
            name="orchestrator", description="Coordinates the sales team.",
            instructions=ORCHESTRATOR_INSTRUCTIONS, max_steps=10, **common)

    @property
    def agents(self) -> list:
        return [self.orchestrator, self.inventory_agent, self.quoting_agent, self.sales_agent]


def _safe_run(agent, task: str) -> None:
    """Run an agent; LLM/network failures never abort the deterministic pipeline."""
    try:
        agent.run(task)
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"{getattr(agent, 'name', 'agent')} run failed: {type(exc).__name__}")


def call_multi_agent_system(request_with_date: str, team: "AgentTeam | None" = None,
                            use_llm: bool = True) -> str:
    """
    Entry point used by the evaluation loop. The orchestrator agent drives the workflow;
    any step an agent skips (or that fails because the LLM is unavailable) is completed by
    the same underlying logic so every request always gets a correct, customer-safe answer.
    """
    request_date = parse_request_date(request_with_date)
    CTX.reset(request_with_date, request_date)
    try:
        if use_llm and team is not None:
            _safe_run(team.orchestrator, f"Handle this customer request:\n{request_with_date}")
            if not CTX.lines and CTX.inventory is None:
                parse_request(request_with_date)
            if CTX.inventory is None:
                _safe_run(team.inventory_agent, "Assess inventory and delivery for the current request.")
            if CTX.inventory is None:
                assess_inventory()
            if CTX.quote is None:
                _safe_run(team.quoting_agent, "Prepare the quote for the current request.")
            if CTX.quote is None:
                prepare_quote()
            if CTX.fulfillment is None:
                _safe_run(team.sales_agent, "Finalize or decline the current order.")
        if not CTX.lines and CTX.inventory is None:
            parse_request(request_with_date)
        if CTX.inventory is None:
            assess_inventory()
        if CTX.quote is None:
            prepare_quote()
        if CTX.fulfillment is None:
            finalize_order()
        return compose_customer_response()
    except Exception as exc:  # noqa: BLE001 - customer must never see internal errors
        warnings.warn(f"request processing failed: {type(exc).__name__}")
        return ("Thank you for your request. We could not process it automatically right now; "
                "a sales representative will follow up with you shortly.")



# Run your test scenarios by writing them here. Make sure to keep track of them.

def run_test_scenarios():
    
    print("Initializing Database...")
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
    team = AgentTeam() if get_api_key() else None
    if team is None:
        print("WARNING: no UDACITY_OPENAI_API_KEY found; running the deterministic pipeline only.")

    results = []
    for idx, row in quote_requests_sample.iterrows():
        request_date = row["request_date"].strftime("%Y-%m-%d")

        print(f"\n=== Request {idx+1} ===")
        print(f"Context: {row['job']} organizing {row['event']}")
        print(f"Request Date: {request_date}")
        print(f"Cash Balance: ${current_cash:.2f}")
        print(f"Inventory Value: ${current_inventory:.2f}")

        # Process request
        request_with_date = f"{row['request']} (Date of request: {request_date})"

        ############
        ############
        ############
        # USE YOUR MULTI AGENT SYSTEM TO HANDLE THE REQUEST
        ############
        ############
        ############

        response = call_multi_agent_system(request_with_date, team=team)
        status = "fulfilled" if (CTX.fulfillment or {}).get("fulfilled") else "unfulfilled"

        # Update state
        report = generate_financial_report(request_date)
        current_cash = report["cash_balance"]
        current_inventory = report["inventory_value"]

        print(f"Response: {response}")
        print(f"Updated Cash: ${current_cash:.2f}")
        print(f"Updated Inventory: ${current_inventory:.2f}")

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

        time.sleep(1)

    # Final report
    final_date = quote_requests_sample["request_date"].max().strftime("%Y-%m-%d")
    final_report = generate_financial_report(final_date)
    print("\n===== FINAL FINANCIAL REPORT =====")
    print(f"Final Cash: ${final_report['cash_balance']:.2f}")
    print(f"Final Inventory: ${final_report['inventory_value']:.2f}")

    # Save results
    pd.DataFrame(results).to_csv("test_results.csv", index=False)
    return results


if __name__ == "__main__":
    results = run_test_scenarios()
