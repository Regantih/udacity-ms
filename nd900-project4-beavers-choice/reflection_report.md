# Beaver's Choice Paper Company - Multi-Agent Sales Team
## Design and Reflection Report (nd900 Project 4)

## 1. Overview

This project implements an LLM-driven multi-agent system that handles customer quote requests for the Beaver's Choice Paper Company (the starter code calls it Munder Difflin). Each request is plain text. An LLM orchestrator agent reads the request, delegates to autonomous LLM specialist agents for inventory/restocking, quoting and order fulfillment, reasons over their structured reports, and writes the customer reply. The evaluation loop in `project_starter.py` processes every row of `quote_requests_sample.csv` and writes `test_results.csv`.

**Framework:** `smolagents` `ToolCallingAgent` (one of the allowed frameworks). Every agent is a `ToolCallingAgent` running its own LLM tool-calling loop with `gpt-4o-mini`, temperature 0, through the OpenAI-compatible proxy `https://openai.vocareum.com/v1`. The API key is read from `UDACITY_OPENAI_API_KEY` or `OPENAI_API_KEY` (environment or `.env`). No key is stored in the code.

## 2. Architecture (see `workflow_diagram.png`)

The system has **4 LLM agents**, within the limit of 5:

| # | Agent | Responsibility | Tools the agent chooses among | Starter helpers used |
|---|-------|----------------|-------------------------------|----------------------|
| 1 | **LLM Orchestrator Agent** | Receives the raw request and request date. Understands the request with the LLM (products, quantities, units, delivery deadline, event context, requirements) and records that reading. Decides which specialist to delegate to, in which order, and whether to re-delegate or follow up, based on the structured reports. Writes the final customer reply. | `record_customer_request`, `list_catalog_items`, `delegate_to_inventory_agent`, `delegate_to_quoting_agent`, `delegate_to_order_fulfillment_agent` | (via specialists) |
| 2 | **Inventory & Restocking Agent** (LLM) | Checks stock and the inventory snapshot, estimates supplier lead time against the deadline, checks cash, and plans supplier restocks. | `list_catalog_items`, `get_all_inventory_snapshot`, `check_item_stock`, `estimate_supplier_delivery_date`, `check_cash_balance`, `order_restock_from_supplier` | `get_all_inventory`, `get_stock_level`, `get_supplier_delivery_date`, `get_cash_balance` |
| 3 | **Quoting & Pricing Agent** (LLM) | Looks up catalog prices, consults historical quotes, and computes the official quote with bulk-discount tiers. | `lookup_catalog_prices`, `search_historical_quotes`, `calculate_quote_with_bulk_discount`, `check_item_stock` | `search_quote_history`, `get_stock_level` |
| 4 | **Order Fulfillment & Financial Agent** (LLM) | Decides to fulfill or decline, books planned supplier restocks and the sales, and checks cash and the financial summary. | `check_item_stock`, `check_cash_balance`, `record_customer_sale`, `generate_financial_summary` | `get_stock_level`, `get_cash_balance`, `create_transaction`, `generate_financial_report` |

All seven starter helpers are used by the tools.

### Request understanding (LLM, no regex)
The orchestrator's instructions include the full catalog with exact item names. The LLM reads the raw customer text and extracts each product, quantity and unit, the delivery deadline, the event and other requirements, mapping products to exact catalog names (e.g. "A4 glossy paper" -> "Glossy paper") and marking products the company does not carry (A3/A5 sizes, balloons, tickets, cardboard) with a reason. It passes this structured reading to `record_customer_request`, which only validates it: exact catalog names (case-insensitive) and ISO dates. Invalid entries are returned to the LLM as errors so it can correct them. There is no regex or keyword parsing of products, quantities or deadlines.

### Structured agent-to-agent communication
- **Orchestrator -> specialist:** each delegation tool sends a JSON delegation message containing the orchestrator's task, the request date, the recorded request, and the inventory report, quote and fulfillment state known so far.
- **Specialist -> orchestrator:** each specialist finishes with a JSON report `{status, findings, recommendations, issues, metrics}`. The delegation tool parses it and attaches the authoritative system state (restock plan, quote, fulfillment result), then returns it to the orchestrator as a tool result, so the orchestrator LLM reasons over exact figures and issues before deciding the next step.

### LLM-driven orchestration
There is no predefined Python sequence. Python only runs the LLM orchestrator; which specialists are called, in what order, and whether they are called again is decided by the orchestrator's tool calls. In a scripted dry run the orchestrator deliberately called quoting before inventory and the system still completed correctly.

### Design decisions
- **Deterministic code only inside tools.** Prices, discount tiers, stock math, lead times, business-rule validation and database writes are plain Python tools. The LLM agents decide what to do and interpret results, but cannot invent prices or write inconsistent transactions.
- **No deterministic fallback.** Transient LLM errors are retried up to 3 times. If an LLM call still fails, the error is logged and the customer receives a neutral "could not process automatically, a sales representative will follow up" message; nothing is executed deterministically in its place. If the orchestrator ends without the fulfillment agent recording an outcome, this is reported as `not_finalized` rather than completed by Python.
- **Fulfillment validation & partial fulfillment.** `record_customer_sale` validates the delivery deadline, quote, and per-item stock plus planned supplier restocks. When all requested items can be supplied by the deadline, it books the full order (`decision="fulfill"`). When some requested items are carried and supplyable (from stock or timely restocks) while others are not carried or cannot meet the deadline, it supports partial fulfillment (`decision="partial_fulfill"`): booking restocks and sales only for the supplyable items, excluding uncarried/short items with zero charge, and returning the excluded items so the orchestrator communicates them transparently to the customer. If no items can be supplied by the deadline, it refuses fulfillment and the order is declined. A finalized order is never booked twice.
- **Restocking.** `order_restock_from_supplier` validates supplier lead time against the deadline and affordability (restocks may not exceed 80% of cash) and plans the restock; planned restocks are booked as `stock_orders` when the order is fulfilled, so declined orders never change cash or stock.
- **Transparent customer communication.** For fulfilled and partially fulfilled orders, the orchestrator lists each confirmed line item, unit price, subtotal, bulk discount, total, and estimated delivery date, and clearly states any excluded items that were not charged. For declined orders, it lists every stock or catalog reason without exposing internal cash balances, costs, margins, or supplier data.
- **Pricing.** Retail price = catalog unit price x 1.40. Bulk discount tiers by total units: 100+ -> 3%, 500+ -> 5%, 1,000+ -> 7%, 2,000+ -> 10%, 5,000+ -> 15%.
- **Transaction dating.** Sales and restocks are dated with the request date, so the evaluation loop's per-request snapshot reflects them immediately.
- **Customer-safe output.** The orchestrator writes the reply and is instructed never to reveal cash, margins, costs, supplier details, transaction IDs or errors; `sanitize_response` removes any line mentioning internal financial or operational details.
- **Bounded loops.** The orchestrator is limited to 12 steps and each specialist to 9 steps, with temperature 0.
- **Starter bug fix.** The starter's `run_test_scenarios()` called `init_database()` without the required `db_engine` argument; it now calls `init_database(db_engine)`.

## 3. Evaluation results

The 4-agent LLM-driven system (`smolagents` `ToolCallingAgent` with `gpt-4o-mini`, `temperature=0`, via `https://openai.vocareum.com/v1`) was run live end-to-end against all 20 requests in `quote_requests_sample.csv` inside the Udacity Course 4 workspace (`RUN_EXIT=0`, 0 LLM errors, 0 tracebacks), producing `test_results.csv`:

| Metric | Value |
|---|---|
| Total requests processed | 20 |
| Fulfilled (full or partial) | **9 / 20** (Requests 1, 3, 5, 6, 7, 8, 14, 19, 20) |
| Unfulfilled / declined | **11 / 20** (Requests 2, 4, 9, 10, 11, 12, 13, 15, 16, 17, 18) |
| Requests that changed cash balance | **9** (well above the 3-request minimum) |
| Starting cash balance (2025-04-01) | **$45,059.70** |
| Final cash balance (2025-04-17) | **$48,914.80** (+$3,855.10 net) |
| Starting inventory value (2025-04-01) | **$4,940.30** |
| Final inventory value (2025-04-17) | **$3,971.65** |
| Total assets (cash + inventory) | **$50,000.00 -> $52,886.45** (+$2,886.45) |
| LLM errors / fallback executions | **0** |

**Key observations from `test_results.csv`:**
- **Strengths:** The orchestrator accurately parsed free-text customer requests without regex rules, dynamically delegated to the Inventory, Quoting, and Fulfillment specialists, and reasoned over structured JSON reports. Supplier restocking worked live (visible in inventory value rising after restocks on Requests 8 and 14), bulk discounts were applied accurately, and partial fulfillment allowed the team to fulfill 9 of 20 orders while clearly informing customers of excluded items (such as uncarried balloons, tickets, A3 sizes, or unstockable quantities). All 11 declined requests included polite, clear customer-facing explanations with zero internal financial leakage.
- **Areas where orders were declined:** Multi-item requests where no carried item had sufficient stock or timely supplier delivery before the customer's deadline (e.g., short 2-day windows on Requests 10–13 or uncarried-only items such as Request 4's specialty recycled cardstock) were properly declined with zero transactions recorded.

## 4. Suggested improvements

1. **Automated substitute product recommendations.** When an item is not carried (e.g., A3 glossy paper or poster board), allow the orchestrator to query catalog embeddings or category matches and proactively quote the closest carried alternative (such as Large poster paper 24x36 inches or Glossy paper).
2. **Proactive restocking of catalog items.** Let the inventory agent pre-order catalog items that are not stocked, such as Standard copy paper, napkins and cups, so later requests can be served from stock instead of waiting on supplier lead times.
3. **Structured outputs for specialist reports.** Enforce the report schema with pydantic / structured outputs so specialist reports are always valid JSON.
4. **Delivery scheduling.** Record supplier deliveries on their actual arrival date and reserve stock for promised orders, so inventory snapshots between order and delivery are more realistic.

## 5. Testing

The previous pytest suite in `tests/` targeted the old deterministic parser and pipeline and no longer matches this LLM-driven design. Offline verification for this revision used direct tool calls and a scripted smolagents model (see section 3). The live evaluation is `python project_starter.py` in the Udacity workspace.
