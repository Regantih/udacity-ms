# Beaver's Choice Paper Company - Multi-Agent Sales Team
## Design and Reflection Report (nd900 Project 4)

## 1. Overview

This project implements a multi-agent system that handles customer quote requests for the Beaver's Choice Paper Company (the starter code calls it Munder Difflin). Each request is plain text. The system checks inventory, decides on reorders, prepares a quote with bulk discounts, records the sale or declines the order with a clear reason, and returns a customer-safe reply. The evaluation loop in `project_starter.py` processes every row of `quote_requests_sample.csv` and writes `test_results.csv`.

**Framework:** `smolagents` (`ToolCallingAgent` with managed agents). It is installed separately, as the starter README describes. It uses `gpt-4o-mini` through the OpenAI-compatible proxy `https://openai.vocareum.com/v1`. The API key is read from `UDACITY_OPENAI_API_KEY` (environment or `.env`). No key is stored in the code.

## 2. Architecture (see `workflow_diagram.png`)

The system has **4 agents**, which is within the limit of 5:

| # | Agent | Responsibility | Tools | Starter helpers used |
|---|-------|----------------|-------|----------------------|
| 1 | **Orchestrator Agent** | Receives the customer request. Extracts items, quantities and the delivery deadline. Delegates to the workers in a fixed order: inventory, then quoting, then sales. Returns the final customer reply. | `parse_customer_request`, `compose_customer_reply` | (via parsing logic; no DB helper directly) |
| 2 | **Inventory Agent** | Takes an inventory snapshot. Checks stock for each item. Decides reorders against the minimum stock level. Checks supplier lead time against the customer's deadline. Checks whether restocks are affordable. | `check_inventory_and_delivery` | `get_all_inventory`, `get_stock_level`, `get_supplier_delivery_date`, `get_cash_balance` |
| 3 | **Quoting Agent** | Prices each item, applies the bulk-discount tier, and looks up similar historical quotes. | `generate_quote` | `search_quote_history` |
| 4 | **Sales / Fulfillment Agent** | If the order is feasible, records supplier restocks (`stock_orders`) and `sales` transactions, then verifies the cash balance. Otherwise declines with reasons. It never books an order twice. | `finalize_sale` | `create_transaction`, `get_cash_balance`, `generate_financial_report` |

All seven starter helpers are used at least once. The unit test `test_mocked_agents_process_full_sample` checks this.

### Data flow
1. The evaluation loop appends `(Date of request: YYYY-MM-DD)` and sends the text to `call_multi_agent_system`.
2. The **orchestrator** calls `parse_customer_request`. This tool combines the LLM's reading of the request with a deterministic parser. The parser handles bullets, comma/"and" lists, thousands separators, sizes such as `8.5"x11"` and `24" x 36"`, percentages such as `100% recycled`, and reams (1 ream = 500 sheets). Each description is mapped to an **exact catalog name** from `paper_supplies`. Items the company does not carry (A3/A5 sizes, balloons, tickets, cardboard) are flagged with a customer-friendly reason.
3. The orchestrator asks the **inventory agent**, which writes an assessment to the shared `RequestContext`: per-item status, reorder quantities, supplier arrival dates, and issues.
4. The orchestrator asks the **quoting agent**, which writes the quote: line items, subtotal, discount and total.
5. The orchestrator asks the **sales agent**, which records transactions or declines the order.
6. The orchestrator calls `compose_customer_reply`, which builds the final reply from the structured results.

### Design decisions
- **Deterministic business rules inside tools.** Prices, discounts, stock math, lead times and transaction writes are plain Python. The LLM agents decide the sequence and summarize, but they cannot invent numbers or write inconsistent transactions.
- **Safety net.** If an agent skips a step, or the LLM is unavailable or errors, `call_multi_agent_system` completes the missing stage with the same underlying logic. Every stage is **idempotent**, so a repeated tool call never duplicates quantities or transactions. The results are therefore stable whether or not the LLM behaves perfectly.
- **All-or-nothing fulfillment.** If any requested item cannot be supplied by the deadline, the whole order is declined with every reason listed, and nothing is charged. This keeps the accounting simple and the explanations clear.
- **Reorder policy.** If stock is short, the agent reorders the shortfall plus the minimum stock level. The supplier lead time for that reorder quantity (0/1/4/7 days) must be on or before the customer's deadline. If the sale would push an item below its minimum stock level, a replenishment reorder is placed when its lead time allows.
- **Restock affordability.** Total restock spending may not exceed 80% of available cash.
- **Pricing.** Retail price = catalog unit price × 1.40. Bulk discount tiers by total units: 100+ → 3%, 500+ → 5%, 1,000+ → 7%, 2,000+ → 10%, 5,000+ → 15%. Even at 15% off, the price stays above cost.
- **Transaction dating.** Sales and restocks are dated with the request date, so the evaluation loop's per-request cash and inventory snapshot (taken as of the request date) reflects them immediately.
- **Customer-safe output.** Replies are generated from templates and then passed through `sanitize_response`, which removes any line mentioning cash, margins, markup, profit, cost, suppliers, reorders, restocks, errors or tracebacks. Internal exceptions produce a polite generic message.
- **Starter bug fix.** The starter's `run_test_scenarios()` called `init_database()` without the required `db_engine` argument, which raises `TypeError`. It now calls `init_database(db_engine)`.

## 3. Evaluation results

> **Status:** The numbers below come from an **offline dry run** on the development machine, which has no `UDACITY_OPENAI_API_KEY`. In that run the deterministic pipeline executed the same tool logic the agents call. The same 20 requests were also run with a **mocked LLM** that drives all four smolagents agents through the designed workflow, and with mocks that skip tools or raise errors. All three produced identical outcomes. **The live Udacity-workspace run with gpt-4o-mini has not been done yet.** Replace this section with the live `test_results.csv` numbers after that run.

Offline dry run (`offline_dry_run_test_results.csv`):

| request_id | request_date | cash_balance | inventory_value | status |
|---|---|---|---|---|
| 1 | 2025-04-01 | 45,147.97 | 4,875.30 | fulfilled |
| 2 | 2025-04-03 | 45,147.97 | 4,875.30 | unfulfilled |
| 3 | 2025-04-04 | 45,147.97 | 4,875.30 | unfulfilled |
| 4 | 2025-04-05 | 45,228.99 | 4,823.15 | fulfilled |
| 5 | 2025-04-05 | 45,299.76 | 4,773.15 | fulfilled |
| 6 | 2025-04-06 | 45,323.67 | 4,766.40 | fulfilled |
| 7 | 2025-04-07 | 45,323.67 | 4,766.40 | unfulfilled |
| 8 | 2025-04-07 | 45,323.67 | 4,766.40 | unfulfilled |
| 9 | 2025-04-07 | 45,323.67 | 4,766.40 | unfulfilled |
| 13 | 2025-04-08 | 45,323.67 | 4,766.40 | unfulfilled |
| 12 | 2025-04-08 | 45,334.83 | 4,766.40 | fulfilled |
| 10 | 2025-04-08 | 45,430.68 | 4,718.40 | fulfilled |
| 11 | 2025-04-08 | 45,430.68 | 4,718.40 | unfulfilled |
| 14 | 2025-04-09 | 45,430.68 | 4,718.40 | unfulfilled |
| 15 | 2025-04-12 | 45,430.68 | 4,718.40 | unfulfilled |
| 16 | 2025-04-13 | 45,430.68 | 4,718.40 | unfulfilled |
| 17 | 2025-04-14 | 45,430.68 | 4,718.40 | unfulfilled |
| 18 | 2025-04-14 | 45,430.68 | 4,718.40 | unfulfilled |
| 19 | 2025-04-15 | 45,430.68 | 4,718.40 | unfulfilled |
| 20 | 2025-04-17 | 45,430.68 | 4,718.40 | unfulfilled |

(The `request_id` is the original row index + 1, as in the starter loop. Rows are processed in date order, so IDs 13, 12, 10 and 11 appear out of numeric order.)

- Starting cash: **$45,059.70**. Starting inventory value: **$4,940.30**.
- **6 of 20** requests were fulfilled, and the cash balance changed after each of those 6. This meets the requirement of at least 3.
- **14 of 20** requests were declined, each with a clear reason. This meets the requirement of at least 1.
- Final cash: **$45,430.68**. Final inventory value: **$4,718.40**.

**Why orders were declined:**
- *Items not carried:* balloons (2), tickets (20), cardboard (15), and A3/A5 sizes (3, 7, 8, 9, 11, 15, 17, 19).
- *Cannot arrive by the deadline:* the quantity needed exceeds stock, and the supplier lead time is 4-7 days, which is later than the requested date (9, 13, 14, 15, 16, 17, 18, 19).

**Strengths:** Every request gets a complete reply. Confirmations include an itemized quote, the bulk discount, the total and the delivery date. Declines list every reason and state that no charge was made. No reply leaks cash, margins, supplier or error details. Fulfilled orders change cash exactly as recorded.

**Areas for improvement:** Many declines are caused by short supplier lead times for items that are in the catalog but not stocked at the start, such as Standard copy paper and Construction paper. The all-or-nothing policy also declines orders where most items could be delivered.

## 4. Suggested improvements

1. **Partial fulfillment with options.** Fulfill the items that can be delivered on time, and offer substitutes or a later date for the rest. This would raise the fulfillment rate and revenue.
2. **Proactive restocking of catalog items.** At startup, or whenever stock is low, pre-order catalog items that are not stocked, such as Standard copy paper, napkins and cups. Later requests would then be served from stock instead of waiting on supplier lead times.
3. **Smarter LLM extraction.** Let the orchestrator resolve unusual phrasings ("five hundred sheets", unit conversions like boxes or packets) with a structured-output schema validated by pydantic, instead of falling back only when the regex finds nothing.
4. **Delivery scheduling.** Record supplier deliveries on their actual arrival date and reserve stock for promised orders, so inventory snapshots between order and delivery are more realistic.
5. **Quote negotiation.** Use historical quote data (`search_quote_history`) to adjust discount offers for returning customer types or event types.

## 5. Testing

`tests/test_beavers_choice.py` contains 91 pytest tests. They cover database initialization, all seven helpers, parsing and catalog mapping, inventory and reorder logic, lead-time and cash checks, bulk discount tiers, fulfillment, idempotency, customer-safe responses, agent and tool wiring, and the full evaluation loop with a mocked smolagents model (well-behaved, lazy and failing LLM modes), including `test_results.csv` generation. Result: **91 passed**.
