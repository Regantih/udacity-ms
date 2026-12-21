"""
Orchestrator-Worker Pattern for Task Distribution

This module implements the orchestrator-worker pattern: an Orchestrator (LLM)
looks at a batch of messages and proposes a plan - a set of typed tasks, each
grouping the messages it applies to - and a GenericAgent worker executes every
task and returns structured results. The pattern then assembles those results
into a coherent report, written to the output directory as JSON and Markdown.
"""

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Tuple

from config import Config
from services.openai_client import create_openai_client, chat_json

TASK_TYPES = (
    "compliance_check",
    "fraud_analysis",
    "amount_verification",
    "pattern_detection",
    "summary_report",
)
PRIORITIES = ("high", "medium", "low")

# Fields shared with the LLM for each message (keeps prompts compact)
COMPACT_FIELDS = (
    "message_id", "message_type", "reference", "amount", "sender_bic", "receiver_bic",
    "validation_status", "fraud_status", "fraud_score", "fraud_decision",
)


def compact_message(message: Dict) -> Dict:
    """Return the subset of a message that is sent to the orchestrator / workers."""
    return {k: message.get(k) for k in COMPACT_FIELDS if message.get(k) is not None}


def parse_amount(message: Dict) -> Optional[float]:
    """Parse the numeric part of a message amount such as '1250.50 USD'."""
    try:
        return float("".join(c for c in str(message.get("amount") or "").split()[0]
                             if c.isdigit() or c == "."))
    except (ValueError, IndexError):
        return None



# ---------------------------------------------------------------------------
# Authoritative batch statistics + report reconciliation
# ---------------------------------------------------------------------------
# Reviewer finding (submission 4919101): the code-computed overview of the clean batch
# said 8 transactions, USD 7,545,641.99 and CAD 965.73, while the LLM-written executive
# summary said USD 6,000,000.00. The functions below make the transaction records the
# single source of truth: every monetary figure is summed with Decimal, the summary
# worker is given the computed facts verbatim, and a deterministic reconciliation runs
# before any report is saved.

TWOPLACES = Decimal("0.01")
ISO_CURRENCIES = {
    "USD", "EUR", "GBP", "JPY", "CAD", "AUD", "CHF", "CNY", "HKD", "SGD", "SEK", "NOK", "DKK",
    "NZD", "INR", "BRL", "MXN", "ZAR", "KRW", "RUB", "TRY", "AED", "SAR", "PLN", "THB", "IDR",
    "MYR", "PHP", "CZK", "HUF", "ILS", "CLP", "COP", "ARS", "TWD", "PKR", "EGP", "NGN", "QAR",
    "KWD", "BHD", "OMR", "JOD", "RON", "BGN", "HRK", "ISK", "UAH", "VND", "BDT", "LKR", "XXX",
}
_CUR = "[A-Z]{3}"
_NUM = r"\d[\d,]*(?:\.\d+)?"
# (regex, number group, currency group or None for '$')
MONEY_PATTERNS = (
    (re.compile(r"\b(?P<cur>" + _CUR + r")\s*\$?\s*(?P<num>" + _NUM + r")(?![\d,]*\.\d)(?!\d)"), "num", "cur"),
    (re.compile(r"(?<![\w.,])(?P<num>" + _NUM + r")\s*(?P<cur>" + _CUR + r")\b"), "num", "cur"),
    (re.compile(r"\$\s*(?P<num>" + _NUM + r")"), "num", None),
)
_COUNT_NOUNS = r"(?:transactions?|messages?|payments?|transfers?|records?)"
_COUNT_BEFORE = re.compile(r"(?<![\w.,])(?P<n>\d+)\s+(?:[\w-]+\s+){0,3}?" + _COUNT_NOUNS + r"\b", re.I)
_COUNT_AFTER = re.compile(
    r"(?<![\w])(?:total[_\s]+)?(?:transactions?|messages?|transaction[_\s]count|message[_\s]count)"
    r"\s*[:=]\s*(?P<n>\d+)(?![\d,.])", re.I)
_COUNT_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
                "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
_COUNT_WORD_RE = re.compile(r"\b(?P<w>" + "|".join(_COUNT_WORDS) + r")\s+(?:[\w-]+\s+){0,3}?"
                            + _COUNT_NOUNS + r"\b", re.I)
_ID_KEYS = ("message_id", "message_ids", "transaction_id", "transaction_ids", "id", "ids")


def parse_amount_decimal(message: Dict) -> Optional[Decimal]:
    """Parse the numeric part of a message amount such as '1,250.50 USD' as Decimal."""
    raw = str(message.get("amount") if message.get("amount") is not None else "").strip()
    if not raw:
        return None
    token = raw.split()[0].replace(",", "")
    token = "".join(c for c in token if c.isdigit() or c in ".-")
    try:
        return Decimal(token) if token not in ("", "-", ".", "-.") else None
    except InvalidOperation:
        return None


def message_currency(message: Dict) -> str:
    """Currency of a message: the code after the amount, else its 'currency' field."""
    parts = str(message.get("amount") or "").split()
    if len(parts) > 1 and re.fullmatch(_CUR, parts[-1].upper()):
        return parts[-1].upper()
    return str(message.get("currency") or "N/A").upper()


def _money(value: Decimal) -> Decimal:
    return value.quantize(TWOPLACES, rounding=ROUND_HALF_UP)


def format_money(value: Any) -> str:
    """Format a monetary value with thousands separators and two decimals."""
    return f"{_money(Decimal(str(value))):,.2f}"


def _to_decimal(text: str) -> Optional[Decimal]:
    try:
        return _money(Decimal(text.replace(",", "")))
    except (InvalidOperation, ValueError):
        return None


def bic_country(bic: Any) -> str:
    """ISO country code embedded in a BIC (characters 5-6)."""
    code = str(bic or "")[4:6].upper()
    return code if re.fullmatch(r"[A-Z]{2}", code) else "??"


def message_key(message: Dict, index: int) -> str:
    """Stable identifier of a record (falls back to its position when the id is missing)."""
    mid = message.get("message_id")
    return str(mid) if mid not in (None, "") else f"<missing-id #{index + 1}>"


def compute_batch_metrics(messages: List[Dict]) -> Dict[str, Any]:
    """
    Single source of truth for a report set's statistics, computed from the records.

    Monetary sums use Decimal. The returned dict is JSON-serialisable and is reused by
    the overview, the executive summary, the JSON report and the Markdown report.
    """
    totals: Dict[str, Decimal] = {}
    counts_by_currency: Dict[str, int] = {}
    types: Dict[str, int] = {}
    fraud_status: Dict[str, int] = {}
    decisions: Dict[str, int] = {}
    sender_countries: Dict[str, int] = {}
    receiver_countries: Dict[str, int] = {}
    corridors: Dict[str, int] = {}
    per_transaction: List[Dict[str, Any]] = []
    seen: Dict[str, int] = {}
    missing_ids = 0
    unparsable = 0

    def bump(counter: Dict[str, int], key: str) -> None:
        counter[key] = counter.get(key, 0) + 1

    for i, m in enumerate(messages):
        key = message_key(m, i)
        if m.get("message_id") in (None, ""):
            missing_ids += 1
        seen[key] = seen.get(key, 0) + 1
        value = parse_amount_decimal(m)
        currency = message_currency(m)
        if value is None:
            unparsable += 1
        else:
            totals[currency] = totals.get(currency, Decimal("0")) + value
        bump(counts_by_currency, currency)
        bump(types, str(m.get("message_type")))
        bump(fraud_status, str(m.get("fraud_status", "UNKNOWN")))
        bump(decisions, str(m.get("fraud_decision", "UNKNOWN")))
        src, dst = bic_country(m.get("sender_bic")), bic_country(m.get("receiver_bic"))
        bump(sender_countries, src)
        bump(receiver_countries, dst)
        bump(corridors, f"{src}->{dst}")
        per_transaction.append({
            "message_id": key,
            "amount": format_money(value) if value is not None else None,
            "currency": currency,
            "message_type": m.get("message_type"),
            "fraud_status": m.get("fraud_status"),
            "fraud_decision": m.get("fraud_decision"),
            "corridor": f"{src}->{dst}",
        })

    totals_q = {c: _money(v) for c, v in totals.items()}
    totals_by_currency = {c: f"{v:.2f}" for c, v in totals_q.items()}
    formatted_totals = ", ".join(f"{c} {v:,.2f}" for c, v in totals_q.items()) or "none"
    count = len(messages)
    noun = "transaction" if count == 1 else "transactions"
    return {
        "transaction_count": count,
        "unique_transaction_ids": len(seen),
        "duplicate_transaction_ids": sorted(k for k, n in seen.items() if n > 1),
        "missing_identifier_count": missing_ids,
        "unparsable_amount_count": unparsable,
        "totals_by_currency": totals_by_currency,            # exact Decimal strings, e.g. "7545641.99"
        "formatted_totals_by_currency": {c: f"{v:,.2f}" for c, v in totals_q.items()},
        "formatted_totals": formatted_totals,                  # "USD 7,545,641.99, CAD 965.73"
        "transaction_count_by_currency": counts_by_currency,
        "message_types": types,
        "fraud_status_counts": fraud_status,
        "fraud_decision_counts": decisions,
        "sender_country_counts": sender_countries,
        "receiver_country_counts": receiver_countries,
        "corridor_counts": corridors,
        "authoritative_facts": f"{count} {noun}; {formatted_totals}",
        "per_transaction": per_transaction,
        "computation": "deterministic Decimal sums over the transaction records",
    }


def records_for_ids(messages: List[Dict], ids: List[str]) -> List[Dict]:
    """All records whose id is in the given ids (duplicate ids keep every record)."""
    wanted = set(str(x) for x in ids)
    return [m for i, m in enumerate(messages) if message_key(m, i) in wanted]


def authoritative_sentence(metrics: Dict[str, Any]) -> str:
    """The code-computed summary sentence every executive summary must agree with."""
    count = metrics["transaction_count"]
    noun = "transaction" if count == 1 else "transactions"
    parts = [f"{c} {v}" for c, v in metrics["formatted_totals_by_currency"].items()]
    totals = ", ".join(parts) if parts else "no monetary totals"
    return (f"Authoritative batch metrics (computed from the transaction records): "
            f"{count} {noun}; total value by currency: {totals}.")


def find_money_mentions(text: str) -> List[Dict[str, Any]]:
    """Find currency amounts in free text: 'USD 1,000.00', '1,000.00 USD' and '$1,000.00'."""
    mentions: List[Dict[str, Any]] = []
    taken: List[Tuple[int, int]] = []
    for pattern, num_group, cur_group in MONEY_PATTERNS:
        for match in pattern.finditer(text or ""):
            span = match.span()
            if any(span[0] < e and s < span[1] for s, e in taken):
                continue
            currency = match.group(cur_group).upper() if cur_group else "USD"
            if cur_group and currency not in ISO_CURRENCIES:
                continue
            value = _to_decimal(match.group(num_group))
            if value is None:
                continue
            taken.append(span)
            mentions.append({"text": match.group(0), "currency": currency, "value": value,
                             "start": span[0], "end": span[1]})
    return sorted(mentions, key=lambda x: x["start"])


_UNLABELED_TOTAL = re.compile(
    r"\b(?:total(?:s|_amount|_value)?(?:\s+[a-z]+){0,2}?|sum|grand\s+total)"
    r"\s*(?:of|is|:|=)?\s*(?P<num>" + _NUM + r")(?!\s*" + _CUR + r"\b)", re.I)


def find_unlabeled_totals(text: str) -> List[Dict[str, Any]]:
    """Find totals written without a currency code, e.g. 'total 238,487.19' or 'total_amount: 6,000,000.00'."""
    found = []
    labelled = [(m["start"], m["end"]) for m in find_money_mentions(text)]
    for match in _UNLABELED_TOTAL.finditer(text or ""):
        span = match.span("num")
        if any(span[0] < e and s < span[1] for s, e in labelled):
            continue
        value = _to_decimal(match.group("num"))
        if value is None or ("." not in match.group("num") and "," not in match.group("num")
                             and value < 1000):
            continue  # small integers are counts, not amounts
        found.append({"text": match.group(0), "currency": None, "value": value,
                      "start": match.start(), "end": match.end()})
    return found


def _allowed_values(metrics: Dict[str, Any]) -> Tuple[Dict[str, Decimal], Dict[str, set], set]:
    totals = {c: Decimal(v) for c, v in metrics["totals_by_currency"].items()}
    individual: Dict[str, set] = {}
    for t in metrics["per_transaction"]:
        if t["amount"] is not None:
            individual.setdefault(t["currency"], set()).add(Decimal(t["amount"].replace(",", "")))
    any_individual = set().union(*individual.values()) if individual else set()
    return totals, individual, any_individual


def _figure_conflicts(mention: Dict[str, Any], metrics: Dict[str, Any]) -> bool:
    totals, individual, any_individual = _allowed_values(metrics)
    cur, value = mention["currency"], mention["value"]
    if cur is None:  # unlabeled total: must equal a computed currency total or a single record
        return not (value in set(totals.values()) or value in any_individual)
    if cur in totals and value == totals[cur]:
        return False
    return value not in individual.get(cur, set())


def find_count_claims(text: str, total_only: bool = False) -> List[int]:
    """
    Find transaction-count claims such as '8 transactions', 'total_transactions: 8', 'two messages'.

    With total_only=True only claims that describe the whole batch are returned ("8 transactions",
    "all 8 messages", "total of 8 transactions", "batch of 8 messages", "total_transactions: 8");
    subset counts such as "five transactions are on hold" are not treated as batch totals.
    """
    text = text or ""
    claims: List[int] = []
    for regex, conv in ((_COUNT_BEFORE, int), (_COUNT_WORD_RE, lambda w: _COUNT_WORDS[w.lower()])):
        for m in regex.finditer(text):
            if total_only and not _is_total_claim(text, m):
                continue
            claims.append(conv(m.group("n" if regex is _COUNT_BEFORE else "w")))
    claims += [int(m.group("n")) for m in _COUNT_AFTER.finditer(text)]
    return claims


def _is_total_claim(text: str, match: "re.Match") -> bool:
    prefix = text[max(0, match.start() - 25):match.start()].lower()
    suffix = text[match.end():match.end() + 25].lower()
    if re.search(r"\b(all|total(\s+of)?|batch\s+of|set\s+of|processed|contains|comprises|includes)\s*$", prefix):
        return True
    if re.search(r"^\s*(in\s+(total|the\s+batch|this\s+(batch|report|set))|were\s+processed|processed|in\s+all)\b",
                 suffix):
        return True
    # a count at the very start of the summary ("8 messages, total ...") describes the batch
    return not prefix.strip(" \n\t*#-.")


def summary_to_text(value: Any) -> str:
    """Render an LLM summary (string, dict or list) as readable text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        return "; ".join(f"{k}: {summary_to_text(v)}" for k, v in value.items())
    if isinstance(value, list):
        return "; ".join(summary_to_text(v) for v in value)
    return str(value)


def check_summary_consistency(text: str, metrics: Dict[str, Any]) -> List[str]:
    """
    Problems that make a summary disagree with the computed metrics:
    missing transaction count, missing currency total, conflicting currency figure,
    or a transaction-count claim that differs from the computed count.
    """
    problems: List[str] = []
    text = text or ""
    count = metrics["transaction_count"]
    noun = "transaction" if count == 1 else "transactions"
    if not re.search(rf"(?<!\d){count}\s+{noun}s?\b", text):
        problems.append(f"missing transaction count '{count} {noun}'")
    for claim in find_count_claims(text, total_only=True):
        if claim != count:
            problems.append(f"conflicting transaction count {claim} (computed {count})")
    mentions = find_money_mentions(text)
    totals = {c: Decimal(v) for c, v in metrics["totals_by_currency"].items()}
    individual: Dict[str, set] = {}
    for t in metrics["per_transaction"]:
        if t["amount"] is not None:
            individual.setdefault(t["currency"], set()).add(Decimal(t["amount"].replace(",", "")))
    for currency, total in totals.items():
        forms = (f"{currency} {total:,.2f}", f"{total:,.2f} {currency}",
                 f"{currency} {total:.2f}", f"{total:.2f} {currency}")
        if not any(f in text for f in forms):
            problems.append(f"missing total {currency} {total:,.2f}")
    for mention in mentions + find_unlabeled_totals(text):
        if _figure_conflicts(mention, metrics):
            problems.append(f"conflicting figure '{mention['text'].strip()}'")
    return problems


def repair_summary(text: str, scope_sentence_metrics: Optional[Dict[str, Any]] = None,
                   metrics: Optional[Dict[str, Any]] = None) -> str:
    """Prepend the authoritative sentence and redact figures that contradict the records."""
    metrics = metrics or scope_sentence_metrics
    text = text or ""
    bad = [m for m in find_money_mentions(text) + find_unlabeled_totals(text)
           if _figure_conflicts(m, metrics)]
    bad.sort(key=lambda m: m["start"])
    pieces, cursor = [], 0
    for mention in bad:
        if mention["start"] < cursor:
            continue
        pieces.append(text[cursor:mention["start"]])
        pieces.append("[figure removed: contradicts computed totals]")
        cursor = mention["end"]
    pieces.append(text[cursor:])
    cleaned = "".join(pieces).strip()
    count = metrics["transaction_count"]

    def fix(match: "re.Match") -> str:
        if int(match.group("n")) == count:
            return match.group(0)
        s0, e0 = match.span("n")
        return match.group(0)[:s0 - match.start()] + str(count) + match.group(0)[e0 - match.start():]
    def fix_total(match: "re.Match") -> str:
        return fix(match) if _is_total_claim(cleaned, match) else match.group(0)
    cleaned = _COUNT_BEFORE.sub(fix_total, cleaned)
    cleaned = _COUNT_AFTER.sub(fix, cleaned)
    sentence = authoritative_sentence(metrics)
    if cleaned and not cleaned.startswith(sentence):
        return f"{sentence} LLM narrative (reconciled): {cleaned}"
    return cleaned or sentence


def _collect_ids(value: Any, found: List[str]) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            if k in _ID_KEYS:
                if isinstance(v, (list, tuple)):
                    found.extend(str(x) for x in v)
                elif v not in (None, ""):
                    found.append(str(v))
            else:
                _collect_ids(v, found)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_ids(item, found)


def _item_ids(item: Any) -> List[str]:
    found: List[str] = []
    _collect_ids(item, found)
    return found


def validate_worker_output(result: Dict, assigned_ids: List[str], batch: List[Dict]) -> Dict[str, Any]:
    """
    Check one worker response against the transactions the orchestrator assigned to it.

    Reports hallucinated ids (not assigned / not in the batch), omitted assigned ids (when
    the worker listed transactions individually), duplicate ids, and amounts that differ
    from the records.
    """
    by_id = {message_key(m, i): m for i, m in enumerate(batch)}
    assigned = list(dict.fromkeys(str(x) for x in assigned_ids))
    assigned_set = set(assigned)
    body = result.get("results") if isinstance(result.get("results"), dict) else {}
    findings = body.get("findings", [])
    if isinstance(findings, dict):
        findings = [findings]
    if not isinstance(findings, list):
        findings = [findings] if findings else []

    referenced: List[str] = []
    hallucinated: List[str] = []
    amount_mismatches: List[Dict[str, str]] = []
    transaction_level = False
    for item in findings:
        ids = _item_ids(item)
        if ids and isinstance(item, dict) and any(k in item for k in _ID_KEYS):
            transaction_level = True
        for mid in ids:
            referenced.append(mid)
            if mid not in assigned_set:
                hallucinated.append(mid)
        if isinstance(item, dict) and item.get("message_id") is not None and item.get("amount") is not None:
            src = by_id.get(str(item["message_id"]))
            if src is not None:
                claimed = str(item["amount"]).strip()
                actual = str(src.get("amount") or "").strip()
                cv, av = parse_amount_decimal({"amount": claimed}), parse_amount_decimal(src)
                if cv is not None and av is not None and (_money(cv) != _money(av)
                                                          or message_currency({"amount": claimed}) not in
                                                          (message_currency(src), "N/A")
                                                          and len(claimed.split()) > 1):
                    amount_mismatches.append({"message_id": str(item["message_id"]),
                                              "worker_amount": claimed, "record_amount": actual})
    summary_ids: List[str] = []
    distinct = list(dict.fromkeys(referenced))
    duplicates = sorted({x for x in referenced if referenced.count(x) > 1})
    omitted = [x for x in assigned if x not in set(referenced)] if transaction_level else []
    issues = []
    if hallucinated:
        issues.append(f"hallucinated/unassigned transaction ids: {sorted(set(hallucinated))}")
    if omitted:
        issues.append(f"assigned transactions omitted from findings: {omitted}")
    if amount_mismatches:
        issues.append(f"amounts differing from the records: {len(amount_mismatches)}")
    return {
        "task_id": result.get("task_id"),
        "type": result.get("type"),
        "assigned_count": len(assigned),
        "assigned_message_ids": assigned,
        "referenced_message_ids": distinct,
        "hallucinated_message_ids": sorted(set(hallucinated)),
        "omitted_message_ids": omitted,
        "duplicate_message_ids": duplicates,
        "amount_mismatches": amount_mismatches,
        "transaction_level_findings": transaction_level,
        "valid": not issues,
        "issues": issues,
        "_summary_ids": summary_ids,
    }


def repair_worker_findings(result: Dict, validation: Dict, batch: List[Dict]) -> List[Any]:
    """Deterministically correct a worker's findings: drop unassigned ids, fix amounts, add omissions."""
    by_id = {message_key(m, i): m for i, m in enumerate(batch)}
    assigned = set(validation["assigned_message_ids"])
    body = result.get("results") if isinstance(result.get("results"), dict) else {}
    findings = body.get("findings", [])
    if isinstance(findings, dict):
        findings = [findings]
    if not isinstance(findings, list):
        findings = [findings] if findings else []

    def scrub(item: Any) -> Any:
        if isinstance(item, dict):
            out = {}
            for k, v in item.items():
                if k in _ID_KEYS and isinstance(v, (list, tuple)):
                    out[k] = [x for x in v if str(x) in assigned]
                elif isinstance(v, (dict, list)):
                    cleaned = scrub(v)
                    if cleaned is not None:
                        out[k] = cleaned
                else:
                    out[k] = v
            if out.get("message_id") is not None:
                src = by_id.get(str(out["message_id"]))
                if src is not None and out.get("amount") is not None and \
                        str(out["message_id"]) in {a["message_id"] for a in validation["amount_mismatches"]}:
                    out["amount"] = src.get("amount")
            return out
        if isinstance(item, list):
            kept = []
            for sub in item:
                ids = _item_ids(sub)
                if ids and any(i not in assigned for i in ids) and isinstance(sub, dict) and \
                        any(k in sub for k in _ID_KEYS):
                    continue
                cleaned = scrub(sub)
                if cleaned is not None:
                    kept.append(cleaned)
            return kept
        return item

    repaired: List[Any] = []
    for item in findings:
        if isinstance(item, dict) and item.get("message_id") is not None \
                and str(item["message_id"]) not in assigned:
            continue
        ids = _item_ids(item)
        if ids and all(i not in assigned for i in ids) and not (
                isinstance(item, dict) and any(isinstance(v, list) for v in item.values())):
            continue
        repaired.append(scrub(item))
    for mid in validation["omitted_message_ids"]:
        src = by_id.get(mid, {})
        repaired.append({"message_id": mid, "amount": src.get("amount"),
                         "note": "assigned transaction omitted by worker; restored from records"})
    return repaired


class OrchestratorWorkerPattern:
    """
    Implements the orchestrator-worker pattern for SWIFT message processing.
    The orchestrator analyzes messages and creates tasks for generic workers.
    """

    def __init__(self, max_workers: Optional[int] = None):
        """Initialize the orchestrator-worker pattern."""
        self.config = Config()
        self.client = create_openai_client()
        self.model = self.config.get_openai_model()
        self.max_workers = max_workers or self.config.MAX_WORKERS

    # TODO 15: Orchestrator + GenericAgent worker + coordination

    class Orchestrator:
        """
        Orchestrator that analyzes messages and creates a grouped task plan.

        The LLM proposes the plan; the result is validated and normalised so that
        a malformed or empty LLM answer can never produce an unusable plan (a
        deterministic fallback plan is used instead).
        """

        def __init__(self, client: Any = None, model: Optional[str] = None):
            """Initialize the Orchestrator (own client/model unless supplied)."""
            self.config = Config()
            self.client = client or create_openai_client()
            self.model = model or self.config.get_openai_model()

        def analyze_and_create_tasks(self, messages: List[Dict]) -> Dict:
            """
            Analyze messages and create tasks for workers.

            Args:
                messages: List of SWIFT messages to analyze

            Returns:
                Dictionary with `analysis`, `task_count`, `tasks` and `plan_source`
                ('llm' or 'fallback'). Each task has task_id, type, description,
                priority, message_ids and data (the grouped messages).
            """
            system_prompt = """You are an Orchestrator for SWIFT transaction processing.
            Analyze the provided messages and create a grouping plan of specific tasks for workers.

            Task types you can create:
            - compliance_check: Check for regulatory compliance
            - fraud_analysis: Detailed fraud investigation
            - amount_verification: Verify and analyze amounts
            - pattern_detection: Detect unusual patterns
            - summary_report: Create summary reports

            Every task must list the message_ids it applies to.
            Return JSON with your analysis and a list of specific tasks."""

            user_prompt = f"""Analyze these SWIFT messages and create processing tasks.

MESSAGES_JSON:
{json.dumps([compact_message(m) for m in messages], indent=2)}

Return JSON with structure:
{{
    "analysis": "Your analysis of the message batch",
    "task_count": number,
    "tasks": [
        {{
            "task_id": "unique_id",
            "type": "one of {', '.join(TASK_TYPES)}",
            "description": "What needs to be done",
            "priority": "high|medium|low",
            "message_ids": ["ids of the messages this task covers"]
        }}
    ]
}}"""

            raw: Dict[str, Any] = {}
            try:
                raw = chat_json(self.client, self.model, system_prompt, user_prompt)
            except Exception as exc:  # noqa: BLE001
                print(f"Orchestrator LLM call failed, using fallback plan: {exc}")
            return self.normalize_plan(raw, messages)

        @staticmethod
        def normalize_plan(raw: Any, messages: List[Dict]) -> Dict:
            """Validate an LLM plan; fall back to a standard plan when unusable."""
            by_id = {str(m.get("message_id")): m for m in messages}
            raw = raw if isinstance(raw, dict) else {}
            tasks: List[Dict] = []

            for i, item in enumerate(raw.get("tasks") or [], 1):
                if not isinstance(item, dict) or item.get("type") not in TASK_TYPES:
                    continue
                ids = [str(x) for x in (item.get("message_ids") or []) if str(x) in by_id]
                ids = ids or list(by_id)  # no/unknown ids -> the task covers the whole batch
                tasks.append({
                    "task_id": str(item.get("task_id") or f"task_{i:03d}"),
                    "type": item["type"],
                    "description": str(item.get("description") or f"Run {item['type']}"),
                    "priority": item.get("priority") if item.get("priority") in PRIORITIES else "medium",
                    "message_ids": ids,
                })

            source = "llm"
            if not tasks:
                source = "fallback"
                all_ids = list(by_id)
                tasks = [
                    {"task_id": f"task_{n:03d}", "type": t, "description": f"Standard {t.replace('_', ' ')}",
                     "priority": "high" if t in ("fraud_analysis", "compliance_check") else "medium",
                     "message_ids": all_ids}
                    for n, t in enumerate(TASK_TYPES, 1)
                ]

            # task ids must be unique
            seen: set = set()
            for n, task in enumerate(tasks, 1):
                if task["task_id"] in seen:
                    task["task_id"] = f"{task['task_id']}_{n}"
                seen.add(task["task_id"])
                task["data"] = {"messages": [compact_message(by_id[i]) for i in task["message_ids"]]}

            return {
                "analysis": str(raw.get("analysis") or f"Batch of {len(messages)} SWIFT messages."),
                "task_count": len(tasks),
                "tasks": tasks,
                "plan_source": source,
            }

    class GenericAgent:
        """
        Generic worker agent that executes tasks assigned by the orchestrator.

        One class handles every task type by picking a role-specific system prompt.
        """

        SYSTEM_PROMPTS = {
            "compliance_check": "You are a Compliance Specialist.\nExecute the compliance check as described.",
            "fraud_analysis": "You are a Fraud Analyst.\nPerform detailed fraud analysis as requested.",
            "amount_verification": "You are a Financial Auditor.\nVerify and analyze the amounts as specified.",
            "pattern_detection": "You are a Pattern Analysis Expert.\nDetect and report unusual patterns.",
            "summary_report": "You are a Report Generator.\nCreate the requested summary report.",
        }
        DEFAULT_PROMPT = "You are a Generic Processing Agent.\nComplete the assigned task."

        def __init__(self, client: Any = None, model: Optional[str] = None):
            """Initialize the Generic Agent (own client/model unless supplied)."""
            self.config = Config()
            self.client = client or create_openai_client()
            self.model = model or self.config.get_openai_model()

        def execute_task(self, task: Dict) -> Dict:
            """
            Execute a task assigned by the orchestrator.

            Args:
                task: Task dictionary with type, description, and data

            Returns:
                Dictionary with task_id, type, status ('completed' / 'failed') and results
            """
            task_type = task.get('type', 'unknown')
            description = task.get('description', '')
            task_data = task.get('data', {})
            system_prompt = self.SYSTEM_PROMPTS.get(task_type, self.DEFAULT_PROMPT)
            facts = task_data.get("authoritative_batch_metrics") if isinstance(task_data, dict) else None
            grounding = ""
            if isinstance(facts, dict) and facts.get("authoritative_facts"):
                grounding = (
                    "AUTHORITATIVE BATCH FACTS (computed in code from the transaction records; "
                    "these MUST be quoted verbatim in your summary and override any figure you "
                    f"might estimate): {facts['authoritative_facts']}\n"
                    f"Computed transaction count: {facts.get('transaction_count')}\n"
                    "Computed totals by currency: "
                    f"{json.dumps(facts.get('formatted_totals_by_currency', {}))}\n"
                    "Do not state any other transaction count or currency total.\n\n"
                )
                system_prompt += ("\nUse the AUTHORITATIVE BATCH FACTS supplied by the application "
                                  "verbatim; never recompute or estimate totals.")

            user_prompt = f"""Execute this task:
Task ID: {task.get('task_id')}
Type: {task_type}
Description: {description}

DATA_JSON:
{json.dumps(task_data, indent=2, default=str)}

Only reference transactions (message_ids) that appear in DATA_JSON above; never invent
transaction identifiers, amounts or counts.

{grounding}Return your results in JSON format (include a short "summary" and a "findings" list)."""

            result = {
                "task_id": task.get('task_id'),
                "type": task_type,
                "description": description,
                "priority": task.get('priority'),
                "message_count": len(task_data.get('messages', [])) if isinstance(task_data, dict) else 0,
            }
            try:
                result["results"] = chat_json(self.client, self.model, system_prompt, user_prompt)
                result["status"] = "completed"
            except Exception as exc:  # noqa: BLE001
                result["status"] = "failed"
                result["error"] = str(exc)
                result["results"] = {}
            return result

    # ------------------------------------------------------------------
    # coordination
    # ------------------------------------------------------------------
    def process_with_orchestrator(self, messages: List[Dict], report_name: str = "swift_batch",
                                  output_dir: Optional[str] = None, save: bool = True) -> Dict:
        """
        Process messages using the orchestrator-worker pattern.

        Args:
            messages: List of SWIFT messages to process
            report_name: short name used in the report title and file names
            output_dir: where to write the report files (default: Config output dir)
            save: write `report_<name>.json` and `.md` when True

        Returns:
            dict with orchestrator_analysis, task_results, report, report_files, summary
        """
        print("=" * 60)
        print(f"ORCHESTRATOR-WORKER PATTERN PROCESSING ({report_name})")
        print("=" * 60)

        if not messages:
            print("No messages to process - skipping orchestration")
            return {"report_name": report_name, "orchestrator_analysis": {}, "task_results": [],
                    "report": {}, "report_files": [], "summary": "No messages to process"}

        # Step 1: orchestrator proposes the grouping plan
        orchestrator = self.Orchestrator(self.client, self.model)
        print(f"Orchestrator analyzing {len(messages)} messages...")
        plan = orchestrator.analyze_and_create_tasks(messages)
        tasks = plan.get('tasks', [])
        print(f"Orchestrator Analysis: {plan.get('analysis')}")
        print(f"Tasks created: {plan.get('task_count')} (plan source: {plan.get('plan_source')})")

        # Step 1b: authoritative statistics computed in code (single source of truth)
        metrics = compute_batch_metrics(messages)
        print(f"Computed batch metrics: {metrics['authoritative_facts']}")
        by_key = {message_key(m, i): m for i, m in enumerate(messages)}
        for task in tasks:
            data = task.setdefault("data", {})
            assigned = [str(x) for x in task.get("message_ids", [])]
            data["assigned_message_ids"] = assigned
            if task.get("type") == "summary_report":
                data["authoritative_batch_metrics"] = {
                    k: metrics[k] for k in ("transaction_count", "totals_by_currency",
                                            "formatted_totals_by_currency", "formatted_totals",
                                            "authoritative_facts", "message_types",
                                            "fraud_status_counts", "fraud_decision_counts")}
                # the summary worker always sees the whole report set
                task["message_ids"] = list(by_key)
                data["assigned_message_ids"] = list(by_key)
                data["messages"] = [compact_message(m) for m in messages]

        # Step 2: workers execute the tasks (concurrently, results kept in plan order)
        agent = self.GenericAgent(self.client, self.model)
        for task in tasks:
            print(f"  Dispatching {task['task_id']} [{task['type']}]: {task['description']}")
        with ThreadPoolExecutor(max_workers=max(1, min(self.max_workers, len(tasks)))) as pool:
            results = list(pool.map(agent.execute_task, tasks))
        for result in results:
            print(f"  Task {result['task_id']} {result['status']}")

        # Step 3: assemble a structured report
        report = self.build_report(report_name, messages, plan, results)
        files: List[str] = []
        if save:
            files = self.save_report(report, output_dir)
            for path in files:
                print(f"Report saved: {path}")

        completed = report["tasks_completed"]
        summary = f"Processed {len(tasks)} tasks ({completed} completed) for {len(messages)} messages"
        print(summary)
        return {
            "report_name": report_name,
            "orchestrator_analysis": plan,
            "task_results": results,
            "report": report,
            "report_files": files,
            "summary": summary,
        }

    @staticmethod
    def build_report(report_name: str, messages: List[Dict], plan: Dict, results: List[Dict]) -> Dict:
        """
        Combine the plan and worker results into one structured report.

        All statistics come from one shared object, compute_batch_metrics(messages), and the
        report is reconciled (reconcile_report) before it is returned, so whatever is saved
        afterwards has an executive summary, worker findings and overview that agree.
        """
        metrics = compute_batch_metrics(messages)
        totals = {c: float(Decimal(v)) for c, v in metrics["totals_by_currency"].items()}

        assigned_by_task = {str(t.get("task_id")): [str(x) for x in t.get("message_ids", [])]
                            for t in plan.get("tasks", [])}
        sections = []
        for r in results:
            body = r.get("results") if isinstance(r.get("results"), dict) else {}
            sections.append({
                "task_id": r.get("task_id"),
                "title": str(r.get("type", "task")).replace("_", " ").title(),
                "status": r.get("status"),
                "assigned_message_ids": assigned_by_task.get(str(r.get("task_id")), []),
                "summary": summary_to_text(body.get("summary")) or str(r.get("error") or ""),
                "findings": body.get("findings", []),
                "risk_level": body.get("risk_level"),
            })
        summary_result = next((r for r in results if r.get("type") == "summary_report"
                               and isinstance(r.get("results"), dict) and r["results"].get("summary")), None)
        if summary_result is not None:
            executive = summary_to_text(summary_result["results"].get("summary"))
            executive_source = f"summary worker {summary_result.get('task_id')}"
        else:
            executive = summary_to_text(plan.get("analysis", ""))
            executive_source = "orchestrator analysis"

        report = {
            "report_name": report_name,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "message_count": metrics["transaction_count"],
            "message_ids": [message_key(m, i) for i, m in enumerate(messages)],
            "message_types": metrics["message_types"],
            "fraud_status_counts": metrics["fraud_status_counts"],
            "total_amount_by_currency": totals,
            "batch_metrics": metrics,
            "orchestrator_analysis": plan.get("analysis"),
            "plan_source": plan.get("plan_source"),
            "task_plan": [{k: t.get(k) for k in ("task_id", "type", "priority", "description")}
                          | {"message_count": len(t.get("message_ids", []))} for t in plan.get("tasks", [])],
            "executive_summary": executive,
            "executive_summary_source": executive_source,
            "sections": sections,
            "tasks_completed": sum(1 for r in results if r.get("status") == "completed"),
            "tasks_failed": sum(1 for r in results if r.get("status") != "completed"),
        }
        return OrchestratorWorkerPattern.validate_report_consistency(report, messages, results)

    # ------------------------------------------------------------------
    # reconciliation (deterministic, runs before anything is saved)
    # ------------------------------------------------------------------

    @staticmethod
    def validate_report_consistency(report: Dict, messages: List[Dict],
                                    results: Optional[List[Dict]] = None) -> Dict:
        """
        Reconcile a report against the transaction records before it is saved.

        1. Recompute the shared statistics from the records and make the overview use them.
        2. Validate every worker's findings against the transactions assigned to it; drop
           hallucinated ids, restore omitted assigned ids and correct amounts.
        3. Check the executive summary quotes the computed count and every currency total and
           has no conflicting figures; otherwise prepend the authoritative sentence and redact
           the conflicting figures. Worker section summaries are checked against their own
           assigned transactions the same way.
        4. Re-verify everything; record the outcome in report["reconciliation"].
        """
        metrics = compute_batch_metrics(messages)
        batch_ids = [message_key(m, i) for i, m in enumerate(messages)]
        by_key = {k: m for k, m in zip(batch_ids, messages)}
        results_by_task = {str(r.get("task_id")): r for r in (results or [])}
        actions: List[str] = []

        # 1. overview = shared statistics
        report["batch_metrics"] = metrics
        report["message_count"] = metrics["transaction_count"]
        report["message_ids"] = batch_ids
        report["message_types"] = metrics["message_types"]
        report["fraud_status_counts"] = metrics["fraud_status_counts"]
        report["total_amount_by_currency"] = {c: float(Decimal(v)) for c, v in metrics["totals_by_currency"].items()}
        report["total_amount_by_currency_exact"] = dict(metrics["totals_by_currency"])

        # 2. worker findings vs assigned transactions
        worker_checks = []
        for section in report.get("sections", []):
            assigned = [str(x) for x in section.get("assigned_message_ids") or []]
            assigned = [x for x in assigned if x in by_key] or list(batch_ids)
            if section.get("title") == "Summary Report":
                assigned = list(batch_ids)
            section["assigned_message_ids"] = assigned
            raw = results_by_task.get(str(section.get("task_id")))
            probe = raw if raw is not None else {"task_id": section.get("task_id"),
                                                 "results": {"findings": section.get("findings", [])}}
            if raw is None:
                probe["type"] = section.get("title")
            check = validate_worker_output(probe, assigned, messages)
            check.pop("_summary_ids", None)
            if not check["valid"]:
                section["findings"] = repair_worker_findings(
                    {"results": {"findings": section.get("findings", [])}}, check, messages)
                check["repaired"] = True
                actions.append(f"worker {section.get('task_id')}: findings repaired ({'; '.join(check['issues'])})")
            else:
                check["repaired"] = False
            recheck = validate_worker_output({"task_id": section.get("task_id"),
                                              "results": {"findings": section.get("findings", [])}},
                                             assigned, messages)
            check["valid_after_reconciliation"] = recheck["valid"] or (
                # omissions restored by appending are acceptable; hallucinated ids must be gone
                not recheck["hallucinated_message_ids"] and not recheck["amount_mismatches"])
            worker_checks.append(check)

            # 3b. worker section summary vs its assigned transactions
            scope = compute_batch_metrics(records_for_ids(messages, assigned))
            text = summary_to_text(section.get("summary"))
            if section.get("title") == "Summary Report":
                problems = check_summary_consistency(text, metrics)
            else:
                problems = OrchestratorWorkerPattern._section_summary_problems(text, scope)
            section["summary_llm_original"] = text
            if problems:
                section["summary"] = repair_summary(text, scope)
                section["summary_reconciled"] = True
                actions.append(f"worker {section.get('task_id')} summary reconciled: {'; '.join(problems)}")
            else:
                section["summary"] = text
                section["summary_reconciled"] = False

        # 3. executive summary vs computed batch metrics
        original = summary_to_text(report.get("executive_summary"))
        problems = check_summary_consistency(original, metrics)
        report["executive_summary_llm_original"] = original
        if problems:
            report["executive_summary"] = repair_summary(original, metrics)
            report["executive_summary_reconciled"] = True
            actions.append("executive summary reconciled: " + "; ".join(problems))
        else:
            report["executive_summary"] = original
            report["executive_summary_reconciled"] = False

        # 4. final verification
        final_problems = check_summary_consistency(report["executive_summary"], metrics)
        if final_problems:  # last-resort deterministic replacement
            report["executive_summary"] = authoritative_sentence(metrics)
            report["executive_summary_reconciled"] = True
            final_problems = check_summary_consistency(report["executive_summary"], metrics)
        workers_ok = all(c["valid_after_reconciliation"] for c in worker_checks)
        sections_ok = all(not (check_summary_consistency(summary_to_text(s.get("summary")), metrics)
                               if s.get("title") == "Summary Report" else
                               OrchestratorWorkerPattern._section_summary_problems(
                                   summary_to_text(s.get("summary")),
                                   compute_batch_metrics(records_for_ids(messages, s["assigned_message_ids"]))))
                          for s in report.get("sections", []))
        overview_ok = (report["message_count"] == metrics["transaction_count"]
                       and report["total_amount_by_currency_exact"] == metrics["totals_by_currency"])
        verified = not final_problems and workers_ok and sections_ok and overview_ok
        report["reconciliation"] = {
            "reconciliation_verified": verified,
            "checked_before_save": True,
            "computed_transaction_count": metrics["transaction_count"],
            "computed_totals_by_currency": dict(metrics["totals_by_currency"]),
            "computed_formatted_totals": metrics["formatted_totals"],
            "authoritative_facts": metrics["authoritative_facts"],
            "executive_summary_source": report.get("executive_summary_source"),
            "executive_summary_problems_before": problems,
            "executive_summary_reconciled": report["executive_summary_reconciled"],
            "executive_summary_problems_after": final_problems,
            "worker_checks": worker_checks,
            "worker_findings_valid": workers_ok,
            "worker_summaries_valid": sections_ok,
            "overview_matches_metrics": overview_ok,
            "actions": actions,
        }
        report["reconciliation_verified"] = verified
        return report

    @staticmethod
    def _section_summary_problems(text: str, scope: Dict[str, Any]) -> List[str]:
        """A worker summary may omit totals, but must not contradict its assigned transactions."""
        problems = []
        for mention in find_money_mentions(text) + find_unlabeled_totals(text):
            if _figure_conflicts(mention, scope):
                problems.append(f"conflicting figure '{mention['text'].strip()}'")
        for claim in _COUNT_BEFORE.finditer(text or ""):
            n = int(claim.group("n"))
            if n > scope["transaction_count"]:
                problems.append(f"claims {n} transactions but only {scope['transaction_count']} assigned")
        return problems

    @staticmethod
    def render_markdown(report: Dict) -> str:
        """Render a report dict as readable Markdown (all figures from the shared batch_metrics)."""
        metrics = report.get("batch_metrics") or {}
        rec = report.get("reconciliation") or {}
        totals_line = ", ".join(f"{c} {v}" for c, v in metrics.get("formatted_totals_by_currency", {}).items())
        lines = [
            f"# SWIFT Batch Report: {report['report_name']}",
            "",
            f"*Generated {report['generated_at']}*",
            "",
            "## Overview",
            f"- Transactions: **{report['message_count']}**",
            f"- Message types: {json.dumps(report['message_types'])}",
            f"- Fraud status: {json.dumps(report['fraud_status_counts'])}",
            f"- Fraud decisions: {json.dumps(metrics.get('fraud_decision_counts', {}))}",
            f"- Total value by currency: {totals_line or 'none'}",
            f"- Transactions by currency: {json.dumps(metrics.get('transaction_count_by_currency', {}))}",
            f"- Corridors (sender->receiver country): {json.dumps(metrics.get('corridor_counts', {}))}",
            f"- Tasks: {report['tasks_completed']} completed, {report['tasks_failed']} failed "
            f"(plan source: {report['plan_source']})",
            f"- Reconciliation verified before saving: **{str(bool(rec.get('reconciliation_verified'))).lower()}**",
            "",
            "## Executive Summary",
            str(report.get("executive_summary") or ""),
            "",
            "## Orchestrator Plan",
            str(report.get("orchestrator_analysis") or ""),
            "",
        ]
        for t in report["task_plan"]:
            lines.append(f"- {t['task_id']} ({t['type']}, {t['priority']}): {t['description']} "
                         f"[{t['message_count']} messages]")
        for s in report["sections"]:
            lines += ["", f"## {s['title']} ({s['task_id']}, {s['status']})", "",
                      f"*Assigned transactions: {len(s.get('assigned_message_ids', []))}*", "",
                      str(s["summary"]), ""]
            findings = s["findings"] if isinstance(s["findings"], list) else [s["findings"]]
            for finding in findings[:25]:
                lines.append(f"- {json.dumps(finding, default=str)}")
        lines += ["", "## Reconciliation (pre-save consistency check)", "",
                  f"- reconciliation_verified: **{str(bool(rec.get('reconciliation_verified'))).lower()}**",
                  f"- Computed facts: {rec.get('authoritative_facts', '')}",
                  f"- Executive summary source: {rec.get('executive_summary_source', '')}; "
                  f"reconciled: {str(bool(rec.get('executive_summary_reconciled'))).lower()}"]
        for problem in rec.get("executive_summary_problems_before", []):
            lines.append(f"  - LLM summary issue fixed: {problem}")
        for check in rec.get("worker_checks", []):
            state = "ok" if check["valid"] else ("repaired" if check.get("repaired") else "issues")
            lines.append(f"- Worker {check['task_id']} ({check['type']}): {check['assigned_count']} assigned, "
                         f"findings {state}" + (f" - {'; '.join(check['issues'])}" if check["issues"] else ""))
        return "\n".join(lines) + "\n"

    def save_report(self, report: Dict, output_dir: Optional[str] = None) -> List[str]:
        """Write the report as JSON and Markdown; refuses to save an unreconciled report."""
        if not report.get("reconciliation_verified"):
            raise ValueError(f"Report '{report.get('report_name')}' failed reconciliation; not saving")
        directory = output_dir or self.config.get_output_dir()
        os.makedirs(directory, exist_ok=True)
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", report["report_name"]).strip("_") or "report"
        json_path = os.path.join(directory, f"report_{slug}.json")
        md_path = os.path.join(directory, f"report_{slug}.md")
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)
        with open(md_path, "w", encoding="utf-8") as fh:
            fh.write(self.render_markdown(report))
        return [json_path, md_path]

    def test_orchestrator(self):
        """
        Test method for the orchestrator-worker pattern.
        You can use this to verify your implementation.
        """
        test_messages = [
            {
                'message_id': 'MSG001',
                'message_type': 'MT103',
                'amount': '75000.00 USD',
                'sender_bic': 'CHASUS33XXX',
                'receiver_bic': 'DEUTDEFFXXX',
                'reference': 'TRX20240101001',
                'remittance_info': 'Payment for equipment purchase'
            },
            {
                'message_id': 'MSG002',
                'message_type': 'MT202',
                'amount': '1000000.00 EUR',
                'sender_bic': 'BNPAFRPPXXX',
                'receiver_bic': 'BARCGB22XXX',
                'reference': 'COV20240101002',
                'remittance_info': 'Cover payment'
            }
        ]

        print("Testing Orchestrator-Worker Pattern\n")
        results = self.process_with_orchestrator(test_messages, report_name="orchestrator_selftest",
                                                 save=False)

        print("\n" + "=" * 60)
        print("TEST RESULTS SUMMARY")
        print("=" * 60)

        if results:
            print(f"Results obtained: {type(results)}")
            if isinstance(results, dict):
                for key, value in results.items():
                    print(f"{key}: {value if not isinstance(value, (list, dict)) else f'{len(value)} items'}")

        return results


class TestHelper:
    """
    Helper class for testing individual components.
    (Named TestHelper for the starter's sake; it is not collected by pytest.)
    """

    __test__ = False

    @staticmethod
    def test_orchestrator_only():
        """Test just the Orchestrator class."""
        print("Testing Orchestrator in isolation...")
        orchestrator = OrchestratorWorkerPattern.Orchestrator()
        plan = orchestrator.analyze_and_create_tasks([{
            'message_id': 'MSG001', 'message_type': 'MT103', 'amount': '75000.00 USD',
            'sender_bic': 'CHASUS33XXX', 'receiver_bic': 'DEUTDEFFXXX'}])
        for task in plan['tasks']:
            print(f"  {task['task_id']}: {task['type']} ({task['priority']})")
        return plan

    @staticmethod
    def test_generic_agent_only():
        """Test just the GenericAgent class."""
        print("Testing GenericAgent in isolation...")
        sample_task = {
            'task_id': 'test_001',
            'type': 'compliance_check',
            'description': 'Check if sender BIC is valid',
            'data': {'messages': [{'message_id': 'MSG001', 'sender_bic': 'CHASUS33XXX',
                                   'receiver_bic': 'DEUTDEFFXXX'}]}
        }
        result = OrchestratorWorkerPattern.GenericAgent().execute_task(sample_task)
        print(f"  status={result['status']}")
        return result


if __name__ == "__main__":
    # Test the orchestrator-worker pattern (uses the mock LLM when OPENAI_API_KEY is unset)
    pattern = OrchestratorWorkerPattern()
    pattern.test_orchestrator()


# Alias: reconcile_report(...) == validate_report_consistency(...)
OrchestratorWorkerPattern.reconcile_report = OrchestratorWorkerPattern.validate_report_consistency
