"""
SWIFT Transaction Processing System with Agent Patterns
Main application entry point

This is the main integration point where all agent patterns work together
to process SWIFT messages through a complete pipeline:

    generate -> Evaluator-Optimizer -> Parallelization -> Prompt Chaining -> Orchestrator-Worker

Each stage feeds the next one. The orchestrator stage produces several reports
(one per message filter) that are saved to the output directory.
"""

import json
import os
import random
from typing import Callable, Dict, List, Optional, Tuple

from faker import Faker

from config import Config
from models.swift_message import SWIFTMessage
from services.swift_generator import SWIFTGenerator

# Import the agent patterns you'll be using
from agents.evaluator_optimizer import EvaluatorOptimizerPattern
from agents.parallelization import ParallelizationPattern
from agents.orchestrator_worker import OrchestratorWorkerPattern, parse_amount
from agents.prompt_chaining import PromptChainingPattern

MIN_REPORTS = 2  # the rubric asks for at least two distinct reports


def describe_llm_mode() -> str:
    """Human readable LLM mode (never includes the API key)."""
    if Config.use_mock_llm():
        return "MOCK LLM (no OPENAI_API_KEY set) - deterministic local responses"
    base = Config.get_openai_base_url() or "https://api.openai.com/v1"
    return f"LIVE LLM model={Config.get_openai_model()} base_url={base}"


def messages_to_dicts(messages: List[SWIFTMessage]) -> List[Dict]:
    """
    Convert generated SWIFTMessage models to the plain dicts the agents work with.

    The agents expect the amount as '<value> <currency>' (e.g. '1250.00 USD').
    """
    result = []
    for message in messages:
        data = message.model_dump(mode="json")
        data["amount"] = f"{data['amount']} {data['currency']}"
        result.append(data)
    return result


def inject_formatting_errors(messages: List[Dict], ratio: float, rng: random.Random) -> Dict[str, str]:
    """
    Corrupt a share of the messages with realistic SWIFT format errors.

    The generator only produces well-formed messages, so this simulates dirty upstream
    data and gives the evaluator-optimizer real work. Returns {message_id: scenario}.
    """
    if not messages or ratio <= 0:
        return {}
    count = min(len(messages), max(1, round(len(messages) * ratio)))
    corruptions: List[Tuple[str, Callable[[Dict], None]]] = [
        ("bad_message_type", lambda m: m.update(message_type="MT999")),
        ("reference_too_long", lambda m: m.update(reference=m["reference"] + "_EXTRA_LONG_SUFFIX_123")),
        ("invalid_sender_bic", lambda m: m.update(sender_bic="BADBIC")),
        ("unsupported_currency", lambda m: m.update(amount=m["amount"].split()[0] + " XXX")),
        ("amount_too_small", lambda m: m.update(amount="0.00 " + m["amount"].split()[-1])),
        ("same_sender_receiver", lambda m: m.update(receiver_bic=m["sender_bic"])),
    ]
    injected: Dict[str, str] = {}
    for n, index in enumerate(rng.sample(range(len(messages)), count)):
        name, corrupt = corruptions[n % len(corruptions)]
        corrupt(messages[index])
        injected[messages[index]["message_id"]] = name
    return injected


def inject_suspicious_messages(messages: List[Dict], count: int, rng: random.Random,
                               exclude: Optional[set] = None) -> Dict[str, str]:
    """
    Turn a few well-formed messages into obviously suspicious ones (test-pattern BIC,
    urgent/confidential remittance, high-risk jurisdiction, large round amount) so the
    parallel fraud agents have something to catch. Returns {message_id: scenario}.
    """
    exclude = exclude or set()
    candidates = [i for i, m in enumerate(messages) if m["message_id"] not in exclude]
    injected: Dict[str, str] = {}
    for n, index in enumerate(rng.sample(candidates, min(count, len(candidates)))):
        message = messages[index]
        currency = message["amount"].split()[-1]
        message["amount"] = f"{(n + 1) * 2500000}.00 {currency}"
        message["sender_bic"] = "TESTUS33XXX"
        message["receiver_bic"] = "ZZZZIR22XXX"
        message["remittance_info"] = "URGENT confidential transfer, process immediately"
        injected[message["message_id"]] = "suspicious_activity"
    return injected


class SWIFTProcessingSystem:
    """Main system orchestrating all agent patterns for SWIFT processing"""

    def __init__(self):
        self.config = Config()
        if self.config.RANDOM_SEED is not None:  # reproducible demo data (incl. the bank registry)
            random.seed(self.config.RANDOM_SEED)
            Faker.seed(self.config.RANDOM_SEED)
        self.swift_generator = SWIFTGenerator()

        # Initialize agent patterns
        self.evaluator_optimizer = EvaluatorOptimizerPattern()
        self.parallelization_agent = ParallelizationPattern()
        self.orchestrator_worker = OrchestratorWorkerPattern()
        self.prompt_chaining_agent = PromptChainingPattern()

        self.injected_scenarios: Dict[str, str] = {}  # message_id -> demo scenario
        self.reports: List[Dict] = []

    def generate_swift_messages(self) -> List[Dict]:
        """Generate SWIFT messages (as dicts) for testing, incl. simulated dirty data"""
        if self.config.RANDOM_SEED is not None:
            random.seed(self.config.RANDOM_SEED)
            Faker.seed(self.config.RANDOM_SEED)
        rng = random.Random(self.config.RANDOM_SEED)

        generated = self.swift_generator.generate_messages(
            count=self.config.MESSAGE_COUNT,
            bank_count=self.config.BANK_COUNT
        )
        messages = messages_to_dicts(generated)

        self.injected_scenarios = inject_formatting_errors(messages, self.config.MALFORMED_RATIO, rng)
        self.injected_scenarios.update(inject_suspicious_messages(
            messages, self.config.SUSPICIOUS_COUNT, rng, exclude=set(self.injected_scenarios)))
        return messages

    def process_with_evaluator_optimizer(self, messages: List[Dict]) -> List[Dict]:
        """
        Step 1: Validate and correct SWIFT messages using Evaluator-Optimizer pattern

        This method calls the evaluator optimizer pattern to validate and fix messages.
        """
        print("\n" + "=" * 60)
        print("STEP 1: EVALUATOR-OPTIMIZER PATTERN")
        print("=" * 60)

        # Call the evaluator optimizer's process method
        validated_messages = self.evaluator_optimizer.process_with_evaluator_optimizer(messages)
        return validated_messages

    def process_with_parallelization(self, messages: List[Dict]) -> List[Dict]:
        """
        Step 2: Process messages in parallel with fraud detection

        This method uses parallel processing to run multiple fraud detection agents.
        """
        print("\n" + "=" * 60)
        print("STEP 2: PARALLELIZATION PATTERN")
        print("=" * 60)

        # Process messages in parallel using fraud detection agents
        processed_messages = self.parallelization_agent.process_batch_parallel(messages)
        return processed_messages

    def process_with_prompt_chaining(self, messages: List[Dict]) -> Dict:
        """
        Step 3: Enhanced fraud analysis using Prompt Chaining pattern

        This method chains multiple AI agents for comprehensive fraud analysis.
        """
        print("\n" + "=" * 60)
        print("STEP 3: PROMPT CHAINING PATTERN")
        print("=" * 60)

        # Process through the chain of agents
        chain_results = self.prompt_chaining_agent.process_chain(messages)
        return chain_results

    def report_sets(self, messages: List[Dict]) -> List[Tuple[str, str, List[Dict]]]:
        """
        Build the message sets (filters) that each get their own orchestrator report.

        Set 1: non-fraudulent messages
        Set 2: high-value transactions (amount > Config.HIGH_VALUE_THRESHOLD)
        Set 3: messages flagged as fraudulent
        Fallbacks (MT103-only, MT202-only) are used if fewer than MIN_REPORTS sets are non-empty.
        """
        threshold = self.config.HIGH_VALUE_THRESHOLD
        filters: List[Tuple[str, str, Callable[[Dict], bool]]] = [
            ("clean_transactions", "non-fraudulent messages",
             lambda m: m.get('fraud_status') != "FRAUDULENT"),
            ("high_value_transactions", f"amount > {threshold:,.0f}",
             lambda m: (parse_amount(m) or 0) > threshold),
            ("fraud_flagged_transactions", "messages flagged as fraudulent",
             lambda m: m.get('fraud_status') == "FRAUDULENT"),
            ("mt103_transactions", "MT103 messages only", lambda m: m.get('message_type') == "MT103"),
            ("mt202_transactions", "MT202 messages only", lambda m: m.get('message_type') == "MT202"),
        ]
        sets = [(name, desc, [m for m in messages if keep(m)]) for name, desc, keep in filters]
        selected = [s for s in sets[:3] if s[2]]
        for extra in sets[3:]:
            if len(selected) >= MIN_REPORTS:
                break
            if extra[2]:
                selected.append(extra)
        return selected

    def process_with_orchestrator_worker(self, messages: List[Dict]) -> List[Dict]:
        """
        Step 4: Process transactions using Orchestrator-Worker pattern

        This method uses an orchestrator to create tasks and workers to execute them.
        One report is produced (and saved) for every message filter in report_sets().
        """
        print("\n" + "=" * 60)
        print("STEP 4: ORCHESTRATOR-WORKER PATTERN")
        print("=" * 60)

        # TODO 5: two (or more) different report sets from different message filters
        self.reports = []
        for name, description, subset in self.report_sets(messages):
            print(f"\n--- Report set '{name}': {description} ({len(subset)} messages) ---")
            self.reports.append(self.orchestrator_worker.process_with_orchestrator(
                subset, report_name=name, output_dir=self.config.get_output_dir()))

        files = [f for r in self.reports for f in r.get('report_files', [])]
        print(f"\nGenerated {len(self.reports)} reports ({len(files)} files) in {self.config.get_output_dir()}")
        return self.reports

    def save_pipeline_summary(self, summary: Dict) -> str:
        """Write the end-to-end pipeline summary as JSON; returns its path."""
        directory = self.config.get_output_dir()
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "pipeline_summary.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, default=str)
        return path

    def run(self) -> Dict:
        """Main execution method - Orchestrates all agent patterns in sequence"""
        try:
            print("=" * 60)
            print("SWIFT TRANSACTION PROCESSING SYSTEM")
            print("=" * 60)
            print(f"LLM mode: {describe_llm_mode()}")

            # Step 0: Generate SWIFT messages
            print("\nGenerating SWIFT messages...")
            messages = self.generate_swift_messages()
            print(f"Generated {len(messages)} SWIFT messages "
                  f"({len(self.injected_scenarios)} with simulated formatting/fraud scenarios)")

            # TODO 1: Evaluator-Optimizer validates and corrects the raw messages
            validated_messages = self.process_with_evaluator_optimizer(messages)

            # TODO 2: Parallel fraud detection on the validated messages
            processed_messages = self.process_with_parallelization(validated_messages)

            # TODO 3: Prompt chain (Junior Analyst -> Technical Analyst -> ... -> Compliance Officer)
            chain_results = self.process_with_prompt_chaining(processed_messages)

            # TODO 4: Orchestrator-worker reports built from the processed messages
            reports = self.process_with_orchestrator_worker(processed_messages)

            summary = {
                "llm_mode": describe_llm_mode(),
                "messages_generated": len(messages),
                "validation_status": _count(validated_messages, 'validation_status'),
                "fraud_status": _count(processed_messages, 'fraud_status'),
                "fraud_decisions": _count(processed_messages, 'fraud_decision'),
                "chain_log": chain_results.get('chain_log', []),
                "reports": [{"name": r['report_name'], "messages": r['report'].get('message_count', 0),
                             "files": r['report_files'],
                             "reconciliation_verified": bool(r['report'].get('reconciliation_verified', False)),
                             "computed_totals_by_currency": r['report'].get('total_amount_by_currency_exact', {}),
                             "authoritative_facts": (r['report'].get('batch_metrics') or {}).get('authoritative_facts'),
                             "executive_summary_reconciled": bool(r['report'].get('executive_summary_reconciled', False)),
                             } for r in reports],
                "all_reports_reconciled": all(bool(r['report'].get('reconciliation_verified', False))
                                              for r in reports) if reports else False,
                "injected_scenarios": self.injected_scenarios,
            }
            summary_path = self.save_pipeline_summary(summary)

            print("\n" + "=" * 60)
            print("PROCESSING COMPLETE")
            print("=" * 60)
            print(f"Reports generated: {len(reports)}")
            print(f"Pipeline summary: {summary_path}")
            return {"messages": processed_messages, "chain_results": chain_results,
                    "reports": reports, "summary": summary, "summary_path": summary_path}

        except Exception as e:
            print(f"Error in main execution: {e}")
            raise


def _count(messages: List[Dict], key: str) -> Dict[str, int]:
    """Count the values of a field across messages."""
    counts: Dict[str, int] = {}
    for message in messages:
        value = str(message.get(key, "N/A"))
        counts[value] = counts.get(value, 0) + 1
    return counts


if __name__ == "__main__":
    system = SWIFTProcessingSystem()
    system.run()
