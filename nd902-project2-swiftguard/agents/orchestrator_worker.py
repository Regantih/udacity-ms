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
from typing import Any, Dict, List, Optional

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

            user_prompt = f"""Execute this task:
Task ID: {task.get('task_id')}
Type: {task_type}
Description: {description}

DATA_JSON:
{json.dumps(task_data, indent=2, default=str)}

Return your results in JSON format (include a short "summary" and a "findings" list)."""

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
        """Combine the plan and worker results into one structured report."""
        totals: Dict[str, float] = {}
        types: Dict[str, int] = {}
        fraud: Dict[str, int] = {}
        for m in messages:
            value = parse_amount(m)
            parts = str(m.get("amount") or "").split()
            currency = parts[-1] if len(parts) > 1 else str(m.get("currency") or "N/A")
            if value is not None:
                totals[currency] = round(totals.get(currency, 0.0) + value, 2)
            types[str(m.get("message_type"))] = types.get(str(m.get("message_type")), 0) + 1
            fraud[str(m.get("fraud_status", "UNKNOWN"))] = fraud.get(str(m.get("fraud_status", "UNKNOWN")), 0) + 1

        sections = []
        for r in results:
            body = r.get("results") if isinstance(r.get("results"), dict) else {}
            sections.append({
                "task_id": r.get("task_id"),
                "title": str(r.get("type", "task")).replace("_", " ").title(),
                "status": r.get("status"),
                "summary": body.get("summary") or r.get("error") or "",
                "findings": body.get("findings", []),
                "risk_level": body.get("risk_level"),
            })
        summary_section = next((s for s in sections if s["title"] == "Summary Report" and s["summary"]), None)
        executive = summary_section["summary"] if summary_section else plan.get("analysis", "")

        return {
            "report_name": report_name,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "message_count": len(messages),
            "message_ids": [m.get("message_id") for m in messages],
            "message_types": types,
            "fraud_status_counts": fraud,
            "total_amount_by_currency": totals,
            "orchestrator_analysis": plan.get("analysis"),
            "plan_source": plan.get("plan_source"),
            "task_plan": [{k: t.get(k) for k in ("task_id", "type", "priority", "description")}
                          | {"message_count": len(t.get("message_ids", []))} for t in plan.get("tasks", [])],
            "executive_summary": executive,
            "sections": sections,
            "tasks_completed": sum(1 for r in results if r.get("status") == "completed"),
            "tasks_failed": sum(1 for r in results if r.get("status") != "completed"),
        }

    @staticmethod
    def render_markdown(report: Dict) -> str:
        """Render a report dict as readable Markdown."""
        lines = [
            f"# SWIFT Batch Report: {report['report_name']}",
            "",
            f"*Generated {report['generated_at']}*",
            "",
            "## Overview",
            f"- Messages: **{report['message_count']}**",
            f"- Message types: {json.dumps(report['message_types'])}",
            f"- Fraud status: {json.dumps(report['fraud_status_counts'])}",
            f"- Total value: {json.dumps(report['total_amount_by_currency'])}",
            f"- Tasks: {report['tasks_completed']} completed, {report['tasks_failed']} failed "
            f"(plan source: {report['plan_source']})",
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
            lines += ["", f"## {s['title']} ({s['task_id']}, {s['status']})", "", str(s["summary"]), ""]
            for finding in s["findings"][:25]:
                lines.append(f"- {json.dumps(finding, default=str)}")
        return "\n".join(lines) + "\n"

    def save_report(self, report: Dict, output_dir: Optional[str] = None) -> List[str]:
        """Write the report as JSON and Markdown; returns the file paths."""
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
