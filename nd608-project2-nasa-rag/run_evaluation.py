#!/usr/bin/env python3
"""Batch evaluation of the NASA RAG system with RAGAS.

For every question in the evaluation dataset this script
  1. retrieves context from ChromaDB (rag_client),
  2. generates an answer (llm_client),
  3. scores it with RAGAS (ragas_evaluator.evaluate_batch) - using the expected response as the
     reference for the optional BLEU / ROUGE / context-precision metrics when those packages exist,
and writes a JSON + Markdown report with per-question scores and an aggregate summary.

Usage:
    export OPENAI_API_KEY=...        # (voc- keys use the Vocareum endpoint automatically)
    python run_evaluation.py --dataset test_questions.json --chroma-dir ./chroma_db_openai
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import llm_client
import openai_config
import rag_client
import ragas_evaluator

logging.basicConfig(level=logging.WARNING, format="%(asctime)s - %(levelname)s - %(message)s")
openai_config.install_log_redaction()
logger = logging.getLogger("run_evaluation")


def load_questions(path: str) -> List[Dict[str, Any]]:
    """Load questions from test_questions.json ({"questions": [...]} or a plain list)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    questions = data.get("questions", []) if isinstance(data, dict) else data
    return [q for q in questions if isinstance(q, dict) and q.get("question")]


def run_pipeline(questions: List[Dict[str, Any]], collection, openai_key: Optional[str], model: str,
                 n_results: int, use_mission_filter: bool) -> List[Dict[str, Any]]:
    """Retrieve + generate for each question; returns the items ready for evaluate_batch."""
    items = []
    for q in questions:
        mission = q.get("mission") if use_mission_filter else None
        try:
            docs = rag_client.retrieve_documents(collection, q["question"], n_results, mission, openai_key)
            documents = (docs or {}).get("documents", [[]])[0]
            metadatas = (docs or {}).get("metadatas", [[]])[0]
            context = rag_client.format_context(documents, metadatas)
            answer = llm_client.generate_response(openai_key, q["question"], context, [], model)
        except Exception as error:
            logger.error("Question %s failed: %s", q.get("id"), openai_config.safe_error(error, openai_key))
            documents, answer = [], ""
        items.append({
            "id": q.get("id"), "category": q.get("category"), "question": q["question"],
            "answer": answer, "contexts": documents, "reference": q.get("expected_response"),
            "expected_keywords": q.get("expected_keywords", []),
        })
    return items


def keyword_hit_rate(item: Dict[str, Any]) -> Optional[float]:
    """Cheap retrieval sanity check: share of expected keywords found in the retrieved text."""
    keywords = [k.lower() for k in item.get("expected_keywords", []) if k]
    if not keywords:
        return None
    haystack = " ".join(item.get("contexts", [])).lower() + " " + (item.get("answer") or "").lower()
    return round(sum(k in haystack for k in keywords) / len(keywords), 3)


def to_markdown(report: Dict[str, Any]) -> str:
    lines = ["# NASA RAG Evaluation Report", "",
             "Questions: {} | evaluated: {} | failed: {}".format(
                 report["num_questions"], report["num_evaluated"], report["num_failed"]), "",
             "## Aggregate scores", "", "| Metric | Mean | Min | Max | N |", "|---|---|---|---|---|"]
    for name, s in sorted(report["summary"].items()):
        lines.append("| {} | {} | {} | {} | {} |".format(name, s["mean"], s["min"], s["max"], s["count"]))
    lines += ["", "## Per question", ""]
    for row in report["results"]:
        lines.append("### Q{} [{}] {}".format(row.get("id", row["index"] + 1), row.get("category"), row.get("question")))
        if "error" in row:
            lines.append("- Evaluation error: {}".format(row["error"]))
        else:
            lines.append("- Scores: {}".format(", ".join("{}={}".format(k, v) for k, v in row["scores"].items())))
        if row.get("keyword_hit_rate") is not None:
            lines.append("- Expected-keyword hit rate: {}".format(row["keyword_hit_rate"]))
        lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Batch RAGAS evaluation for the NASA RAG system")
    parser.add_argument("--dataset", default="test_questions.json")
    parser.add_argument("--chroma-dir", default="./chroma_db_openai")
    parser.add_argument("--collection-name", default="nasa_space_missions_text")
    parser.add_argument("--openai-key", default=None, help="defaults to the OPENAI_API_KEY environment variable")
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--n-results", type=int, default=3)
    parser.add_argument("--use-mission-filter", action="store_true",
                        help="restrict retrieval to each question's mission")
    parser.add_argument("--limit", type=int, default=0, help="only evaluate the first N questions")
    parser.add_argument("--output", default="evaluation_report.json", help="JSON report path (a .md copy is also written)")
    args = parser.parse_args(argv)

    key = openai_config.resolve_api_key(args.openai_key)
    if not key:
        parser.error("an OpenAI API key is required: set OPENAI_API_KEY or pass --openai-key")

    questions = load_questions(args.dataset)
    if args.limit:
        questions = questions[:args.limit]
    if not questions:
        print("No questions found in {}".format(args.dataset))
        return 1

    collection, ok, error = rag_client.initialize_rag_system(args.chroma_dir, args.collection_name)
    if not ok:
        print("Could not open the collection: {}. Run embedding_pipeline.py first.".format(error))
        return 1

    items = run_pipeline(questions, collection, key, args.model, args.n_results, args.use_mission_filter)
    report = ragas_evaluator.evaluate_batch(items, openai_key=key)
    for row, item in zip(report["results"], items):
        row["id"] = item["id"]
        row["answer"] = item["answer"]
        row["num_contexts"] = len(item["contexts"])
        row["keyword_hit_rate"] = keyword_hit_rate(item)

    out = Path(args.output)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out.with_suffix(".md").write_text(to_markdown(report), encoding="utf-8")

    print("Evaluated {}/{} questions".format(report["num_evaluated"], report["num_questions"]))
    for name, s in sorted(report["summary"].items()):
        print("  {:<22} mean={:<7} min={:<7} max={:<7} (n={})".format(name, s["mean"], s["min"], s["max"], s["count"]))
    print("Report written to {} and {}".format(out, out.with_suffix(".md")))
    return 0 if report["num_evaluated"] else 1


if __name__ == "__main__":
    sys.exit(main())
