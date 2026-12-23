"""RAGAS evaluation for the NASA RAG chat system.

Metrics
-------
* Response Relevancy  (LLM + embeddings)  - does the answer address the question?
* Faithfulness        (LLM)               - is every claim in the answer supported by the retrieved context?
* Optional, only when a reference answer is available AND the optional packages are installed:
  BLEU (sacrebleu), ROUGE (rouge_score), non-LLM context precision (rapidfuzz).

Public API
----------
* evaluate_response_quality(question, answer, contexts, ...) -> {"response_relevancy": 0.91, "faithfulness": 0.85}
  (or {"error": "..."} when the input is unusable / RAGAS is unavailable)
* evaluate_batch(items, ...) -> per-question results + aggregate summary
"""

import importlib.util
import logging
import math
import sys
import types
from typing import Any, Dict, List, Optional

import openai_config

logger = logging.getLogger(__name__)


def _install_vertexai_compat_shim() -> None:
    """RAGAS 0.4.3 imports ChatVertexAI / VertexAI from old langchain-community paths that newer
    LangChain versions no longer ship (README section "VertexAI Import Compatibility Fix").
    Instead of editing site-packages, register the equivalent classes from
    langchain-google-vertexai under the old import paths. No-op when the old paths still exist.
    """
    try:
        if importlib.util.find_spec("langchain_community.chat_models.vertexai") is not None:
            return
    except (ImportError, ValueError):
        pass
    try:
        from langchain_google_vertexai import ChatVertexAI, VertexAI  # type: ignore

        module = types.ModuleType("langchain_community.chat_models.vertexai")
        module.ChatVertexAI = ChatVertexAI
        sys.modules["langchain_community.chat_models.vertexai"] = module
        import langchain_community.llms as community_llms  # type: ignore

        community_llms.VertexAI = VertexAI
    except Exception as error:  # pragma: no cover - only when the vertex package is missing
        logger.debug("VertexAI compatibility shim not installed: %s", error)


_install_vertexai_compat_shim()

# RAGAS imports (guarded: the chat app must still start when RAGAS is not usable)
try:
    from ragas import SingleTurnSample, EvaluationDataset
    from ragas.metrics import ResponseRelevancy, Faithfulness
    from ragas import evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.run_config import RunConfig
    from langchain_openai import ChatOpenAI
    from langchain_openai import OpenAIEmbeddings

    RAGAS_AVAILABLE = True
    RAGAS_IMPORT_ERROR = ""
except Exception as _import_error:  # ImportError, ModuleNotFoundError, version problems ...
    RAGAS_AVAILABLE = False
    RAGAS_IMPORT_ERROR = "{}: {}".format(type(_import_error).__name__, _import_error)

EVALUATOR_MODEL = "gpt-4.1-mini"
EVALUATOR_EMBEDDING_MODEL = "text-embedding-3-small"
MAX_CONTEXT_CHARS = 4000  # per context chunk sent to the evaluator

# RAGAS metric name -> friendly key returned to callers
FRIENDLY_NAMES = {
    "answer_relevancy": "response_relevancy",
    "response_relevancy": "response_relevancy",
    "faithfulness": "faithfulness",
    "bleu_score": "bleu_score",
    "rouge_score": "rouge_score",
    "non_llm_context_precision_with_reference": "context_precision",
}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _clean_contexts(contexts: Any) -> List[str]:
    """Accept a list (or a single string); drop empty / non-string entries and truncate long ones."""
    if contexts is None:
        return []
    if isinstance(contexts, str):
        contexts = [contexts]
    try:
        items = list(contexts)
    except TypeError:
        return []
    cleaned = []
    for item in items:
        if isinstance(item, str) and item.strip():
            cleaned.append(item.strip()[:MAX_CONTEXT_CHARS])
    return cleaned


def validate_inputs(question: Any, answer: Any, contexts: Any) -> Optional[str]:
    """Return an error message for unusable input, or None when the input is fine."""
    if not isinstance(question, str) or not question.strip():
        return "Question must be a non-empty string"
    if not isinstance(answer, str) or not answer.strip():
        return "Answer must be a non-empty string"
    if not _clean_contexts(contexts):
        return "At least one non-empty retrieved context is required"
    return None


def _build_evaluators(openai_key: Optional[str] = None, model: str = EVALUATOR_MODEL):
    """Create the RAGAS evaluator LLM + embeddings (Vocareum / OpenAI aware)."""
    kwargs = openai_config.client_kwargs(openai_key)
    # Evaluator LLM (gpt-4.1-mini) and evaluator embeddings (text-embedding-3-small)
    evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model=model, temperature=0, **kwargs))
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model=EVALUATOR_EMBEDDING_MODEL, check_embedding_ctx_length=False, **kwargs)
    )
    return evaluator_llm, evaluator_embeddings


def _build_metrics(evaluator_llm, evaluator_embeddings, with_reference: bool = False) -> list:
    """One instance per metric. Core metrics always; optional ones only if their packages exist."""
    metrics = [
        ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
        Faithfulness(llm=evaluator_llm),
    ]
    if with_reference:
        try:
            from ragas.metrics import BleuScore, RougeScore, NonLLMContextPrecisionWithReference

            for factory in (BleuScore, RougeScore, NonLLMContextPrecisionWithReference):
                try:
                    metrics.append(factory())
                except ImportError as error:  # optional dependency missing
                    logger.info("Skipping optional metric %s: %s", factory.__name__, error)
        except ImportError:
            pass
    return metrics


def _score_sample(sample_kwargs: Dict[str, Any], metrics: list, evaluator_llm, evaluator_embeddings) -> Dict[str, float]:
    """Run RAGAS on one sample and return {friendly_metric_name: score} (NaN/failed metrics omitted)."""
    dataset = EvaluationDataset(samples=[SingleTurnSample(**sample_kwargs)])
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        run_config=RunConfig(timeout=120, max_retries=3, max_workers=4),
        raise_exceptions=False,
        show_progress=False,
    )
    row = result.scores[0] if getattr(result, "scores", None) else {}
    scores: Dict[str, float] = {}
    for name, value in row.items():
        if _is_number(value):
            base_name = str(name).split("(")[0]  # e.g. "rouge_score(mode=fmeasure)" -> "rouge_score"
            scores[FRIENDLY_NAMES.get(base_name, base_name)] = round(float(value), 4)
    return scores


def evaluate_response_quality(question: str, answer: str, contexts: List[str],
                              openai_key: Optional[str] = None,
                              reference: Optional[str] = None,
                              model: str = EVALUATOR_MODEL) -> Dict[str, float]:
    """Evaluate response quality using RAGAS metrics

    Returns a dict like `{"response_relevancy": 0.93, "faithfulness": 0.88}` or `{"error": "..."}`.
    `reference` (optional expected answer) enables the extra BLEU / ROUGE / context-precision metrics.
    """
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS not available ({})".format(RAGAS_IMPORT_ERROR)}

    problem = validate_inputs(question, answer, contexts)
    if problem:
        return {"error": problem}

    try:
        evaluator_llm, evaluator_embeddings = _build_evaluators(openai_key, model)
        sample_kwargs: Dict[str, Any] = dict(
            user_input=question.strip(),
            response=answer.strip(),
            retrieved_contexts=_clean_contexts(contexts),
        )
        if isinstance(reference, str) and reference.strip():
            sample_kwargs["reference"] = reference.strip()
            sample_kwargs["reference_contexts"] = [reference.strip()]
        metrics = _build_metrics(evaluator_llm, evaluator_embeddings, with_reference="reference" in sample_kwargs)
        scores = _score_sample(sample_kwargs, metrics, evaluator_llm, evaluator_embeddings)
    except ValueError as error:  # e.g. missing API key (message contains no secret)
        return {"error": str(error)}
    except Exception as error:
        return {"error": "Evaluation failed: {}".format(openai_config.safe_error(error, openai_key))}

    if not scores:
        return {"error": "RAGAS returned no valid scores (the evaluator LLM call may have failed)"}
    return scores


def summarize_scores(per_question: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """Aggregate per-question score dicts into mean / min / max / count per metric."""
    collected: Dict[str, List[float]] = {}
    for row in per_question:
        scores = row.get("scores") or {}
        for name, value in scores.items():
            if _is_number(value):
                collected.setdefault(name, []).append(float(value))
    return {
        name: {
            "mean": round(sum(values) / len(values), 4),
            "min": round(min(values), 4),
            "max": round(max(values), 4),
            "count": len(values),
        }
        for name, values in collected.items()
    }


def evaluate_batch(items: List[Dict[str, Any]], openai_key: Optional[str] = None,
                   model: str = EVALUATOR_MODEL) -> Dict[str, Any]:
    """Evaluate many (question, answer, contexts[, reference]) items.

    Every item is scored independently, so one bad item never stops the batch.
    Returns `{"results": [...per question...], "summary": {metric: {mean,min,max,count}}, ...}`.
    """
    results: List[Dict[str, Any]] = []
    if not isinstance(items, list) or not items:
        return {"results": [], "summary": {}, "num_questions": 0, "num_evaluated": 0, "num_failed": 0,
                "error": "No items to evaluate"}

    for index, item in enumerate(items):
        if not isinstance(item, dict):
            results.append({"index": index, "error": "Item must be a dict with question/answer/contexts"})
            continue
        question = item.get("question")
        scores = evaluate_response_quality(
            question, item.get("answer"), item.get("contexts"),
            openai_key=openai_key, reference=item.get("reference"), model=model,
        )
        row = {"index": index, "question": question, "category": item.get("category")}
        if "error" in scores:
            row["error"] = scores["error"]
        else:
            row["scores"] = scores
        results.append(row)

    evaluated = [r for r in results if "scores" in r]
    return {
        "results": results,
        "summary": summarize_scores(evaluated),
        "num_questions": len(items),
        "num_evaluated": len(evaluated),
        "num_failed": len(results) - len(evaluated),
    }
