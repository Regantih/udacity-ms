"""
Evaluation Metrics for Information Retrieval
"""
import numpy as np
from typing import Dict, List


class IRMetrics:
    """Information Retrieval evaluation metrics.

    Query population policy (applies to every metric):
    - Averages are taken over the ground-truth query set (the keys of qrels),
      not over the keys of results.
    - A judged query with no entry in results is scored as an empty ranking,
      so it contributes 0 to Recall@k, Precision@k and MRR instead of
      silently dropping out of the average.
    - A query whose judgments contain no positive relevance (empty or all
      zeros) is excluded from every metric, because recall and reciprocal
      rank are undefined without a relevant document. This matches the
      trec_eval convention.
    - Queries that appear in results but not in qrels are ignored (unjudged).
    """

    @staticmethod
    def _relevant_docs(judgments: Dict[int, int]) -> set:
        """Doc ids with a positive relevance score."""
        return {doc_id for doc_id, score in judgments.items() if score > 0}

    @staticmethod
    def _evaluable_queries(qrels: Dict[int, Dict[int, int]]) -> List[int]:
        """Judged queries with at least one relevant document."""
        return [q_id for q_id, judgments in qrels.items()
                if IRMetrics._relevant_docs(judgments)]

    @staticmethod
    def _ranking(results: Dict[int, List[int]], q_id: int) -> List[int]:
        """Ranking for a query; a missing ranking counts as empty."""
        return list(results.get(q_id, []) or [])

    @staticmethod
    def recall_at_k(results: Dict[int, List[int]], qrels: Dict[int, Dict[int, int]], k: int) -> float:
        """
        Calculate Recall@k: fraction of relevant documents found in top-k,
        averaged over every judged query with at least one relevant document.

        Args:
            results: {query_id: [doc_ids]}
            qrels: {query_id: {doc_id: relevance_score}}
            k: cutoff for top-k evaluation
        """
        scores = []
        for q_id in IRMetrics._evaluable_queries(qrels):
            relevant_docs = IRMetrics._relevant_docs(qrels[q_id])
            top_k = IRMetrics._ranking(results, q_id)[:k]
            found = len(set(top_k) & relevant_docs)
            scores.append(found / len(relevant_docs))
        return float(np.mean(scores)) if scores else 0.0

    @staticmethod
    def precision_at_k(results: Dict[int, List[int]], qrels: Dict[int, Dict[int, int]], k: int) -> float:
        """
        Calculate Precision@k: fraction of top-k that are relevant, averaged
        over every judged query with at least one relevant document.
        """
        if k <= 0:
            return 0.0
        scores = []
        for q_id in IRMetrics._evaluable_queries(qrels):
            relevant_docs = IRMetrics._relevant_docs(qrels[q_id])
            top_k = IRMetrics._ranking(results, q_id)[:k]
            found = len(set(top_k) & relevant_docs)
            scores.append(found / k)
        return float(np.mean(scores)) if scores else 0.0

    @staticmethod
    def mrr(results: Dict[int, List[int]], qrels: Dict[int, Dict[int, int]]) -> float:
        """
        Calculate Mean Reciprocal Rank (MRR) over every judged query with at
        least one relevant document. A missing or fully irrelevant ranking
        scores 0.
        """
        scores = []
        for q_id in IRMetrics._evaluable_queries(qrels):
            relevant_docs = IRMetrics._relevant_docs(qrels[q_id])
            rr = 0.0
            for rank, doc_id in enumerate(IRMetrics._ranking(results, q_id), start=1):
                if doc_id in relevant_docs:
                    rr = 1.0 / rank
                    break
            scores.append(rr)
        return float(np.mean(scores)) if scores else 0.0

    @staticmethod
    def evaluate_retrieval(results: Dict[int, List[int]], qrels: Dict[int, Dict[int, int]]) -> Dict[str, float]:
        """
        Comprehensive evaluation with standard IR metrics.
        
        Returns:
            Dictionary with metric names and values
        """
        metrics = {
            'Recall@1': IRMetrics.recall_at_k(results, qrels, 1),
            'Recall@5': IRMetrics.recall_at_k(results, qrels, 5), 
            'Recall@10': IRMetrics.recall_at_k(results, qrels, 10),
            'Precision@5': IRMetrics.precision_at_k(results, qrels, 5),
            'MRR': IRMetrics.mrr(results, qrels)
        }
        return metrics

    @staticmethod
    def print_metrics(metrics: Dict[str, float], title: str = "Evaluation Results"):
        """Pretty print evaluation metrics."""
        print(f"\n📊 {title}")
        print("=" * 40)
        for metric, value in metrics.items():
            print(f"{metric:12}: {value:.4f}")
        print("=" * 40)
