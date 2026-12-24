"""
Simple RAG System using OpenAI API with graceful offline/extractive fallback.
"""
import os
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


def _is_valid_api_key(key: Optional[str]) -> bool:
    """Return True if key looks like a configured API key (not empty or placeholder)."""
    if not key:
        return False
    stripped = key.strip()
    if not stripped:
        return False
    lower = stripped.lower()
    if lower in {"your_openai_api_key_here", "your-api-key", "changeme", "none", "null"}:
        return False
    return True


class RAGSystem:
    """Simple RAG system for answer generation using different retrievers."""
    
    def __init__(self, openai_api_key: Optional[str] = None, model: str = "gpt-3.5-turbo", temperature: float = 0.1):
        """
        Initialize RAG system.
        Falls back gracefully to an offline extractive responder when no OpenAI API key is set.
        """
        resolved_key = openai_api_key if openai_api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.model = model
        self.temperature = temperature
        self.client = None
        self.offline_mode = not _is_valid_api_key(resolved_key)
        
        if not self.offline_mode:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=resolved_key)
            except Exception as e:
                logger.warning(f"OpenAI client unavailable ({e}); falling back to offline extractive mode.")
                self.client = None
                self.offline_mode = True
    
    def _offline_extractive_answer(self, query: str, retrieved_docs: List[str], reason: str = "") -> str:
        """Return a grounded extractive summary from retrieved documents when no LLM API key is available."""
        if not retrieved_docs:
            return "No relevant documents were retrieved to answer this question."
        excerpts = []
        for i, doc in enumerate(retrieved_docs[:3], 1):
            snippet = " ".join(doc.strip().split())[:280]
            excerpts.append(f"[Document {i}] {snippet}...")
        note = f" ({reason})" if reason else ""
        return (
            f"Offline extractive summary{note} based on the top retrieved documents for '{query}':\n\n"
            + "\n\n".join(excerpts)
        )
    
    def generate_answer(self, query: str, retrieved_docs: List[str]) -> Dict[str, Any]:
        """Generate answer using retrieved documents."""
        context = "\n\n".join([f"Document {i+1}:\n{doc}" for i, doc in enumerate(retrieved_docs)])
        
        if self.offline_mode or self.client is None:
            return {
                'answer': self._offline_extractive_answer(
                    query, retrieved_docs, reason="OPENAI_API_KEY not configured"
                ),
                'context_used': context,
                'success': True,
                'error': None,
                'mode': 'offline_extractive',
            }
        
        try:
            prompt = f"""Based on the following documents, please answer the question.

Documents:
{context}

Question: {query}

Instructions:
- Use only information from the provided documents
- If the answer is not in the documents, say so
- Be concise and accurate
- Cite which documents you used

Answer:"""
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers questions based only on the provided documents."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=500
            )
            answer = response.choices[0].message.content
            
            return {
                'answer': answer,
                'context_used': context,
                'success': True,
                'error': None,
                'mode': 'openai',
            }
            
        except Exception as e:
            logger.error(f"Error generating answer via OpenAI API: {e}")
            return {
                'answer': self._offline_extractive_answer(
                    query, retrieved_docs, reason="OpenAI API unavailable"
                ),
                'context_used': context,
                'success': False,
                'error': str(e),
                'mode': 'offline_fallback',
            }
    
    def compare_rag_methods(self, query: str, retrievers_dict: Dict[str, Any], 
                           corpus_texts: List[str], k: int = 3) -> Dict[str, Dict]:
        """Compare RAG results across different retrieval methods."""
        results = {}
        
        for method_name, retriever in retrievers_dict.items():
            try:
                retrieval_results = retriever.retrieve([query], k=k)
                retrieved_doc_indices = retrieval_results[0] if retrieval_results else []
                
                retrieved_docs = [corpus_texts[idx] for idx in retrieved_doc_indices 
                                if idx < len(corpus_texts)]
                
                rag_result = self.generate_answer(query, retrieved_docs)
                
                results[method_name] = {
                    'answer': rag_result['answer'],
                    'retrieved_indices': retrieved_doc_indices,
                    'retrieved_docs': retrieved_docs,
                    'context_used': rag_result['context_used'],
                    'success': rag_result['success'],
                    'error': rag_result['error'],
                }
                
            except Exception as e:
                logger.error(f"Error with {method_name}: {e}")
                results[method_name] = {
                    'answer': f"Error with {method_name}: {str(e)}",
                    'retrieved_indices': [],
                    'retrieved_docs': [],
                    'context_used': "",
                    'success': False,
                    'error': str(e),
                }
        
        return results
