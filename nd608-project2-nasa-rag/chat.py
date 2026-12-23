#!/usr/bin/env python3
"""
NASA RAG Chat with RAGAS Evaluation Integration

Enhanced version of the simple RAG chat that includes real-time evaluation
and feedback collection for continuous improvement.

Run with:  streamlit run chat.py
"""

import streamlit as st
import os
import json
import pandas as pd

import ragas_evaluator
import rag_client
import llm_client
import openai_config

from pathlib import Path
from typing import Dict, List, Optional

# RAGAS imports
try:
    from ragas import SingleTurnSample
    RAGAS_AVAILABLE = ragas_evaluator.RAGAS_AVAILABLE
except Exception:
    RAGAS_AVAILABLE = False
    st.warning("RAGAS not available. Install with: pip install ragas")

# Page configuration
st.set_page_config(
    page_title="NASA RAG Chat with Evaluation",
    page_icon="🚀",
    layout="wide"
)

def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB backends in the project directory"""

    return rag_client.discover_chroma_backends()


@st.cache_resource(show_spinner=False)
def _open_collection(chroma_dir: str, collection_name: str):
    """Open a collection once and reuse it; raises on failure so errors are never cached."""
    collection, success, error = rag_client.initialize_rag_system(chroma_dir, collection_name)
    if not success:
        raise RuntimeError(error)
    return collection


def initialize_rag_system(chroma_dir: str, collection_name: str):
    """Initialize the RAG system with specified backend (cached for performance)"""

    try:
        return _open_collection(chroma_dir, collection_name), True, ""
    except Exception as e:
        return None, False, openai_config.redact(e)

def retrieve_documents(collection, query: str, n_results: int = 3, 
                      mission_filter: Optional[str] = None, openai_key: Optional[str] = None) -> Optional[Dict]:
    """Retrieve relevant documents from ChromaDB with optional filtering"""
    try:
        return rag_client.retrieve_documents(collection, query, n_results, mission_filter, openai_key)
    except Exception as e:
        st.error(f"Error retrieving documents: {openai_config.redact(e)}")
        return None

def format_context(documents: List[str], metadatas: List[Dict]) -> str:
    """Format retrieved documents into context"""
    
    return rag_client.format_context(documents, metadatas)

def generate_response(openai_key, user_message: str, context: str, 
                     conversation_history: List[Dict], model: str = "gpt-4.1-mini") -> str:
    """Generate response using OpenAI with context"""
    try:
        return llm_client.generate_response(openai_key, user_message, context, conversation_history, model)
    except Exception as e:
        return f"Error generating response: {openai_config.redact(e)}"

def evaluate_response_quality(question: str, answer: str, contexts: List[str],
                              openai_key: Optional[str] = None) -> Dict[str, float]:
    """Evaluate response quality using RAGAS metrics"""
    try:
        return ragas_evaluator.evaluate_response_quality(question, answer, contexts, openai_key=openai_key)
    except Exception as e:
        return {"error": f"Evaluation failed: {openai_config.redact(e)}"}

def display_evaluation_metrics(scores: Dict[str, float]):
    """Display evaluation metrics in the sidebar"""
    if "error" in scores:
        st.sidebar.error(f"Evaluation Error: {scores['error']}")
        return
    
    st.sidebar.subheader("📊 Response Quality")
    
    for metric_name, score in scores.items():
        if isinstance(score, (int, float)):
            # Color code based on score
            if score >= 0.8:
                color = "green"
            elif score >= 0.6:
                color = "orange"
            else:
                color = "red"
            
            st.sidebar.metric(
                label=metric_name.replace('_', ' ').title(),
                value=f"{score:.3f}",
                delta=None
            )
            
            # Add progress bar (clamped: st.progress only accepts 0..1)
            st.sidebar.progress(min(max(float(score), 0.0), 1.0))


def build_sources(docs_result: Optional[Dict]) -> List[Dict[str, str]]:
    """Small, display-friendly list of the retrieved chunks (shown under each answer)."""
    sources: List[Dict[str, str]] = []
    if not docs_result or not docs_result.get("documents"):
        return sources
    docs = docs_result["documents"][0]
    metas = (docs_result.get("metadatas") or [[]])[0]
    dists = (docs_result.get("distances") or [[]])[0] if docs_result.get("distances") else []
    for i, doc in enumerate(docs):
        meta = metas[i] if i < len(metas) and metas[i] else {}
        distance = dists[i] if i < len(dists) else None
        sources.append({
            "label": "Source {}: {} - {} ({})".format(
                i + 1,
                str(meta.get("mission", "unknown")).replace("_", " ").title(),
                meta.get("source", "unknown"),
                "distance {:.3f}".format(distance) if isinstance(distance, (int, float)) else "n/a",
            ),
            "text": (doc or "")[:600],
        })
    return sources


def show_sources(sources: List[Dict[str, str]]):
    if not sources:
        return
    with st.expander("📚 Retrieved sources ({})".format(len(sources))):
        for source in sources:
            st.markdown("**{}**".format(source["label"]))
            st.caption(source["text"])


def main():
    st.title("🚀 NASA Space Mission Chat with Evaluation")
    st.markdown("Chat with AI about NASA space missions with real-time quality evaluation")
    
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "current_backend" not in st.session_state:
        st.session_state.current_backend = None
    if "last_evaluation" not in st.session_state:
        st.session_state.last_evaluation = None
    if "last_contexts" not in st.session_state:
        st.session_state.last_contexts = []
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("🔧 Configuration")
        
        # Discover available backends
        with st.spinner("Discovering ChromaDB backends..."):
            available_backends = discover_chroma_backends()
        
        if not available_backends:
            st.error("No ChromaDB backends found!")
            st.info("Please run the embedding pipeline first:\n`python embedding_pipeline.py --data-path ./data_text`")
            st.stop()
        
        # Backend selection
        st.subheader("📊 ChromaDB Backend")
        backend_options = {k: v["display_name"] for k, v in available_backends.items()}
        
        selected_backend_key = st.selectbox(
            "Select Document Collection",
            options=list(backend_options.keys()),
            format_func=lambda x: backend_options[x],
            help="Choose which document collection to use for retrieval"
        )
        
        selected_backend = available_backends[selected_backend_key]
        
        # API Key input
        st.subheader("🔑 OpenAI Settings")
        openai_key = st.text_input(
            "OpenAI API Key", 
            type="password",
            value=os.getenv("OPENAI_API_KEY", ""),
            help="Enter your OpenAI API key (voc- keys automatically use the Vocareum endpoint)"
        )
        
        if not openai_key:
            st.warning("Please enter your OpenAI API key")
            st.stop()
        else:
            os.environ["CHROMA_OPENAI_API_KEY"] = openai_key
            base_url = openai_config.resolve_base_url(openai_key)
            st.caption("Endpoint: {}".format(base_url or "api.openai.com (default)"))
        
        # Model selection
        model_choice = st.selectbox(
            "OpenAI Model",
            options=["gpt-4.1-mini", "gpt-4.1", "gpt-4o", "gpt-4o-mini"],
            help="Choose the OpenAI model for responses"
        )
        
        # Mission selection (metadata filter)
        st.subheader("🛰️ Mission")
        mission_label = st.selectbox(
            "Mission to search",
            options=list(rag_client.MISSION_OPTIONS.keys()),
            help="Restrict retrieval to one mission, or search all missions"
        )
        mission_filter = rag_client.MISSION_OPTIONS[mission_label]
        
        # Retrieval settings
        st.subheader("🔍 Retrieval Settings")
        n_docs = st.slider("Documents to retrieve", 1, 10, 3)
        
        # Evaluation settings
        st.subheader("📊 Evaluation Settings")
        enable_evaluation = st.checkbox("Enable RAGAS Evaluation", value=RAGAS_AVAILABLE)
        
        # Initialize RAG system when backend changes
        if (st.session_state.current_backend != selected_backend_key):
            st.session_state.current_backend = selected_backend_key
            # Clear cache to force reinitialization
            st.cache_resource.clear()
    
    # Initialize RAG system
    with st.spinner("Initializing RAG system..."):

        collection, success, error = initialize_rag_system(
            selected_backend["directory"], 
            selected_backend["collection_name"]
        )
    
    if not success:
        st.error(f"Failed to initialize RAG system: {error}")
        st.stop()
    
    # Display evaluation metrics if available
    if st.session_state.last_evaluation and enable_evaluation:
        display_evaluation_metrics(st.session_state.last_evaluation)
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            show_sources(message.get("sources", []))
    
    # Chat input
    if prompt := st.chat_input("Ask about NASA space missions..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate assistant response
        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating response..."):
                # Retrieve relevant documents (optionally restricted to one mission)
                docs_result = retrieve_documents(
                    collection, 
                    prompt, 
                    n_docs,
                    mission_filter,
                    openai_key
                )
                
                # Format context
                context = ""
                contexts_list = []
                if docs_result and docs_result.get("documents") and docs_result["documents"][0]:
                    context = format_context(docs_result["documents"][0], docs_result["metadatas"][0])
                    contexts_list = docs_result["documents"][0]
                    st.session_state.last_contexts = contexts_list
                sources = build_sources(docs_result)
                
                # Generate response
                response = generate_response(
                    openai_key, 
                    prompt, 
                    context, 
                    st.session_state.messages[:-1],
                    model_choice
                )
                st.markdown(response)
                show_sources(sources)
                
                # Evaluate response quality if enabled
                if enable_evaluation and RAGAS_AVAILABLE:
                    with st.spinner("Evaluating response quality..."):
                        evaluation_scores = evaluate_response_quality(
                            prompt, 
                            response, 
                            contexts_list,
                            openai_key
                        )
                        st.session_state.last_evaluation = evaluation_scores
        
        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response, "sources": sources})
        st.rerun()


if __name__ == "__main__":
    main()
