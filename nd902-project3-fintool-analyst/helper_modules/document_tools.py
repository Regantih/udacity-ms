"""
Document Tools Module - Company-specific 10-K filing analysis tools

This module provides document analysis capabilities for Apple, Google, and Tesla
10-K SEC filings using LlamaIndex vector indexing for semantic search.

Learning Objectives:
- Understand document processing with LlamaIndex
- Create vector indices for semantic search
- Build QueryEngineTool objects for document analysis
- Configure LLM and embedding models

Key Concepts:
1. LlamaIndex Settings: Configure global LLM and embedding models
2. Document Processing: Load PDFs and split into chunks
3. Vector Indexing: Create searchable vector representations
4. Query Engines: Enable natural language querying
5. Tool Creation: Wrap engines in QueryEngineTool objects

Vocareum note:
    LlamaIndex needs an explicit api_base to talk to Udacity's Vocareum OpenAI proxy.
    _configure_settings() therefore passes api_base (OPENAI_API_BASE, defaulting to
    https://openai.vocareum.com/v1) to both OpenAI() and OpenAIEmbedding().
"""

import logging
import os
from pathlib import Path
from typing import List

# LlamaIndex imports
from llama_index.core import SimpleDirectoryReader, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import VectorStoreIndex
from llama_index.core.tools import QueryEngineTool
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# Environment setup
from dotenv import load_dotenv
load_dotenv()

# Shared configuration (works both as package import and as top-level module import)
try:
    from .fintool_config import resolve_api_base, get_llm_model, get_embedding_model
except ImportError:  # pragma: no cover - when helper_modules/ itself is on sys.path
    from fintool_config import resolve_api_base, get_llm_model, get_embedding_model

# Configure logging
logger = logging.getLogger(__name__)

# Process-wide cache so the (expensive) embedding of each 10-K happens only once per
# Python session, even if several managers / coordinators are created (e.g. in a notebook).
# Key: (pdf path, mtime, embedding model, api_base, chunk size, chunk overlap)
_INDEX_CACHE = {}


class DocumentToolsManager:
    """Manager for all document analysis tools"""

    # Chunking parameters for the SentenceSplitter
    CHUNK_SIZE = 1024
    CHUNK_OVERLAP = 128
    SIMILARITY_TOP_K = 4

    def __init__(self, companies: List[str] = None, verbose: bool = False):
        """Initialize document tools manager

        Args:
            companies: List of company symbols (default: ["AAPL", "GOOGL", "TSLA"])
            verbose: Whether to print detailed progress information
        """
        self.companies = companies if companies is not None else ["AAPL", "GOOGL", "TSLA"]
        self.verbose = verbose
        self.project_root = Path.cwd()  # Use current working directory
        self.documents_dir = self.project_root / "data" / "10k_documents"

        # Company metadata
        self.company_info = {
            "AAPL": {"name": "Apple Inc.", "sector": "Technology"},
            "GOOGL": {"name": "Alphabet Inc.", "sector": "Technology"},
            "TSLA": {"name": "Tesla Inc.", "sector": "Automotive"}
        }

        # Storage for tools
        self.document_tools = []

        self._configure_settings()

        if self.verbose:
            print("✅ Document Tools Manager Initialized")

    def _configure_settings(self):
        """Configure LlamaIndex settings with OpenAI models (Vocareum compatible)

        - LLM: OpenAI "gpt-3.5-turbo", temperature=0 (deterministic answers)
        - Embeddings: OpenAI "text-embedding-ada-002"
        - Both receive api_base: the OPENAI_API_BASE environment variable, defaulting to
          the Vocareum endpoint https://openai.vocareum.com/v1 (see fintool_config).
        - Result is stored on the global Settings object used by every index/query engine.
        """
        # api_base = os.getenv("OPENAI_API_BASE", "https://openai.vocareum.com/v1")
        api_base = resolve_api_base()
        llm_model = get_llm_model()              # gpt-3.5-turbo unless LLM_MODEL is set
        embed_model = get_embedding_model()      # text-embedding-ada-002 unless overridden

        Settings.llm = OpenAI(model=llm_model, temperature=0, api_base=api_base)
        Settings.embed_model = OpenAIEmbedding(model=embed_model, api_base=api_base)

        self.api_base = api_base
        if self.verbose:
            print(f"   🔧 LlamaIndex configured: llm={llm_model}, embeddings={embed_model}, "
                  f"api_base={api_base or 'OpenAI default'}")

    def _load_index(self, company: str, pdf_path: Path, splitter: SentenceSplitter):
        """Load a PDF, chunk it and build (or reuse) the vector index for one company."""
        cache_key = (str(pdf_path), pdf_path.stat().st_mtime, getattr(Settings.embed_model, "model_name", ""),
                     self.api_base, self.CHUNK_SIZE, self.CHUNK_OVERLAP)
        if cache_key in _INDEX_CACHE:
            if self.verbose:
                print(f"   ♻️  Re-using cached vector index for {company}")
            return _INDEX_CACHE[cache_key]

        # Load the PDF (one Document per page)
        documents = SimpleDirectoryReader(input_files=[str(pdf_path)]).load_data()
        if not documents:
            raise ValueError(f"No text could be extracted from {pdf_path.name}")

        # Attach metadata that is carried into every chunk (useful for source citations)
        for doc in documents:
            doc.metadata.update({
                "company": company,
                "company_name": self.company_info[company]["name"],
                "document_type": "10-K",
                "fiscal_year": "2024",
            })

        # Split into chunks/nodes, then embed + index them
        nodes = splitter.get_nodes_from_documents(documents)
        if self.verbose:
            print(f"   📑 {company}: {len(documents)} pages -> {len(nodes)} chunks")
        index = VectorStoreIndex(nodes)
        _INDEX_CACHE[cache_key] = index
        return index

    def build_document_tools(self):
        """Build document query engines for each company

        Process each company's 10-K filing to create a searchable vector index
        and wrap it in a QueryEngineTool for the agent to use.

        Returns:
            List of QueryEngineTool objects for document analysis
        """
        if self.verbose:
            print("📄 Building document tools...")

        # Clear existing tools first to avoid duplicates
        self.document_tools = []

        # Text splitter used to chunk every filing
        splitter = SentenceSplitter(chunk_size=self.CHUNK_SIZE, chunk_overlap=self.CHUNK_OVERLAP)

        for company in self.companies:
            # Determine company name for tool description
            company_name = self.company_info[company]["name"].split()[0].lower()
            if company == "GOOGL":
                company_name = "google"

            # Create tool name
            tool_name = f"{company}_10k_filing_tool"

            # Determine PDF path
            pdf_path = self.documents_dir / f"{company}_10K_2024.pdf"

            # Check if PDF exists
            if not pdf_path.exists():
                if self.verbose:
                    print(f"   ❌ PDF not found for {company}: {pdf_path}")
                continue

            try:
                # Load -> chunk -> add metadata -> vector index
                index = self._load_index(company, pdf_path, splitter)

                # Query engine over the index (retrieves the most similar chunks, LLM answers)
                query_engine = index.as_query_engine(similarity_top_k=self.SIMILARITY_TOP_K)

                # Wrap in a QueryEngineTool with a descriptive name/description for routing
                tool = QueryEngineTool.from_defaults(
                    query_engine=query_engine,
                    name=tool_name,
                    description=(
                        f"Provides information about {self.company_info[company]['name']} ({company}, "
                        f"{self.company_info[company]['sector']} sector) from its fiscal 2024 SEC Form 10-K "
                        f"annual filing. Use for questions about {company_name}'s business segments, "
                        f"products and services, revenue sources, risk factors, competition, "
                        f"management discussion and analysis (MD&A), supply chain and legal proceedings. "
                        f"Not for live stock prices or customer data."
                    ),
                )
                self.document_tools.append(tool)

                if self.verbose:
                    print(f"   ✅ {company} tool created: {tool_name}")

            except Exception as e:
                logger.error("Error building %s tool: %s", company, e)
                if self.verbose:
                    print(f"   ❌ Error building {company} tool: {e}")

        # Return the built tools
        return self.document_tools

    def get_tools(self):
        """Get all document tools

        Returns:
            List of QueryEngineTool objects
        """
        return self.document_tools

    def query_tool(self, tool_name: str, question: str) -> str:
        """Query a specific document tool by name

        Args:
            tool_name: Name of the tool to query
            question: Question to ask the tool

        Returns:
            String response from the tool
        """
        for tool in self.document_tools:
            if tool.metadata.name == tool_name:
                result = tool.query_engine.query(question)
                return str(result)
        return f"Tool '{tool_name}' not found. Available tools: {[t.metadata.name for t in self.document_tools]}"
