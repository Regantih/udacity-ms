#!/usr/bin/env python3
"""
ChromaDB Embedding Pipeline for NASA Space Mission Data - Text Files Only

This script reads parsed text data from various NASA space mission folders and creates
a permanent ChromaDB collection with OpenAI embeddings for RAG applications.
Optimized to process only text files to avoid duplication with JSON versions.

Supported data sources:
- Apollo 11 extracted data (text files only)
- Apollo 13 extracted data (text files only)
- Apollo 11 Textract extracted data (text files only)
- Challenger transcribed audio data (text files only)

Example:
    export OPENAI_API_KEY=...            # never pass keys on the command line if you can avoid it
    python embedding_pipeline.py --data-path ./data_text --chroma-dir ./chroma_db_openai
    python embedding_pipeline.py --stats-only
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import chromadb
from chromadb.config import Settings
import openai
from openai import OpenAI
import hashlib
import time
from datetime import datetime
import argparse
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

import openai_config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('chroma_embedding_text_only.log'),
        logging.StreamHandler()
    ]
)
openai_config.install_log_redaction()  # API keys can never end up in the console or the log file
logger = logging.getLogger(__name__)
for _noisy in ("httpx", "httpcore", "openai"):  # one INFO line per API call would drown the progress output
    logging.getLogger(_noisy).setLevel(logging.WARNING)

# OpenAI embedding endpoint limits: <= 2048 inputs per request; keep requests modest
EMBEDDING_REQUEST_BATCH = 100
MAX_EMBEDDING_CHARS = 24000  # ~6k tokens, safely below the 8191-token model limit
MAX_RETRIES = 5


class ChromaEmbeddingPipelineTextOnly:
    """Pipeline for creating ChromaDB collections with OpenAI embeddings - Text files only"""
    
    def __init__(self, 
                 openai_api_key: Optional[str] = None,
                 chroma_persist_directory: str = "./chroma_db",
                 collection_name: str = "nasa_space_missions_text",
                 embedding_model: str = "text-embedding-3-small",
                 chunk_size: int = 1000,
                 chunk_overlap: int = 200):
        """
        Initialize the embedding pipeline
        
        Args:
            openai_api_key: OpenAI API key (falls back to OPENAI_API_KEY; `voc-` keys use the Vocareum URL)
            chroma_persist_directory: Directory to persist ChromaDB
            collection_name: Name of the ChromaDB collection
            embedding_model: OpenAI embedding model to use
            chunk_size: Maximum size of text chunks
            chunk_overlap: Overlap between chunks
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

        # Initialize OpenAI client (lazy-failing: --stats-only works without a key)
        self._api_key = openai_config.resolve_api_key(openai_api_key)
        self.openai_client = openai_config.create_openai_client(self._api_key) if self._api_key else None

        # Store configuration parameters
        self.chroma_persist_directory = str(chroma_persist_directory)
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Initialize ChromaDB client
        self.chroma_client = chromadb.PersistentClient(
            path=self.chroma_persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )

        # Create or get collection. Embeddings are computed here and passed to ChromaDB explicitly,
        # so the collection stores the model name for the query side (rag_client) to reuse.
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "description": "NASA space mission transcripts and documents",
                "embedding_model": self.embedding_model,
                "hnsw:space": "cosine",
            },
        )
        logger.info(
            "Collection '%s' ready in %s (%s documents)",
            self.collection_name, self.chroma_persist_directory, self.collection.count(),
        )
    
    def chunk_text(self, text: str, metadata: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
        """
        Split text into chunks with metadata
        
        Args:
            text: Text to chunk
            metadata: Base metadata for the text
            
        Returns:
            List of (chunk_text, chunk_metadata) tuples
        """
        if not text or not text.strip():
            return []
        text = text.replace("\r\n", "\n")
        total_len = len(text)

        # Short texts that don't need chunking
        if total_len <= self.chunk_size:
            single = text.strip()
            chunk_meta = dict(metadata)
            chunk_meta.update({
                'chunk_index': 0, 'total_chunks': 1, 'chunk_size': len(single),
                'start_char': 0, 'end_char': total_len,
            })
            return [(single, chunk_meta)]

        boundaries = ("\n\n", ".\n", ". ", "? ", "! ", ".\"", "\n", "; ")
        spans: List[Tuple[int, int]] = []
        start = 0
        while start < total_len:
            end = min(start + self.chunk_size, total_len)
            if end < total_len:
                # Try to break at a sentence boundary in the second half of the window
                window_start = start + self.chunk_size // 2
                best = -1
                for boundary in boundaries:
                    pos = text.rfind(boundary, window_start, end)
                    if pos != -1:
                        best = max(best, pos + len(boundary))
                    if best != -1 and boundary in ("\n\n", ".\n", ". "):
                        break
                if best == -1:  # fall back to the last whitespace so words are not cut in half
                    pos = max(text.rfind(" ", window_start, end), text.rfind("\n", window_start, end))
                    best = pos + 1 if pos != -1 else end
                end = best
            if text[start:end].strip():
                spans.append((start, end))
            if end >= total_len:
                break
            # Next chunk starts <overlap> characters before this one ended (always makes progress)
            next_start = max(end - self.chunk_overlap, start + 1)
            # Do not start in the middle of a word
            if next_start > 0 and not text[next_start - 1].isspace():
                probe = text.find(" ", next_start, min(next_start + 40, end))
                if probe != -1:
                    next_start = probe + 1
            start = next_start

        chunks: List[Tuple[str, Dict[str, Any]]] = []
        for index, (s, e) in enumerate(spans):
            chunk = text[s:e].strip()
            chunk_meta = dict(metadata)
            chunk_meta.update({
                'chunk_index': index,
                'total_chunks': len(spans),
                'chunk_size': len(chunk),
                'start_char': s,
                'end_char': e,
            })
            chunks.append((chunk, chunk_meta))
        return chunks
    
    def check_document_exists(self, doc_id: str) -> bool:
        """
        Check if a document with the given ID already exists in the collection
        
        Args:
            doc_id: Document ID to check
            
        Returns:
            True if document exists, False otherwise
        """
        try:
            result = self.collection.get(ids=[doc_id], include=[])
            return bool(result and result.get('ids'))
        except Exception as e:
            logger.error(f"Error checking document existence for {doc_id}: {e}")
            return False

    def _existing_ids(self, doc_ids: List[str]) -> set:
        """Return which of the given IDs already exist (one query for a whole batch)."""
        if not doc_ids:
            return set()
        try:
            result = self.collection.get(ids=list(doc_ids), include=[])
            return set(result.get('ids') or [])
        except Exception as e:
            logger.error(f"Error checking existing documents: {e}")
            return set()
    
    def update_document(self, doc_id: str, text: str, metadata: Dict[str, Any]) -> bool:
        """
        Update an existing document in the collection
        
        Args:
            doc_id: Document ID to update
            text: New text content
            metadata: New metadata
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Get new embedding
            embedding = self.get_embedding(text)
            
            # Update the document
            self.collection.update(
                ids=[doc_id],
                documents=[text],
                metadatas=[metadata],
                embeddings=[embedding]
            )
            logger.debug(f"Updated document: {doc_id}")
            return True
        except Exception as e:
            logger.error(f"Error updating document {doc_id}: {openai_config.safe_error(e)}")
            return False
    
    def delete_documents_by_source(self, source_pattern: str) -> int:
        """
        Delete all documents from a specific source (useful for re-processing files)
        
        Args:
            source_pattern: Pattern to match source names
            
        Returns:
            Number of documents deleted
        """
        try:
            # Get all documents
            all_docs = self.collection.get()
            
            # Find documents matching the source pattern
            ids_to_delete = []
            for i, metadata in enumerate(all_docs['metadatas']):
                if source_pattern in metadata.get('source', ''):
                    ids_to_delete.append(all_docs['ids'][i])
            
            if ids_to_delete:
                self.collection.delete(ids=ids_to_delete)
                logger.info(f"Deleted {len(ids_to_delete)} documents matching source pattern: {source_pattern}")
                return len(ids_to_delete)
            else:
                logger.info(f"No documents found matching source pattern: {source_pattern}")
                return 0
                
        except Exception as e:
            logger.error(f"Error deleting documents by source: {e}")
            return 0
    
    def get_file_documents(self, file_path: Path) -> List[str]:
        """
        Get all document IDs for a specific file
        
        Args:
            file_path: Path to the file
            
        Returns:
            List of document IDs for the file
        """
        try:
            source = file_path.stem
            mission = self.extract_mission_from_path(file_path)
            
            # Only fetch this file's documents (metadata filter) instead of the whole collection
            found = self.collection.get(
                where={"$and": [{"source": source}, {"mission": mission}]},
                include=[],
            )
            return list(found.get('ids') or [])
            
        except Exception as e:
            logger.error(f"Error getting file documents: {e}")
            return []
    
    def get_embedding(self, text: str) -> List[float]:
        """
        Get OpenAI embedding for text
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector
        """
        return self.get_embeddings([text])[0]

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Embed many texts with as few API calls as possible (retries with exponential backoff)."""
        if self.openai_client is None:
            raise ValueError(
                "No OpenAI API key available. Set OPENAI_API_KEY or pass --openai-key."
            )
        cleaned = [(t or " ")[:MAX_EMBEDDING_CHARS] or " " for t in texts]
        vectors: List[List[float]] = []
        for offset in range(0, len(cleaned), EMBEDDING_REQUEST_BATCH):
            part = cleaned[offset:offset + EMBEDDING_REQUEST_BATCH]
            last_error: Optional[BaseException] = None
            for attempt in range(MAX_RETRIES):
                try:
                    response = self.openai_client.embeddings.create(model=self.embedding_model, input=part)
                    ordered = sorted(response.data, key=lambda item: item.index)
                    if len(ordered) != len(part):
                        raise ValueError("Embedding API returned {} vectors for {} inputs".format(len(ordered), len(part)))
                    vectors.extend([list(item.embedding) for item in ordered])
                    last_error = None
                    break
                except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
                        openai.InternalServerError) as e:
                    last_error = e
                    wait = min(2 ** attempt, 30)
                    logger.warning("Embedding request failed (%s); retrying in %ss", type(e).__name__, wait)
                    time.sleep(wait if os.environ.get("EMBEDDING_RETRY_SLEEP", "1") != "0" else 0)
                except Exception as e:
                    raise RuntimeError(openai_config.safe_error(e, self._api_key)) from None
            if last_error is not None:
                raise RuntimeError(openai_config.safe_error(last_error, self._api_key)) from None
        return vectors

    def generate_document_id(self, file_path: Path, metadata: Dict[str, Any]) -> str:
        """
        Generate stable document ID based on file path and chunk position
        This allows for document updates without changing IDs
        """
        mission = str(metadata.get('mission') or self.extract_mission_from_path(file_path))
        source = str(metadata.get('source') or file_path.stem)
        chunk_index = int(metadata.get('chunk_index', 0))
        # Format: mission_source_chunk_0001
        return "{}_{}_chunk_{:04d}".format(mission, source, chunk_index)
    
    def process_text_file(self, file_path: Path) -> List[Tuple[str, Dict[str, Any]]]:
        """
        Process plain text files with enhanced metadata extraction
        
        Args:
            file_path: Path to text file
            
        Returns:
            List of (text, metadata) tuples
        """
        try:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                content = f.read()
            
            if not content.strip():
                return []
            
            # Enhanced metadata extraction
            metadata = {
                'source': file_path.stem,
                'file_path': str(file_path),
                'file_type': 'text',
                'content_type': 'full_text',
                'mission': self.extract_mission_from_path(file_path),
                'data_type': self.extract_data_type_from_path(file_path),
                'document_category': self.extract_document_category_from_filename(file_path.name),
                'file_size': len(content),
                'processed_timestamp': datetime.now().isoformat()
            }
            
            return self.chunk_text(content, metadata)
            
        except Exception as e:
            logger.error(f"Error processing text file {file_path}: {e}")
            return []
    
    def extract_mission_from_path(self, file_path: Path) -> str:
        """Extract mission name from file path"""
        path_str = str(file_path).lower()
        if 'apollo11' in path_str or 'apollo_11' in path_str:
            return 'apollo_11'
        elif 'apollo13' in path_str or 'apollo_13' in path_str:
            return 'apollo_13'
        elif 'challenger' in path_str:
            return 'challenger'
        else:
            return 'unknown'
    
    def extract_data_type_from_path(self, file_path: Path) -> str:
        """Extract data type from file path"""
        path_str = str(file_path).lower()
        if 'transcript' in path_str:
            return 'transcript'
        elif 'textract' in path_str:
            return 'textract_extracted'
        elif 'audio' in path_str:
            return 'audio_transcript'
        elif 'flight_plan' in path_str:
            return 'flight_plan'
        else:
            return 'document'
    
    def extract_document_category_from_filename(self, filename: str) -> str:
        """Extract document category from filename for better organization"""
        filename_lower = filename.lower()
        
        # Apollo transcript types
        if 'pao' in filename_lower:
            return 'public_affairs_officer'
        elif 'cm' in filename_lower:
            return 'command_module'
        elif 'tec' in filename_lower:
            return 'technical'
        elif 'flight_plan' in filename_lower:
            return 'flight_plan'
        
        # Challenger audio segments
        elif 'mission_audio' in filename_lower:
            return 'mission_audio'
        
        # NASA archive documents
        elif 'ntrs' in filename_lower:
            return 'nasa_archive'
        elif '19900066485' in filename_lower:
            return 'technical_report'
        elif '19710015566' in filename_lower:
            return 'mission_report'
        
        # General categories
        elif 'full_text' in filename_lower:
            return 'complete_document'
        else:
            return 'general_document'
    
    def scan_text_files_only(self, base_path: str) -> List[Path]:
        """
        Scan data directories for text files only (avoiding JSON duplicates)
        
        Args:
            base_path: Base directory path
            
        Returns:
            List of text file paths to process
        """
        base_path = Path(base_path)
        files_to_process = []
        
        # Convenience: allow --data-path . when the data sits in ./data_text
        if not any((base_path / d).exists() for d in ('apollo11', 'apollo13', 'challenger')) \
                and (base_path / 'data_text').exists():
            base_path = base_path / 'data_text'

        # Define directories to scan
        data_dirs = [
            'apollo11',
            'apollo13',
            'challenger'
        ]
        
        for data_dir in data_dirs:
            dir_path = base_path / data_dir
            if dir_path.exists():
                logger.info(f"Scanning directory: {dir_path}")
                
                # Find only text files
                text_files = sorted(dir_path.glob('**/*.txt'))
                files_to_process.extend(text_files)
                logger.info(f"Found {len(text_files)} text files in {data_dir}")
        
        # Filter out unwanted files
        filtered_files = []
        for file_path in files_to_process:
            # Skip system files and summaries
            if (file_path.name.startswith('.') or 
                'summary' in file_path.name.lower() or
                file_path.suffix.lower() != '.txt'):
                continue
            filtered_files.append(file_path)
        
        logger.info(f"Total text files to process: {len(filtered_files)}")
        
        # Log file breakdown by mission
        mission_counts = {}
        for file_path in filtered_files:
            mission = self.extract_mission_from_path(file_path)
            mission_counts[mission] = mission_counts.get(mission, 0) + 1
        
        logger.info("Files by mission:")
        for mission, count in mission_counts.items():
            logger.info(f"  {mission}: {count} files")
        
        return filtered_files
    
    @staticmethod
    def _clean_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
        """ChromaDB metadata values must be str/int/float/bool (no None, lists or dicts)."""
        cleaned = {}
        for key, value in metadata.items():
            if value is None:
                continue
            cleaned[key] = value if isinstance(value, (str, int, float, bool)) else str(value)
        return cleaned

    def add_documents_to_collection(self, documents: List[Tuple[str, Dict[str, Any]]], 
                                   file_path: Path, batch_size: int = 50, 
                                   update_mode: str = 'skip') -> Dict[str, int]:
        """
        Add documents to ChromaDB collection in batches with update handling
        
        Args:
            documents: List of (text, metadata) tuples
            file_path: Path to the source file
            batch_size: Number of documents to process in each batch
            update_mode: How to handle existing documents:
                        'skip' - skip existing documents
                        'update' - update existing documents
                        'replace' - delete all existing documents from file and re-add
            
        Returns:
            Dictionary with counts of added, updated, and skipped documents
        """
        if not documents:
            return {'added': 0, 'updated': 0, 'skipped': 0, 'errors': 0}
        if update_mode not in ('skip', 'update', 'replace'):
            raise ValueError("update_mode must be 'skip', 'update' or 'replace'")
        
        stats = {'added': 0, 'updated': 0, 'skipped': 0, 'errors': 0}
        batch_size = max(1, int(batch_size))
        
        # 'replace': delete every existing document of this file first, then re-add everything
        if update_mode == 'replace':
            old_ids = self.get_file_documents(file_path)
            if old_ids:
                self.collection.delete(ids=old_ids)
                logger.info(f"Replace mode: deleted {len(old_ids)} existing documents for {file_path.name}")
        
        # Process documents in batches
        for offset in range(0, len(documents), batch_size):
            batch = documents[offset:offset + batch_size]
            
            # Generate document IDs (a duplicate ID inside one batch would be rejected by ChromaDB)
            ids, texts, metadatas, seen = [], [], [], set()
            for text, metadata in batch:
                doc_id = self.generate_document_id(file_path, metadata)
                if doc_id in seen:
                    continue
                seen.add(doc_id)
                ids.append(doc_id)
                texts.append(text)
                metadatas.append(self._clean_metadata(metadata))
            
            # Check which documents already exist (not needed after a 'replace' delete)
            existing = set() if update_mode == 'replace' else self._existing_ids(ids)
            
            to_add, to_update = [], []
            for i, doc_id in enumerate(ids):
                if doc_id in existing:
                    if update_mode == 'update':
                        to_update.append(i)
                    else:  # skip
                        stats['skipped'] += 1
                else:
                    to_add.append(i)
            
            # Get embeddings (one batched API call) and add / update in the collection
            for indexes, action in ((to_add, 'add'), (to_update, 'update')):
                if not indexes:
                    continue
                try:
                    embeddings = self.get_embeddings([texts[i] for i in indexes])
                    kwargs = dict(
                        ids=[ids[i] for i in indexes],
                        documents=[texts[i] for i in indexes],
                        metadatas=[metadatas[i] for i in indexes],
                        embeddings=embeddings,
                    )
                    if action == 'add':
                        self.collection.add(**kwargs)
                        stats['added'] += len(indexes)
                    else:
                        self.collection.update(**kwargs)
                        stats['updated'] += len(indexes)
                except Exception as e:
                    stats['errors'] += len(indexes)
                    logger.error(f"Error trying to {action} {len(indexes)} documents from {file_path.name}: "
                                 f"{openai_config.safe_error(e, self._api_key)}")
        
        return stats
    
    def process_all_text_data(self, base_path: str, update_mode: str = 'skip') -> Dict[str, int]:
        """
        Process all text files and add to ChromaDB
        
        Args:
            base_path: Base directory containing data folders
            update_mode: How to handle existing documents:
                        'skip' - skip existing documents (default)
                        'update' - update existing documents
                        'replace' - delete all existing documents from file and re-add
            
        Returns:
            Statistics about processed files
        """
        stats = {
            'files_processed': 0,
            'documents_added': 0,
            'documents_updated': 0,
            'documents_skipped': 0,
            'errors': 0,
            'total_chunks': 0,
            'missions': {}
        }
        
        # Get files to process
        files = self.scan_text_files_only(base_path)
        if not files:
            logger.warning(f"No text files found under {base_path}")
            return stats
        
        # Loop through each file
        for index, file_path in enumerate(files, start=1):
            mission = self.extract_mission_from_path(file_path)
            mission_stats = stats['missions'].setdefault(
                mission, {'files': 0, 'chunks': 0, 'added': 0, 'updated': 0, 'skipped': 0}
            )
            try:
                logger.info(f"[{index}/{len(files)}] Processing {file_path.name} ({mission})")
                
                # Process file and add to collection
                documents = self.process_text_file(file_path)
                result = self.add_documents_to_collection(
                    documents, file_path, update_mode=update_mode
                )
                
                # Update statistics
                stats['files_processed'] += 1
                stats['total_chunks'] += len(documents)
                stats['documents_added'] += result['added']
                stats['documents_updated'] += result['updated']
                stats['documents_skipped'] += result['skipped']
                stats['errors'] += result.get('errors', 0)
                mission_stats['files'] += 1
                mission_stats['chunks'] += len(documents)
                mission_stats['added'] += result['added']
                mission_stats['updated'] += result['updated']
                mission_stats['skipped'] += result['skipped']
            except Exception as e:
                # Handle errors gracefully: log and continue with the next file
                stats['errors'] += 1
                logger.error(f"Failed to process {file_path}: {openai_config.safe_error(e, self._api_key)}")
        
        return stats
    
    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the ChromaDB collection"""
        try:
            return {
                'collection_name': self.collection_name,
                'document_count': self.collection.count(),
                'metadata': self.collection.metadata,
                'embedding_model': self.embedding_model,
                'persist_directory': self.chroma_persist_directory,
            }
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            return {'collection_name': self.collection_name, 'error': str(e)}
    
    def query_collection(self, query_text: str, n_results: int = 5) -> Dict[str, Any]:
        """
        Query the collection for testing
        
        Args:
            query_text: Query text
            n_results: Number of results to return
            
        Returns:
            Query results
        """
        try:
            count = self.collection.count()
            if count == 0:
                return {'documents': [[]], 'metadatas': [[]], 'distances': [[]], 'ids': [[]]}
            embedding = self.get_embedding(query_text)
            return self.collection.query(
                query_embeddings=[embedding],
                n_results=max(1, min(n_results, count)),
                include=['documents', 'metadatas', 'distances'],
            )
        except Exception as e:
            logger.error(f"Error querying collection: {openai_config.safe_error(e, self._api_key)}")
            return {}
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get detailed statistics about the collection"""
        try:
            # Get all documents to analyze
            all_docs = self.collection.get(include=['metadatas'])
            
            if not all_docs['metadatas']:
                return {'error': 'No documents in collection'}
            
            stats = {
                'total_documents': len(all_docs['metadatas']),
                'missions': {},
                'data_types': {},
                'document_categories': {},
                'file_types': {}
            }
            
            # Analyze metadata
            for metadata in all_docs['metadatas']:
                mission = metadata.get('mission', 'unknown')
                data_type = metadata.get('data_type', 'unknown')
                doc_category = metadata.get('document_category', 'unknown')
                file_type = metadata.get('file_type', 'unknown')
                
                # Count by mission
                stats['missions'][mission] = stats['missions'].get(mission, 0) + 1
                
                # Count by data type
                stats['data_types'][data_type] = stats['data_types'].get(data_type, 0) + 1
                
                # Count by document category
                stats['document_categories'][doc_category] = stats['document_categories'].get(doc_category, 0) + 1
                
                # Count by file type
                stats['file_types'][file_type] = stats['file_types'].get(file_type, 0) + 1
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {'error': str(e)}

def build_arg_parser() -> argparse.ArgumentParser:
    """Command line interface (underscore spellings such as --chunk_size are accepted too)."""
    parser = argparse.ArgumentParser(description='ChromaDB Embedding Pipeline for NASA Data')
    parser.add_argument('--data-path', '--data_path', default='.',
                        help='Path to data directories (apollo11/, apollo13/, challenger/ or a folder containing data_text/)')
    parser.add_argument('--openai-key', '--openai_key', default=None,
                        help='OpenAI API key (optional: defaults to the OPENAI_API_KEY environment variable)')
    parser.add_argument('--chroma-dir', '--chroma_dir', default='./chroma_db_openai', help='ChromaDB persist directory')
    parser.add_argument('--collection-name', '--collection_name', default='nasa_space_missions_text', help='Collection name')
    parser.add_argument('--embedding-model', '--embedding_model', default='text-embedding-3-small', help='OpenAI embedding model')
    parser.add_argument('--chunk-size', '--chunk_size', type=int, default=500, help='Text chunk size (characters)')
    parser.add_argument('--chunk-overlap', '--chunk_overlap', type=int, default=100, help='Chunk overlap size (characters)')
    parser.add_argument('--batch-size', '--batch_size', type=int, default=50, help='Batch size for processing')
    parser.add_argument('--update-mode', '--update_mode', choices=['skip', 'update', 'replace'], default='skip',
                       help='How to handle existing documents: skip, update, or replace')
    parser.add_argument('--test-query', '--test_query', help='Test query after processing')
    parser.add_argument('--stats-only', '--stats_only', action='store_true', help='Only show collection statistics')
    parser.add_argument('--delete-source', '--delete_source', help='Delete all documents from a specific source pattern')
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Main function"""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    
    api_key = openai_config.resolve_api_key(args.openai_key)
    needs_key = not (args.stats_only or args.delete_source)
    if needs_key and not api_key:
        parser.error("an OpenAI API key is required: set OPENAI_API_KEY or pass --openai-key")
    
    # Initialize pipeline
    logger.info("Initializing ChromaDB Embedding Pipeline...")
    try:
        pipeline = ChromaEmbeddingPipelineTextOnly(
            openai_api_key=api_key,
            chroma_persist_directory=args.chroma_dir,
            collection_name=args.collection_name,
            embedding_model=args.embedding_model,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap
        )
    except ValueError as e:
        parser.error(str(e))
    
    # Handle delete source operation
    if args.delete_source:
        deleted_count = pipeline.delete_documents_by_source(args.delete_source)
        logger.info(f"Deleted {deleted_count} documents matching source pattern: {args.delete_source}")
        return 0
    
    # If stats only, show collection statistics and exit
    if args.stats_only:
        logger.info("Collection Statistics:")
        stats = pipeline.get_collection_stats()
        for key, value in stats.items():
            logger.info(f"{key}: {value}")
        return 0
    
    # Process all data
    logger.info(f"Starting text data processing with update mode: {args.update_mode}")
    start_time = time.time()
    
    stats = pipeline.process_all_text_data(args.data_path, update_mode=args.update_mode)
    
    end_time = time.time()
    processing_time = end_time - start_time
    
    # Print results
    logger.info("=" * 60)
    logger.info("PROCESSING COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Files processed: {stats['files_processed']}")
    logger.info(f"Total chunks created: {stats['total_chunks']}")
    logger.info(f"Documents added to collection: {stats['documents_added']}")
    logger.info(f"Documents updated in collection: {stats['documents_updated']}")
    logger.info(f"Documents skipped (already exist): {stats['documents_skipped']}")
    logger.info(f"Errors: {stats['errors']}")
    logger.info(f"Processing time: {processing_time:.2f} seconds")
    
    # Mission breakdown
    logger.info("\nMission breakdown:")
    for mission, mission_stats in stats['missions'].items():
        logger.info(f"  {mission}: {mission_stats['files']} files, {mission_stats['chunks']} chunks")
        logger.info(f"    Added: {mission_stats['added']}, Updated: {mission_stats['updated']}, Skipped: {mission_stats['skipped']}")
    
    # Collection info
    collection_info = pipeline.get_collection_info()
    logger.info(f"\nCollection: {collection_info.get('collection_name', 'N/A')}")
    logger.info(f"Total documents in collection: {collection_info.get('document_count', 'N/A')}")
    
    # Test query if provided
    if args.test_query:
        logger.info(f"\nTesting query: '{args.test_query}'")
        results = pipeline.query_collection(args.test_query)
        if results and 'documents' in results:
            logger.info(f"Found {len(results['documents'][0])} results:")
            for i, doc in enumerate(results['documents'][0][:3]):  # Show top 3
                logger.info(f"Result {i+1}: {doc[:200]}...")
    
    logger.info("Pipeline completed successfully!")
    return 0 if stats['errors'] == 0 else 1

if __name__ == "__main__":
    raise SystemExit(main())
