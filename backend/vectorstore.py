# calling logger function from logger.py to setup logging for text_processing.py
from logger import get_logger

# importing necessary modules
import os
import time
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from pathlib import Path
import uuid
import numpy as np
from typing import List,  Dict, Tuple, Optional
from langchain_core.documents import Document

# Qdrant imports
from qdrant_client import QdrantClient, models

from qdrant_client.http.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    MatchAny,
)

from pathlib import Path
from langchain_core.documents import Document
# Dense sentence embeddings
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
import torch

# Setup logging
logger = get_logger("vector", "vector.log")


# ============ Configuration ============
@dataclass
class QdrantRAGConfig:
    """Configuration for Qdrant-based RAG system"""
    
    # Qdrant settings
    COLLECTION_NAME: str = "machine_manuals"
    # Dense embedding model settings
    EMBED_MODEL_ID: str = "BAAI/bge-small-en-v1.5"
    MAX_PASSAGE_LENGTH: int = 512
    
    # Vector dimensions
    DENSE_VECTOR_SIZE: int = 384

 
    # Batch settings
    BATCH_SIZE: int = 32

    # HNSW index parameters
    HNSW_M: int = 16
    HNSW_EF_CONSTRUCT: int = 100
    
    # Payload index settings
    CREATE_PAYLOAD_INDEXES: bool = True

    # Dynamic dense-retrieval sizing
    RETRIEVAL_RATIO: float = 0.25
    RETRIEVAL_FLOOR_RATIO: float = 0.15
    RETRIEVAL_CEILING_RATIO: float = 0.80
    RETRIEVAL_ABS_MIN_K: int = 10
    RETRIEVAL_ABS_MAX_K: int = 300

    def get_dynamic_retrieval_k(self, filtered_size: int) -> int:
        """Calculate the number of dense-search candidates from filtered size."""
        if filtered_size <= 0:
            return 0

        desired_k = int(filtered_size * self.RETRIEVAL_RATIO)
        floor_k = min(filtered_size, max(1, int(filtered_size * self.RETRIEVAL_FLOOR_RATIO)))
        ceiling_k = min(
            filtered_size,
            self.RETRIEVAL_ABS_MAX_K,
            max(1, int(filtered_size * self.RETRIEVAL_CEILING_RATIO)),
        )
        return max(floor_k, min(desired_k, ceiling_k))



# ============ BGE-M3 Embedding Manager ============
class DenseEmbeddingManager:
    """
    Loads BAAI/bge-small-en-v1.5 and creates dense sentence embeddings only.
    The model returns normalized 384-dimensional vectors.
    """

    def __init__(self, config: QdrantRAGConfig):
        self.config = config
        self.model = None
        self._load_model()

    def _load_model(self):
        logger.info("Loading dense embedding model: %s", self.config.EMBED_MODEL_ID)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Embedding model is using device: %s", device)

        start = time.time()
        self.model = SentenceTransformer(
            self.config.EMBED_MODEL_ID,
            device=device,
        )
        self.model.max_seq_length = self.config.MAX_PASSAGE_LENGTH

        logger.info(
            "Dense embedding model loaded in %.2f seconds",
            time.time() - start,
        )

    def encode(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode a batch of texts into normalized dense vectors."""
        if not texts:
            return np.empty((0, self.config.DENSE_VECTOR_SIZE), dtype=np.float32)

        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.ndim != 2 or vectors.shape[1] != self.config.DENSE_VECTOR_SIZE:
            raise ValueError(
                f"Expected embeddings with shape (n, {self.config.DENSE_VECTOR_SIZE}), "
                f"received {vectors.shape}"
            )

        return vectors

    def encode_single(self, text: str) -> np.ndarray:
        """Encode one query into a normalized dense vector."""
        return self.encode([text], batch_size=1)[0]


# ============ Qdrant Store Manager ============
class QdrantStoreManager:
    """
    Manages a Qdrant vector store containing dense vectors only.
    """
    
    def __init__(self, config: QdrantRAGConfig):
        self.config = config
        self.client = None
        self._connect()
    
    def _connect(self):
        """Establish connection to Qdrant"""
       
        logger.info("Connecting to Qdrant via REST API - Server mode")
        qdrant_host = os.getenv("QDRANT_HOST")
        qdrant_port = int(os.getenv("QDRANT_PORT"))
        logger.info(f"Connecting to Qdrant via REST at: "
                           f"{qdrant_host}:{qdrant_port}")
        self.client = QdrantClient(
                    host=qdrant_host,
                    port=qdrant_port
                )
        
        logger.info("Connected to Qdrant successfully")
    
    def collection_exists(self) -> bool:
        """Check if collection exists"""
        try:
            collections = self.client.get_collections().collections
            return any(c.name == self.config.COLLECTION_NAME for c in collections)
        except Exception as e:
            logger.error(f"Error checking collection: {e}")
            return False
    
    def create_collection(self, recreate: bool):
        """
        Create collection with dense vector support only.
        
        Args:
            recreate: If True, delete existing collection and create new one
        """
        if recreate and self.collection_exists():
            logger.warning(f"Deleting existing collection: {self.config.COLLECTION_NAME}")
            self.client.delete_collection(self.config.COLLECTION_NAME)
        
        if self.collection_exists():
            logger.info(f"Collection {self.config.COLLECTION_NAME} already exists")
            return
        
        logger.info(f"Creating collection: {self.config.COLLECTION_NAME}")
        
        self.client.create_collection(
            collection_name=self.config.COLLECTION_NAME,
            
            vectors_config={
                "dense": VectorParams(
                    size=self.config.DENSE_VECTOR_SIZE,
                    distance=Distance.COSINE,
                    hnsw_config=models.HnswConfigDiff(
                        m=self.config.HNSW_M,
                        ef_construct=self.config.HNSW_EF_CONSTRUCT
                    )
                )
            },
            

            
            optimizers_config=models.OptimizersConfigDiff(
                indexing_threshold=20000,
            )
        )
        
        if self.config.CREATE_PAYLOAD_INDEXES:
            self._create_payload_indexes()
        
        logger.info(f"Collection {self.config.COLLECTION_NAME} created successfully")
    
    def _create_payload_indexes(self):
        """Create payload indexes for efficient filtering"""
        
        self.client.create_payload_index(
            collection_name=self.config.COLLECTION_NAME,
            field_name="machine",
            field_schema=models.PayloadSchemaType.KEYWORD
        )
        
      
        self.client.create_payload_index(
            collection_name=self.config.COLLECTION_NAME,
            field_name="access_control",
            field_schema=models.PayloadSchemaType.KEYWORD
        )
       
        
        logger.info("Payload indexes created")
    
    def upsert_points(
        self,
        points: List[PointStruct],
        batch_size: int = 100
    ):
        """
        Upsert points in batches.
        
        Args:
            points: List of PointStruct objects
            batch_size: Number of points per batch
        """
        total = len(points)
        
        for i in range(0, total, batch_size):
            batch = points[i:i + batch_size]
            
            self.client.upsert(
                collection_name=self.config.COLLECTION_NAME,
                points=batch,
                wait=True
            )
            
            logger.info(f"Upserted batch {i // batch_size + 1}: "
                       f"{min(i + batch_size, total)}/{total} points")
    
    def get_collection_info(self) -> Optional[Dict]:
        """Get collection statistics"""
        try:
            info = self.client.get_collection(self.config.COLLECTION_NAME)
            logger.info(f"Collection info: {info}")
            return None
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            return None


# ============ Dense Retriever with Qdrant ============
class QdrantRetriever:
    """
    Dense-only retriever using BAAI/bge-small-en-v1.5 and Qdrant.
    The class name is retained for compatibility with existing imports.
    """

    def __init__(
        self,
        store_manager: QdrantStoreManager,
        embedding_manager: DenseEmbeddingManager,
        config: QdrantRAGConfig,
    ):
        self.store = store_manager
        self.embeddings = embedding_manager
        self.config = config

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_machine: Optional[str] = None,
        filter_access_control: Optional[str] = None,
        use_hybrid: bool = False,
    ):
        """
        Perform dense vector search.

        `use_hybrid` is accepted but ignored for compatibility: this
        implementation always performs dense-only retrieval.
        """
        filter_conditions = self._build_filter(
            filter_machine,
            filter_access_control,
        )

        filtered_size = self.get_filtered_count(filter_conditions)
        retrieval_k = (
            min(top_k, filtered_size)
            if top_k is not None
            else self.config.get_dynamic_retrieval_k(filtered_size)
        )
        retrieval_k = max(1, retrieval_k)

        logger.info(
            "Dense search — filtered_size=%d retrieval_k=%d query=%r",
            filtered_size,
            retrieval_k,
            query,
        )

        dense_vec = self.embeddings.encode_single(query)
        documents = self._dense_search(
            dense_vec=dense_vec,
            top_k=retrieval_k,
            filter_conditions=filter_conditions,
        )

        logger.info("Dense search retrieved %d documents", len(documents))

        # Keep the original five-value return structure to reduce changes
        # required in code that consumes this retriever.
        return documents, filtered_size, retrieval_k, retrieval_k, retrieval_k

    def get_filtered_count(self, filter_conditions: Optional[Filter]) -> int:
        """Count points matching the metadata filter."""
        try:
            result = self.store.client.count(
                collection_name=self.config.COLLECTION_NAME,
                count_filter=filter_conditions,
                exact=False,
            )
            count = result.count
            logger.info("Filtered point count (approximate): %d", count)
            return count
        except Exception as exc:
            logger.warning("Could not get filtered count: %s", exc)
            info = self.store.client.get_collection(self.config.COLLECTION_NAME)
            return info.points_count or 0

    def _build_filter(
        self,
        machine: Optional[List[str]],
        access_control: Optional[str],
    ) -> Optional[Filter]:
        must_conditions = []

        if machine:
            if isinstance(machine, str):
                machine = [machine]

            machine_conditions = [
                FieldCondition(
                    key="machine",
                    match=MatchValue(value=value.lower()),
                )
                for value in machine
            ]
            must_conditions.append(Filter(should=machine_conditions))

        if access_control:
            must_conditions.append(
                FieldCondition(
                    key="access_control",
                    match=MatchValue(value=access_control.lower()),
                )
            )

        if must_conditions:
            logger.info("Constructed filter conditions: %s", must_conditions)
            return Filter(must=must_conditions)

        return None

    def _dense_search(
        self,
        dense_vec: np.ndarray,
        top_k: int,
        filter_conditions: Optional[Filter],
    ) -> List[Document]:
        """Perform dense-only nearest-neighbour search."""
        results = self.store.client.query_points(
            collection_name=self.config.COLLECTION_NAME,
            query=dense_vec.tolist(),
            using="dense",
            limit=top_k,
            query_filter=filter_conditions,
            with_payload=True,
            with_vectors=False,
        )

        # Do not silently bypass access-control or machine filters.
        if not results.points and filter_conditions is not None:
            logger.warning("No points matched the supplied filters.")
            return []

        logger.info("Qdrant dense search returned %d raw points", len(results.points))
        return self._results_to_documents(results.points)


   

  
    def _results_to_documents(self, results: List) -> List[Document]:
        """Convert Qdrant results to LangChain Documents, then deduplicate"""
        documents = []
        
        for point in results:
            payload = point.payload
            
            doc = Document(
                page_content=payload.get("content", ""),
                metadata={
                    "source": payload.get("source", ""),
                    "section": payload.get("section", ""),
                    "chunk_index": payload.get("chunk_index", 0),
                    "machine": payload.get("machine", ""),
                    'language': payload.get("language", ""),
                    'access_control': payload.get("access_control", ""),
                    "qdrant_score": point.score,
                    "qdrant_id": str(point.id),
                    
                    **payload.get("metadata", {})
                }
            )
            documents.append(doc)


        logger.info(f"Intial documents : {len(documents)}") 
       
        return documents
    
    def invoke(self, query: str) -> List[Document]:
        """LangChain-compatible interface"""
        return self.search(query)


# ============ Document Indexer ============
class QdrantDocumentIndexer:
    """
    Handles indexing documents into Qdrant with BGE-M3 embeddings.
    
    Process:
    1. Takes processed document chunks
    2. Generates dense embeddings using the configured sentence-transformer model
    3. Creates Qdrant points with all data
    4. Uploads to Qdrant in batches
    """
    
    def __init__(
        self,
        store_manager: QdrantStoreManager,
        embedding_manager: DenseEmbeddingManager,
        config: QdrantRAGConfig
    ):
        self.store = store_manager
        self.embeddings = embedding_manager
        self.config = config
    
    def index_documents(
        self,
        documents: List[Document],
        force_reindex: bool,
        batch_size: int = None,
        show_progress: bool = True,
        
    ) -> int:
        """
        Index documents into Qdrant.
        
        Args:
            documents: List of Document objects to index
            batch_size: Number of documents to process per batch
            show_progress: Whether to show progress
            force_reindex: Force re-indexing even if documents exist
        
        Returns:
            Number of documents indexed
        """
        try:
            collection_info = self.store.client.get_collection(
                collection_name=self.config.COLLECTION_NAME
            )
            existing_count = collection_info.points_count
            
            if existing_count > 0 and not force_reindex:
                logger.info(f"✅ Collection already has {existing_count} documents. Skipping indexing.")
                return existing_count
            elif existing_count > 0 and force_reindex:
                logger.warning(f"⚠️ Force re-indexing: Deleting {existing_count} existing documents...")
                self.store.client.delete_collection(collection_name=self.config.COLLECTION_NAME)
                self.store.create_collection(recreate=False)
                logger.info("Collection recreated, proceeding with indexing...")
                
        except Exception as e:
            logger.info(f"Collection doesn't exist or error checking: {e}. Proceeding with indexing...")
            self.store.create_collection(recreate=False)
        
        batch_size = batch_size or self.config.BATCH_SIZE
        total = len(documents)
        indexed = 0
        
        logger.info(f"🔄 Indexing {total} documents...")
        
        for i in range(0, total, batch_size):
            batch_docs = documents[i:i + batch_size]
            texts = [doc.page_content for doc in batch_docs]
            
            dense_embeddings = self.embeddings.encode(
                texts,
                batch_size=batch_size,
            )
            
            points = []
            for j, doc in enumerate(batch_docs):
                point_id = str(uuid.uuid4())
                dense_vec = dense_embeddings[j]
                
                
                payload = {
                    "content": doc.page_content,
                    "source": doc.metadata.get("file_name", ""),
                    "section": doc.metadata.get("section", ""),
                    "chunk_index": doc.metadata.get("chunk_id", i + j),
                    "machine": doc.metadata.get("machine_context", "").lower() ,
                    "language": doc.metadata.get("language", "").lower() ,
                    "access_control": doc.metadata.get("access_control", "").lower() ,
                    "table_id" : doc.metadata.get("table_id", ""),
                    "metadata": {
                        k: v for k, v in doc.metadata.items()
                        if k not in ["file_name", "section", "chunk_id", 
                                    "language", "access_control", "machine_context"]
                    }
                }
                
                point = PointStruct(
                    id=point_id,
                    vector={
                        "dense": dense_vec.tolist(),
                       
                    },
                    payload=payload
                )
                points.append(point)
            
            self.store.client.upsert(
                collection_name=self.config.COLLECTION_NAME,
                points=points,
                wait=True
            )
            
            indexed += len(points)
            
            if show_progress:
                logger.info(f"Indexed {indexed}/{total} documents")
        
        logger.info(f"✅ Indexing complete: {indexed} documents")
        return indexed


# ============ Integration with Your Existing RAG System ============
class QdrantRAGSystem:
    """
    Complete RAG system using Qdrant with dense-only sentence embeddings.
    """
    
    def __init__(self, config: QdrantRAGConfig = None):
        self.config = config or QdrantRAGConfig()
        self.embeddings = DenseEmbeddingManager(self.config)
        self.store = QdrantStoreManager(self.config)
        self.retriever = QdrantRetriever(
            self.store, self.embeddings, self.config
        )
        self.indexer = QdrantDocumentIndexer(
            self.store, self.embeddings, self.config
        )
        
        
        logger.info("Qdrant RAG System initialized")
    
    def initialize_collection(self, recreate):
        """Create or recreate the collection"""
        self.store.create_collection(recreate=recreate)
    
    def index_documents(self, documents: List[Document], force_reindex) -> int:
        """Index documents into Qdrant"""
        if not self.store.collection_exists():
            self.initialize_collection()
        return self.indexer.index_documents(documents, force_reindex=force_reindex)
    
    def get_stats(self) -> Dict:
        """Get collection statistics"""
        return self.store.get_collection_info()


 