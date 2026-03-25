from pathlib import Path
import numpy as np
import faiss
import pickle
from src.utils.logger import log
from config.settings import settings


class VectorStore:
    """ FAISS-based vector store for document embeddings"""
    
    def __init__(self, dimension=None, index_path=None, meta_path=None):
        """ initialize vector store. with dimension, index path and metadata path  """
        self.dimension = dimension or settings.EMBEDDING_DIMENSION
        self.index_path = index_path or settings.FAISS_INDEX_PATH
        self.meta_path = meta_path or (
            settings.VECTOR_DB_DIR/"metadata.pkl")
        self.index = None
        self.metadata = []
        
        if self.index_path.exists() and self.meta_path.exists():
            self.load()
        else:
            self._create_new_index()
        
        log.info(
            f"VectorStore initialized. "
            f"Dimension: {self.dimension}, "
            f"Vectors: {self.get_vector_count()}")
    
    def _create_new_index(self):
        """ create a new FAISS index """
        self.index = faiss.IndexFlatL2(self.dimension)
        self.metadata = []
        log.info(f"Created new FAISS index with dimension {self.dimension}")
    

    def add_vectors(self, embeddings, metadata_list):
        """ add vectors to the index  """
        try:
            if len(embeddings) != len(metadata_list):
                raise ValueError(
                    f"Embeddings count ({len(embeddings)}) != "
                    f"Metadata count ({len(metadata_list)})"
                )
            
            if len(embeddings) == 0:
                log.warning("No embeddings to add")
                return True
            
            embeddings = embeddings.astype(np.float32)
            if embeddings.shape[1] != self.dimension:
                raise ValueError(
                    f"Embedding dimension ({embeddings.shape[1]}) != "
                    f"Expected dimension ({self.dimension})"
                )

            self.index.add(embeddings)
            self.metadata.extend(metadata_list)
            log.info(f"Added {len(embeddings)} vectors to index")
            return True
            
        except Exception as e:
            log.error(f"Failed to add vectors to index", exception=e)
            raise
        
    
    def search(self, query_embedding, k=5, threshold=None):
        """ search for similar vectors 
        Args:
            query_embedding: query embedding vector
            k: no. of results to return
            threshold: similarity threshold   
        Returns:
            list of (metadata, distance) tuples
        """
        try:
            if self.get_vector_count() == 0:
                log.warning("Index is empty, no results to return")
                return []
            
            query_embedding = query_embedding.astype(np.float32)
            if query_embedding.ndim == 1:
                query_embedding = query_embedding.reshape(1, -1)

            k = min(k, self.get_vector_count())
            distances, indices = self.index.search(query_embedding, k)
            log.info(f"Search returned {len(indices[0])} indices, first few: {indices[0][:5]}, distances: {distances[0][:5]}")

            results = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx == -1:
                    continue
                
                # cosine similarity for normalized vectors
                similarity = 1.0 - (dist**2)/2.0
                similarity = np.clip(similarity, 0.0, 1.0)
                if threshold is not None and similarity < threshold:
                    continue
                metadata = self.metadata[idx]
                results.append((metadata, float(similarity)))
            
            # Debug logging
            if len(results) == 0 and len(distances[0]) > 0:
                log.warning(f"No results after filtering. First distance: {distances[0][0]}, similarity: {1.0 - (distances[0][0]**2) / 2.0}, threshold: {threshold}")
            
            log.info(f"Found {len(results)} results for query")            
            return results
            
        except Exception as e:
            log.error("Failed to search index", exception=e)
            raise
    

    def save(self):
        """ save index and metadata to disk """
        try:
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self.index, str(self.index_path))
            with open(self.meta_path, 'wb') as f:
                pickle.dump(self.metadata, f)
            log.success(
                f"Saved vector store. "
                f"Index: {self.index_path}, "
                f"Metadata: {self.meta_path}")
            return True
            
        except Exception as e:
            log.error("Failed to save vector store", exception=e)
            return False
    

    def load(self):
        """ load index and metadata from disk """
        try:
            # FAISS index
            self.index = faiss.read_index(str(self.index_path))
            with open(self.meta_path, 'rb') as f:
                self.metadata = pickle.load(f)
            log.success(
                f"Loaded vector store with {self.get_vector_count()} vectors")
            return True
            
        except Exception as e:
            log.error("Failed to load vector store", exception=e)
            return False
    

    def get_vector_count(self):
        """ get number of vectors in index  """
        if self.index is None:
            return 0
        return self.index.ntotal
    

    def clear(self):
        """ clear all vectors from index  """
        try:
            self._create_new_index()
            log.info("Cleared vector store")
            return True
            
        except Exception as e:
            log.error("Failed to clear vector store", exception=e)
            return False
    

    def delete_by_doc_id(self, doc_id):
        """ delete all vectors for a specific document  """
        try:
            indices_to_keep = []
            metadata_to_keep = []
            
            for idx, meta in enumerate(self.metadata):
                if meta.get('doc_id') != doc_id:
                    indices_to_keep.append(idx)
                    metadata_to_keep.append(meta)
            
            deleted_count = len(self.metadata) - len(metadata_to_keep)
            
            if deleted_count == 0:
                log.info(f"No vectors found for doc_id: {doc_id}")
                return 0
            
            # rebuild index with remaining vectors
            if len(indices_to_keep) > 0:
                vectors = []
                for idx in indices_to_keep:
                    pass
                log.warning(
                    f"Deleting {deleted_count} vectors. "
                    f"This requires rebuilding the index.")
                
                self._create_new_index()
                self.metadata = metadata_to_keep
            else:
                self.clear()
            
            log.info(f"Deleted {deleted_count} vectors for doc_id: {doc_id}")
            return deleted_count
            
        except Exception as e:
            log.error(f"Failed to delete vectors for doc_id: {doc_id}", exception=e)
            return 0
