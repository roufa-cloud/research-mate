import numpy as np
from sentence_transformers import SentenceTransformer
from src.utils.logger import log
from config.settings import settings


class EmbeddingGenerator:
    """ Generate embeddings for text using SentenceTransformers """
    
    def __init__(self, model_name=None, device=None):
        """ initialize embedding generator """
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.device = device or settings.EMBEDDING_DEVICE
        self.dimension = settings.EMBEDDING_DIMENSION
        log.info(f"Loading embedding model: {self.model_name}")
        
        try:
            self.model = SentenceTransformer(self.model_name, device=self.device)
            test_embedding = self.model.encode("test")
            actual_dim = len(test_embedding)
            
            if actual_dim != self.dimension:
                log.warning(
                    f"Expected dimension {self.dimension}, got {actual_dim}. "
                    f"Updating to actual dimension.")
                self.dimension = actual_dim
            
            log.success(
                f"Embedding model loaded successfully. "
                f"Dimension: {self.dimension}, Device: {self.device}")
            
        except Exception as e:
            log.error(f"Failed to load embedding model: {self.model_name}", exception=e)
            raise
    

    def encode_text(self, text, normalize=True):
        """ Encode input text into embedding vector """
        try:
            embedding = self.model.encode(
                text,
                normalize_embeddings=normalize,
                show_progress_bar=False)
            return embedding
            
        except Exception as e:
            log.error(f"Failed to encode text: {text[:50]}...", exception=e)
            raise
    

    def encode_batch(self, texts, batch_size=32, normalize=True, show_progress=False):
        """ Encode multiple texts into an embeddings array with options for batching,
            normalization and progress tracking """
        try:
            if not texts:
                log.warning("Empty text list provided for encoding")
                return np.array([])
            
            log.info(f"Encoding {len(texts)} texts in batches of {batch_size}")
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=normalize,
                show_progress_bar=show_progress,
                convert_to_numpy=True)
            
            log.success(f"Encoded {len(texts)} texts successfully")
            return embeddings
            
        except Exception as e:
            log.error(f"Failed to encode batch of {len(texts)} texts", exception=e)
            raise
    

    def get_dimension(self):
        """ Get embedding dimension """
        return self.dimension
    

    def get_model_name(self):
        """ Get model name """
        return self.model_name
    
    
    def compute_similarity(self, embedding1, embedding2):
        """ Compute cosine similarity score (0-1) between two embeddings """
        try:
            norm1 = np.linalg.norm(embedding1)
            norm2 = np.linalg.norm(embedding2)
            if norm1 == 0 or norm2 == 0:
                return 0.0

            similarity = np.dot(embedding1, embedding2)/(norm1*norm2)
            similarity = np.clip(similarity, 0.0, 1.0)
            return float(similarity)
            
        except Exception as e:
            log.error("Failed to compute similarity", exception=e)
            return 0.0