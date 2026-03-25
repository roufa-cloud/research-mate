from src.retrieval.embeddings import EmbeddingGenerator
from src.retrieval.vector_store import VectorStore
from src.document_processing.metadata_db import MetadataDatabase
from src.utils.logger import log
from config.settings import settings


class DocumentRetriever:
    """ Retrieve relevant document chunks using vector similarity """
    
    def __init__(self, embedding_generator: EmbeddingGenerator = None,
                 vector_store: VectorStore = None, metadata_db: MetadataDatabase = None):
        """ initialize document retriever """
        self.embedder = embedding_generator or EmbeddingGenerator()
        self.vector_store = vector_store or VectorStore(
            dimension=self.embedder.get_dimension())
        self.metadata_db = metadata_db or MetadataDatabase()
        log.info("DocumentRetriever initialized")
    

    def index_document_chunks(self, chunks, show_progress=False):
        """ Index document chunks for retrieval """
        try:
            if not chunks:
                log.warning("No chunks to index")
                return True
            
            log.info(f"Indexing {len(chunks)} chunks...")
            texts = [chunk['text'] for chunk in chunks]
            embeddings = self.embedder.encode_batch(
                texts,
                show_progress=show_progress)
            
            metadata_list = [{
                'chunk_id': chunk['chunk_id'],
                'doc_id': chunk['doc_id'],
                'chunk_index': chunk.get('chunk_index', 0)}
                for chunk in chunks]
            
            self.vector_store.add_vectors(embeddings, metadata_list)
            self.vector_store.save()
            log.success(f"Successfully indexed {len(chunks)} chunks")
            return True
            
        except Exception as e:
            log.error("Failed to index chunks", exception=e)
            raise


    def retrieve(self, query, k=None, threshold=None, doc_id_filter=None):
        """ retrieve relevant chunks for a query based on similary, it receives optional 
            k-limit, threshold, and document filtering """
        try:
            k = k or settings.TOP_K_RESULTS
            threshold = threshold or settings.SIMILARITY_THRESHOLD
            log.info(f"Retrieving chunks for query: '{query[:50]}...'")
            query_embedding = self.embedder.encode_text(query)
            
            # search vector store
            results = self.vector_store.search(
                query_embedding,
                k=k*2 if doc_id_filter else k, 
                threshold=threshold)
            
            if not results:
                log.warning("No results found for query")
                return []
            
            log.info(f"Vector store returned {len(results)} results")
            enriched_results = []
            
            for metadata, similarity in results:
                chunk_id = metadata['chunk_id']
                doc_id = metadata['doc_id']
                if doc_id_filter:
                    if isinstance(doc_id_filter, list):
                        if doc_id not in doc_id_filter:
                            continue
                    else:
                        if doc_id != doc_id_filter:
                            continue
                
                chunk_data = self.metadata_db.get_chunk(chunk_id)
                if not chunk_data:
                    log.warning(f"Chunk data not found for {chunk_id}, skipping")
                    continue
                
                doc_info = self.metadata_db.get_document(doc_id)
                if not doc_info:
                    log.warning(f"Document info not found for {doc_id}, skipping")
                    continue
                
                enriched_results.append({
                    'chunk_id': chunk_id,
                    'doc_id': doc_id,
                    'chunk_index': metadata['chunk_index'],
                    'similarity': similarity,
                    'doc_title': doc_info['title'],
                    'doc_author': doc_info.get('author', 'Unknown'),
                    'text': chunk_data['text']})
                
                if len(enriched_results) >= k:
                    break
            log.info(f"Retrieved {len(enriched_results)} relevant chunks")
            return enriched_results
            
        except Exception as e:
            log.error("Failed to retrieve chunks", exception=e)
            raise


    def retrieve_by_document(self, query, doc_ids, k_per_doc=3):
        """ Retrieve and group relevant chunks by document ID and
            limiting results per document   """
        try:
            results_by_doc = {}
            for doc_id in doc_ids:
                results = self.retrieve(
                    query=query,
                    k=k_per_doc,
                    doc_id_filter=doc_id
                )
                results_by_doc[doc_id] = results
            return results_by_doc
        except Exception as e:
            log.error("Failed to retrieve by document", exception=e)
            raise
    

    def get_stats(self):
        """ get retriever statistics """
        return {
            'total_vectors': self.vector_store.get_vector_count(),
            'total_documents': self.metadata_db.get_document_count(),
            'embedding_model': self.embedder.get_model_name(),
            'embedding_dimension': self.embedder.get_dimension(),
        }