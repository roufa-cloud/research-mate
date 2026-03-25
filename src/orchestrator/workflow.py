from pathlib import Path
from src.agents.query_router import QueryRouter
from src.agents.summary_agent import SummaryAgent
from src.agents.compare_agent import CompareAgent
from src.agents.synthesis_agent import SynthesisAgent
from src.agents.question_agent import QuestionAgent
from src.retrieval.retriever import DocumentRetriever
from src.retrieval.embeddings import EmbeddingGenerator
from src.retrieval.vector_store import VectorStore
from src.document_processing.processor import DocumentProcessor
from src.document_processing.metadata_db import MetadataDatabase
from src.utils.logger import log


class WorkflowOrchestrator:
    """ Orchestrate complete research workflows """
    
    def __init__(self, document_processor: DocumentProcessor=None,
                 retriever:DocumentRetriever=None, metadata_db:MetadataDatabase=None):
        """ Initialize workflow orchestrator with document_processor, retriever and metadata_db """
        self.doc_processor = document_processor or DocumentProcessor()
        self.metadata_db = metadata_db or MetadataDatabase()
        self.retriever = retriever or DocumentRetriever(metadata_db=self.metadata_db)
        self.router = QueryRouter()
        self.summary_agent = SummaryAgent()
        self.compare_agent = CompareAgent()
        self.synthesis_agent = SynthesisAgent()
        self.question_agent = QuestionAgent()
        log.info("WorkflowOrchestrator initialized")
    
    def process_and_index_documents(self, file_paths, show_progress=False):
        """ indexes documents from file_path for retrieval and 
            returns a dict of results """
        try:
            log.info(f"Processing {len(file_paths)} documents...")
            processed_docs = self.doc_processor.process_multiple_documents(file_paths)
        
            if not processed_docs:
                raise ValueError("No documents were successfully processed")

            # Clear existing index before adding new documents
            self.retriever.vector_store._create_new_index()

            all_chunks = []
            for doc in processed_docs:
                for chunk in doc.chunks:
                    all_chunks.append({'chunk_id': chunk.chunk_id,
                                       'doc_id': chunk.doc_id,
                                       'chunk_index': chunk.chunk_index,
                                       'text': chunk.text})

            log.info(f"Indexing {len(all_chunks)} chunks...")
            self.retriever.index_document_chunks(all_chunks, show_progress=show_progress)
            result = {'success': True,
                      'documents_processed': len(processed_docs),
                      'chunks_indexed': len(all_chunks),
                      'document_ids': [doc.metadata.doc_id for doc in processed_docs],
                      'document_titles': [doc.metadata.title for doc in processed_docs] }
            
            log.success(
                f"Processing complete: {result['documents_processed']} documents, "
                f"{result['chunks_indexed']} chunks indexed")
            return result
            
        except Exception as e:
            log.error("Document processing and indexing failed", exception=e)
            raise
    

    def execute_workflow(self, query, workflow_type=None, k=5, doc_ids_filter=None):
        """ Execute a full research workflow for a query and workflow type 
            and return results """
        try:
            log.info(f"Executing workflow for query: '{query[:50]}...'")
            
            # Step 1: Get all documents
            all_docs = self.metadata_db.get_all_documents()
            num_documents = len(all_docs)
            
            if num_documents == 0:
                return {'success': False,
                        'error': 'No documents available. Please upload documents first.',
                        'query': query}
            
            # Step 2: Route query if workflow not specified
            if workflow_type is None:
                routing_result = self.router.execute(query, num_documents)
                workflow_type = routing_result['workflow']
                log.info(f"Query routed to: {workflow_type}")
            
            # Step 3: Execute appropriate workflow
            if workflow_type == "SUMMARY":
                result = self._execute_summary_workflow(query, k, doc_ids_filter)
            elif workflow_type == "COMPARE":
                result = self._execute_compare_workflow(query, k, doc_ids_filter)
            elif workflow_type == "SYNTHESIS":
                result = self._execute_synthesis_workflow(query, k, doc_ids_filter)
            elif workflow_type == "QUESTION":
                result = self._execute_question_workflow(query, k, doc_ids_filter)
            else:
                result = self._execute_question_workflow(query, k, doc_ids_filter)
            
            result['workflow_type'] = workflow_type
            result['query'] = query
            log.success(f"Workflow completed: {workflow_type}")
            return result
            
        except Exception as e:
            log.error("Workflow execution failed", exception=e)
            return {'success': False,
                    'error': str(e), 
                    'query': query
                    }
    

    def _execute_summary_workflow(self, query, k, doc_ids_filter=None):
        """ Execute summary workflow """
        try:
            # Retrieve relevant chunks
            retrieved = self.retriever.retrieve(query, k=k, doc_id_filter=doc_ids_filter)
            
            if not retrieved:
                return {'success': False,
                        'error': 'No relevant content found for the query.'}

            doc_chunks = self._group_by_document(retrieved)
            primary_doc_id = retrieved[0]['doc_id']
            primary_doc_info = self.metadata_db.get_document(primary_doc_id)

            chunk_texts = [self._get_chunk_text(chunk['chunk_id'])
                           for chunk in doc_chunks.get(primary_doc_id, [])]

            summary_result = self.summary_agent.execute(
                title=primary_doc_info['title'],
                chunks=chunk_texts
            )
            
            return {'success': True,
                    'result': summary_result['summary'],
                    'document_title': primary_doc_info['title'],
                    'chunks_used': len(chunk_texts),
                    'metadata': summary_result }
            
        except Exception as e:
            log.error("Summary workflow failed", exception=e)
            return {'success': False, 'error': str(e)}
    

    def _execute_compare_workflow(self, query, k, doc_ids_filter=None):
        """ Execute comparison workflow """
        try:
            retrieved = self.retriever.retrieve(query, k=2*k, doc_id_filter=doc_ids_filter, threshold=-1.0)
            
            if not retrieved:
                return {'success': False,
                        'error': 'No relevant content found for comparison.'}

            doc_chunks = self._group_by_document(retrieved)
            doc_ids = list(doc_chunks.keys())[:2]
            
            if len(doc_ids) < 2:
                return {'success': False,
                        'error': 'Need at least 2 documents for comparison.'}

            documents = []
            for doc_id in doc_ids:
                doc_info = self.metadata_db.get_document(doc_id)
                chunk_texts = [self._get_chunk_text(chunk['chunk_id']) 
                               for chunk in doc_chunks[doc_id]]
                
                documents.append({'title': doc_info['title'],
                                  'chunks': chunk_texts})

            compare_result = self.compare_agent.execute(documents)
            return {
                'success': True,
                'result': compare_result['comparison'],
                'documents_compared': compare_result['documents_compared'],
                'metadata': compare_result}
            
        except Exception as e:
            log.error("Comparison workflow failed", exception=e)
            return {'success': False, 'error': str(e)}
    

    def _execute_synthesis_workflow(self, query, k, doc_ids_filter=None):
        """Execute synthesis workflow."""
        try:
            retrieved = self.retriever.retrieve(query, k=50, doc_id_filter=doc_ids_filter, threshold=0.0) 
            if not retrieved:
                return {'success': False,
                        'error': 'No relevant content found for synthesis.'}

            doc_chunks = self._group_by_document(retrieved)
            doc_ids = list(doc_chunks.keys())
            if len(doc_ids) < 2:
                return {'success': False,
                        'error': 'Need at least 2 documents for synthesis.'}
            
            documents = []
            for doc_id in doc_ids:
                doc_info = self.metadata_db.get_document(doc_id)
                chunk_texts = [self._get_chunk_text(chunk['chunk_id'])
                               for chunk in doc_chunks[doc_id]]
                
                documents.append({'title': doc_info['title'],
                                  'chunks': chunk_texts})
                
            synthesis_result = self.synthesis_agent.execute(documents)
            return {'success': True,
                    'result': synthesis_result['synthesis'],
                    'documents_analyzed': synthesis_result['documents_analyzed'],
                    'metadata': synthesis_result}
            
        except Exception as e:
            log.error("Synthesis workflow failed", exception=e)
            return {'success': False, 'error': str(e)}
    

    def _execute_question_workflow(self, query, k, doc_ids_filter=None):
        """Execute question answering workflow."""
        try:
            retrieved = self.retriever.retrieve(query, k=k, doc_id_filter=doc_ids_filter)
            if not retrieved:
                return {
                    'success': False,
                    'error': 'No relevant content found to answer the question.'}

            chunk_texts = [
                self._get_chunk_text(chunk['chunk_id'])
                for chunk in retrieved]

            answer_result = self.question_agent.execute(
                question=query,
                chunks=chunk_texts)
            
            source_docs = list(set([chunk['doc_title'] for chunk in retrieved]))  
            return {
                'success': True,
                'result': answer_result['answer'],
                'source_documents': source_docs,
                'chunks_used': len(chunk_texts),
                'metadata': answer_result}
             
        except Exception as e:
            log.error("Question workflow failed", exception=e)
            return {'success': False, 'error': str(e)}
    

    def _group_by_document(self, retrieved_chunks):
        """ Group retrieved list of retrieved chunk dicts by document ID and
            return dict mapping doc id to list of chunks """
        grouped = {}
        for chunk in retrieved_chunks:
            doc_id = chunk['doc_id']
            if doc_id not in grouped:
                grouped[doc_id] = []
            grouped[doc_id].append(chunk)
        return grouped
    
    

    def _get_chunk_text(self, chunk_id):
        """ Get chunk text from metadata database with chunk id  """
        chunk = self.metadata_db.get_chunk(chunk_id)
        if chunk:
            return chunk.get('text', '')
        log.warning(f"Chunk not found: {chunk_id}")
        return ""
    

    def get_status(self):
        """ Get orchestrator status and returns dict of current status and 
            oprational info """
        stats = self.retriever.get_stats()
        return {
            'documents_indexed': stats['total_documents'],
            'chunks_indexed': stats['total_vectors'],
            'embedding_model': stats['embedding_model'],
            'agents_available': [
                'QueryRouter',
                'SummaryAgent',
                'CompareAgent',
                'SynthesisAgent',
                'QuestionAgent'
            ]
        }
    

