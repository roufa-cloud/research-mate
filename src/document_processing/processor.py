import uuid
from pathlib import Path
from typing import List, Dict
from datetime import datetime
from src.document_processing.pdf_parser import PDFParser
from src.document_processing.chunker import TextChunker
from src.document_processing.metadata_db import MetadataDatabase
from src.models.document import DocumentMetadata, DocumentChunk, ProcessedDocument
from src.utils.file_utils import get_file_hash
from src.utils.logger import log
from config.settings import settings


class DocumentProcessor:
    """ Process documents through the entire pipeline """
    
    def __init__(self):
        """ Initialize document processor """
        self.pdf_parser = PDFParser()
        self.chunker = TextChunker()
        self.metadata_db = MetadataDatabase()
        log.info("DocumentProcessor initialized")
    

    def process_document(self, file_path: Path) -> ProcessedDocument:
        """ passess single document from file_path through pipeline and return
            processed document with chunks """
        try:
            log.info(f"Processing document: {file_path.name}")
            
            # 1- generate document ID
            file_hash = get_file_hash(file_path)
            doc_id = str(uuid.uuid4())[:8]
            
            # 2- parse PDF
            if not self.pdf_parser.is_supported(file_path):
                raise ValueError(f"Unsupported file type: {file_path.suffix}")
            
            parsed_data = self.pdf_parser.parse_document(file_path, doc_id)
            
            # 3- create metadata
            metadata = DocumentMetadata(
                doc_id=doc_id,
                title=parsed_data["title"],
                filename=parsed_data["filename"],
                file_hash=file_hash,
                upload_date=datetime.now(),
                page_count=parsed_data["page_count"],
                word_count=parsed_data["word_count"],
                author=parsed_data.get("author"),
            )
            
            # 4- chunk text
            chunks = self.chunker.create_chunks(text=parsed_data["full_text"],
                                                doc_id=doc_id)
            
            # 5- store metadata in database
            self.metadata_db.add_document(metadata)
            
            # 6- store chunks in database
            chunks_data = [(chunk.chunk_id, chunk.doc_id, chunk.chunk_index, chunk.page_number, chunk.text)
                           for chunk in chunks]
            self.metadata_db.add_chunks_batch(chunks_data)
            
            # 7- Create processed document
            processed_doc = ProcessedDocument(metadata=metadata, chunks=chunks)
            
            log.success(f"Successfully processed document: {file_path.name} ({len(chunks)} chunks)")
            return processed_doc
            
        except Exception as e:
            log.error(f"Failed to process document {file_path}", exception=e)
            raise



    def process_multiple_documents(self, file_paths) -> List[ProcessedDocument]:
        """ Process multiple documents and return a list of processed documents """
        processed_docs = []
        for file_path in file_paths:
            try:
                processed_doc = self.process_document(file_path)
                processed_docs.append(processed_doc)
            except Exception as e:
                log.error(f"Skipping document {file_path} due to error: {e}")
                continue
        log.info(f"Processed {len(processed_docs)}/{len(file_paths)} documents successfully")    
        return processed_docs
    

    def get_document_info(self, doc_id: str) -> Dict:
        """ retrieves information about doc-id and return a dict of information  """
        return self.metadata_db.get_document(doc_id)
    

    def list_all_documents(self):
        """fetches and return a list of dicts of all documents stored """
        return self.metadata_db.get_all_documents()
    
    def search_documents(self, query):
        """ Search documents by title or author query and return a list """
        return self.metadata_db.search_documents(query)
    
    
    def delete_document(self, doc_id):
        """ remove document and ots chunks and return bool """
        return self.metadata_db.delete_document(doc_id)
    
    
    def process_and_index_document(self, file_path) -> ProcessedDocument:
        """ run pipeline of file path to index it for retrieval and return
            processed document """
        from src.retrieval.retriever import Retriever
        try:
            processed_doc = self.process_document(file_path)
            retriever = Retriever()
            retriever.index_chunks(processed_doc.chunks)
            log.success(f"Processed and indexed document: {file_path.name}")
            return processed_doc
        except Exception as e:
            log.error(f"Failed to process and index document {file_path}", exception=e)
            raise