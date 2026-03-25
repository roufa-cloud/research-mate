import sqlite3
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
from contextlib import contextmanager
from src.utils.logger import log
from src.models.document import DocumentMetadata
from config.settings import settings


class MetadataDatabase:
    """ Manage document metadata in SQLite database """
    
    def __init__(self, db_path: Path = None):
        """ Initialize SQLite metadata database at db_path  """
        self.db_path = db_path or settings.METADATA_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_database()
        log.info(f"MetadataDatabase initialized at {self.db_path}")
    
    @contextmanager
    def _get_connection(self):
        """ Context manager for database connections
            Ensures proper connection cleanup """
        conn = sqlite3.connect(
            self.db_path,
            timeout=60.0,  # 60 second timeout
            check_same_thread=False 
        )
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise
        finally:
            conn.close()
            
    
    def _initialize_database(self):
        """ Create database tables if they don't exist """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                
                # Documents table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS documents (
                        doc_id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        filename TEXT NOT NULL,
                        file_hash TEXT NOT NULL,
                        upload_date TEXT NOT NULL,
                        page_count INTEGER DEFAULT 0,
                        word_count INTEGER DEFAULT 0,
                        author TEXT,
                        year INTEGER
                    )
                """)
                
                # Chunks table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS chunks (
                        chunk_id TEXT PRIMARY KEY,
                        doc_id TEXT NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        page_number INTEGER,
                        text TEXT NOT NULL,
                        FOREIGN KEY (doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE
                    )
                """)
                
                # indexes for faster queries
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_doc_title 
                    ON documents(title)
                """)
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_doc_author 
                    ON documents(author)
                """)
                cursor.execute("""
                    CREATE INDEX IF NOT EXISTS idx_chunk_doc_id 
                    ON chunks(doc_id)
                """)
            log.info("Database tables initialized successfully")
        except Exception as e:
            log.error("Failed to initialize database", exception=e)
            raise
    

    def add_document(self, metadata: DocumentMetadata):
        """ Add document metadata to database and return boolean """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT OR REPLACE INTO documents (
                        doc_id, title, filename, file_hash, upload_date,
                        page_count, word_count, author, year
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    metadata.doc_id,
                    metadata.title,
                    metadata.filename,
                    metadata.file_hash,
                    metadata.upload_date.isoformat(),
                    metadata.page_count,
                    metadata.word_count,
                    metadata.author,
                    metadata.year,
                ))
            log.info(f"Added document to database: {metadata.doc_id}")
            return True
        except Exception as e:
            log.error(f"Failed to add document {metadata.doc_id}", exception=e)
            raise


    
    def add_chunk(self, chunk_id, doc_id, chunk_index, text, page_number=None):
        """ insert text chunk to database with its id, parent doc-id and page info """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO chunks (chunk_id, doc_id, chunk_index, page_number, text)
                    VALUES (?, ?, ?, ?, ?)
                """, (chunk_id, doc_id, chunk_index, page_number, text))
            return True
        except Exception as e:
            log.error(f"Failed to add chunk {chunk_id}", exception=e)
            raise
    

    def add_chunks_batch(self, chunks_data):
        """ Add multiple chunks in a single transaction and return boolean """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.executemany("""
                    INSERT INTO chunks (chunk_id, doc_id, chunk_index, page_number, text)
                    VALUES (?, ?, ?, ?, ?)
                """, chunks_data)
            log.info(f"Added {len(chunks_data)} chunks in batch")
            return True
        except Exception as e:
            log.error(f"Failed to add chunks batch", exception=e)
            raise
    

    def delete_chunks_by_doc_id(self, doc_id):
        """ Delete all chunks for a document """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            log.info(f"Deleted chunks for document {doc_id}")
            return True
        except Exception as e:
            log.error(f"Failed to delete chunks for {doc_id}", exception=e)
            return False
    

    def get_document(self, doc_id):
        """ Get metadata by doc-id and return none if not found """
        try:
            with self._get_connection() as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
                row = cursor.fetchone()
                if row:
                    return dict(row)
                return None
        except Exception as e:
            log.error(f"Failed to get document {doc_id}", exception=e)
            return None
    

    def get_document_by_hash(self, file_hash):
        """ Get document by file_hash """
        try:
            with self._get_connection() as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM documents WHERE file_hash = ?", (file_hash,))
                row = cursor.fetchone()
                if row:
                    return dict(row)
                return None
        except Exception as e:
            log.error(f"Failed to get document by hash {file_hash}", exception=e)
            return None
    

    def get_all_documents(self):
        """ retrieve a list of metadata for all documents in database  """
        try:
            with self._get_connection() as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor() 
                cursor.execute("SELECT * FROM documents ORDER BY upload_date DESC")
                rows = cursor.fetchall()
                return [dict(row) for row in rows]
        except Exception as e:
            log.error("Failed to get all documents", exception=e)
            return []
        
    
    def search_documents(self, query: str):
        """ Search documents by title or author using query and return matches """
        try:
            with self._get_connection() as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                search_pattern = f"%{query}%"
                cursor.execute("""
                    SELECT * FROM documents 
                    WHERE title LIKE ? OR author LIKE ?
                    ORDER BY upload_date DESC
                """, (search_pattern, search_pattern))
                rows = cursor.fetchall()
                return [dict(row) for row in rows]
        except Exception as e:
            log.error(f"Failed to search documents with query: {query}", exception=e)
            return []
    

    def delete_document(self, doc_id: str):
        """ delete document and related chunks from database and return boolean """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
                cursor.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            log.info(f"Deleted document and chunks: {doc_id}")
            return True
        except Exception as e:
            log.error(f"Failed to delete document {doc_id}", exception=e)
            return False
    

    def get_document_count(self):
        """ count total no. of documents and return int count """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM documents")
                count = cursor.fetchone()[0]
                return count
        except Exception as e:
            log.error("Failed to get document count", exception=e)
            return 0
    

    def clear_all_data(self):
        """ Clear all data from database for testing and return boolean """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM chunks")
                cursor.execute("DELETE FROM documents")
            log.info("Cleared all data from database")
            return True
        except Exception as e:
            log.error("Failed to clear database", exception=e)
            return False
        

    def get_chunk(self, chunk_id):
        """ Get chunk by chunk-id and dict chunk data or none if not found """
        try:
            with self._get_connection() as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute("SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,))
                row = cursor.fetchone()
                if row:
                    return dict(row)
                return None
        except Exception as e:
            log.error(f"Failed to get chunk {chunk_id}", exception=e)
            return None


    def get_chunks_by_doc_id(self, doc_id):
        """ pull all chunks for document doc-id and return as list  """
        try:
            with self._get_connection() as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT * FROM chunks WHERE doc_id = ? ORDER BY chunk_index",
                    (doc_id,)
                )
                rows = cursor.fetchall()
                return [dict(row) for row in rows]
        except Exception as e:
            log.error(f"Failed to get chunks for doc_id {doc_id}", exception=e)
            return []