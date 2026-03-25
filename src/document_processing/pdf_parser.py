from pathlib import Path
import fitz  # PyMuPDF
from src.utils.logger import log
from src.models.document import DocumentMetadata


class PDFParser:
    """ Parse PDF documents and extract text and metadata """
    
    def __init__(self):
        """ Initialize PDF parser """
        self.supported_extensions = [".pdf"]
    
    def is_supported(self, file_path):
        """ check if file type is supported by parser and return boolean status  """
        return file_path.suffix.lower() in self.supported_extensions
    

    def extract_text(self, file_path):
        """ Extract text from PDF at file path and return 
            content with total page count """
        try:
            doc = fitz.open(file_path)
            text_parts = []
            
            for page_num, page in enumerate(doc, start=1):
                page_text = page.get_text("text")
                text_parts.append(f"\n--- Page {page_num} ---\n")
                text_parts.append(page_text)
            
            full_text = "".join(text_parts)
            page_count = len(doc)
            doc.close()
            log.info(f"Extracted {len(full_text)} characters from {page_count} pages: {file_path.name}")
            return full_text, page_count
            
        except Exception as e:
            log.error(f"Failed to extract text from {file_path}", exception=e)
            raise
    

    def extract_text_by_page(self, file_path):
        """ parse pdf page by page with metadata and return 
            list of dicts with text and metadata """
        try:
            doc = fitz.open(file_path)
            pages_data = []
            for page_num, page in enumerate(doc, start=1):
                page_text = page.get_text("text")
                page_data = {
                    "page_number": page_num,
                    "text": page_text,
                    "char_count": len(page_text),
                    "word_count": len(page_text.split()),
                }
                pages_data.append(page_data)
            doc.close()
            log.info(f"Extracted {len(pages_data)} pages from {file_path.name}")
            return pages_data
            
        except Exception as e:
            log.error(f"Failed to extract pages from {file_path}", exception=e)
            raise

    
    def extract_metadata(self, file_path):
        """ Extract and return dcit of PDF metadata for file path """
        try:
            doc = fitz.open(file_path)
            metadata = doc.metadata
            cleaned_metadata = {
                "title": metadata.get("title", ""),
                "author": metadata.get("author", ""),
                "subject": metadata.get("subject", ""),
                "creator": metadata.get("creator", ""),
                "producer": metadata.get("producer", ""),
                "creation_date": metadata.get("creationDate", ""),
                "modification_date": metadata.get("modDate", ""),
                "page_count": len(doc),
            }
            doc.close()
            return cleaned_metadata
        except Exception as e:
            log.error(f"Failed to extract metadata from {file_path}", exception=e)
            return {}
    

    def parse_document(self, file_path, doc_id):
        """ Parse pdf into structured data using doc-id and complete document dict """
        try:
            full_text, page_count = self.extract_text(file_path)
            pdf_metadata = self.extract_metadata(file_path)
            pages_data = self.extract_text_by_page(file_path)
            word_count = len(full_text.split())
            title = pdf_metadata.get("title", "")
            if not title or title.strip() == "":
                title = file_path.stem
            
            document_data = {
                "doc_id": doc_id,
                "file_path": str(file_path),
                "filename": file_path.name,
                "title": title,
                "author": pdf_metadata.get("author", "Unknown"),
                "page_count": page_count,
                "word_count": word_count,
                "full_text": full_text,
                "pages": pages_data,
                "metadata": pdf_metadata,
            }
            
            log.success(f"Successfully parsed document: {file_path.name}")
            return document_data
            
        except Exception as e:
            log.error(f"Failed to parse document {file_path}", exception=e)
            raise