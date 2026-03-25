from typing import List
import re
from src.utils.logger import log
from src.models.document import DocumentChunk
from config.settings import settings


class TextChunker:
    """ Chunk text into semantically meaningful segments """
    
    def __init__(self, chunk_size=None, chunk_overlap=None):
        """ initialize text chunker with specific chuunk size and overlap values """
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        log.info(f"TextChunker initialized: size={self.chunk_size}, overlap={self.chunk_overlap}")
    

    def split_into_sentences(self, text):
        """ Split input text into a list of sentences for processing"""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences
    

    def create_chunks(self, text, doc_id) -> List[DocumentChunk]:
        """ create semantic chunks from text for doc-id and return a list of DocumentChunk  """
        try:
            sentences = self.split_into_sentences(text)
            if not sentences:
                log.warning(f"No sentences found in document {doc_id}")
                return []
            
            chunks = []
            current_chunk = []
            current_length = 0
            chunk_index = 0
            
            for sentence in sentences:
                sentence_length = len(sentence)
                
                # split single sentence if exceeds chunk size
                if sentence_length > self.chunk_size:
                    # save current chunk if exists
                    if current_chunk:
                        chunk_text = " ".join(current_chunk)
                        chunk = self._create_chunk(
                            doc_id=doc_id,
                            text=chunk_text,
                            chunk_index=chunk_index
                        )
                        chunks.append(chunk)
                        chunk_index += 1
                        current_chunk = []
                        current_length = 0
                    # split long sentence into smaller parts
                    words = sentence.split()
                    temp_chunk = []
                    temp_length = 0
                    
                    for word in words:
                        word_length = len(word) + 1  # +1 for space
                        if temp_length + word_length > self.chunk_size:
                            chunk_text = " ".join(temp_chunk) #save temp chunk
                            chunk = self._create_chunk(
                                doc_id=doc_id,
                                text=chunk_text,
                                chunk_index=chunk_index
                            )
                            chunks.append(chunk)
                            chunk_index += 1
                            temp_chunk = [word]
                            temp_length = word_length
                        else:
                            temp_chunk.append(word)
                            temp_length += word_length
                    
                    # save remaining
                    if temp_chunk:
                        chunk_text = " ".join(temp_chunk)
                        chunk = self._create_chunk(
                            doc_id=doc_id,
                            text=chunk_text,
                            chunk_index=chunk_index
                        )
                        chunks.append(chunk)
                        chunk_index += 1
                
                # save current chunk if adding sentence exceeds chunk size
                elif current_length + sentence_length > self.chunk_size:
                    chunk_text = " ".join(current_chunk)
                    chunk = self._create_chunk(
                        doc_id=doc_id,
                        text=chunk_text,
                        chunk_index=chunk_index
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                    
                    # new chunk with overlap
                    if self.chunk_overlap > 0 and current_chunk:
                        # include last few sentences for overlap
                        overlap_text = " ".join(current_chunk)
                        if len(overlap_text) > self.chunk_overlap:
                            # last chunk_overlap characters
                            overlap_text = overlap_text[-self.chunk_overlap:]
                            current_chunk = [overlap_text, sentence]
                            current_length = len(overlap_text) + sentence_length + 1
                        else:
                            current_chunk = [sentence]
                            current_length = sentence_length
                    else:
                        current_chunk = [sentence]
                        current_length = sentence_length
                
                else:
                    # sentence to current chunk
                    current_chunk.append(sentence)
                    current_length += sentence_length + 1  # +1 for space
            
            # save last chunk
            if current_chunk:
                chunk_text = " ".join(current_chunk)
                chunk = self._create_chunk(
                    doc_id=doc_id,
                    text=chunk_text,
                    chunk_index=chunk_index
                )
                chunks.append(chunk)
            log.info(f"Created {len(chunks)} chunks from document {doc_id}")
            return chunks
            
        except Exception as e:
            log.error(f"Failed to create chunks for document {doc_id}", exception=e)
            raise

    
    def _create_chunk(self, doc_id, text, chunk_index) -> DocumentChunk:
        """ Create and return a DocumentChunk object with doc-id, text and chunk index """
        chunk_id = f"{doc_id}_chunk_{chunk_index}"
        return DocumentChunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            text=text,
            chunk_index=chunk_index,
            page_number=None, 
        )