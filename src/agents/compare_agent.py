from src.agents.base_agent import BaseAgent
from config.prompts import prompts
from src.utils.logger import log


class CompareAgent(BaseAgent):
    """ Compare multiple research papers """
    
    def __init__(self, **kwargs):
        """ Initialize compare agent """
        super().__init__(
            name="CompareAgent",
            temperature=0.5,
            max_tokens=700,
            **kwargs
        )
    
    def execute(self, documents, max_chunks_per_doc=5):
        """ Compare multiple documents using maximum chunks per document 
            and return comparison dict with metadata """
        try:
            if len(documents) < 2:
                raise ValueError("Need at least 2 documents for comparison")
            log.info(f"Comparing {len(documents)} documents")
            
            # compare first two documents, can add more later
            doc1 = documents[0]
            doc2 = documents[1]
            context1 = self._prepare_context(
                doc1.get('chunks', []),
                max_chunks_per_doc
            )
            context2 = self._prepare_context(
                doc2.get('chunks', []),
                max_chunks_per_doc
            )
            
            # comparison using prompt template
            prompt = prompts.get_compare_prompt(
                title_1=doc1.get('title', 'Document 1'),
                context_1=context1,
                title_2=doc2.get('title', 'Document 2'),
                context_2=context2
            )
            comparison = self._generate(
                prompt=prompt,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            log.success(f"Comparison generated: {len(comparison)} characters")
            
            return {
                "comparison": comparison,
                "documents_compared": [
                    doc1.get('title', 'Document 1'),
                    doc2.get('title', 'Document 2')
                ],
                "num_documents": len(documents)
            }
            
        except Exception as e:
            log.error("Comparison generation failed", exception=e)
            raise
    

    def _prepare_context(self, chunks, max_chunks):
        """ add a list of chunks into a single context string up to max chuncks 
            and return as string """
        selected_chunks = chunks[:max_chunks]
        context = "\n\n".join(selected_chunks)
        max_context_chars = 2000  #smaller limit for comparison
        if len(context) > max_context_chars:
            context = context[:max_context_chars] + "..."
        return context