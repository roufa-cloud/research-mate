from src.agents.base_agent import BaseAgent
from config.prompts import prompts
from src.utils.logger import log


class SynthesisAgent(BaseAgent):
    """ Synthesize insights from multiple research papers """
    
    def __init__(self, **kwargs):
        """ Initialize synthesis agent"""
        super().__init__(
            name="SynthesisAgent",
            temperature=0.6,  # creative synthesis
            max_tokens=800,
            **kwargs
        )
    

    def execute(self, documents, max_chunks_per_doc=5):
        """ Synthesize insights from multiple documents and max_chunks_per_doc
            and return dict with synthesis and metadata """
        try:
            if len(documents) < 2:
                raise ValueError("Need at least 2 documents for synthesis")
            log.info(f"Synthesizing insights from {len(documents)} documents")
            papers_context = self._prepare_papers_context(
                documents,
                max_chunks_per_doc
            )
            prompt = prompts.get_synthesis_prompt(
                papers_context=papers_context
            )
            synthesis = self._generate(
                prompt=prompt,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            log.success(f"Synthesis generated: {len(synthesis)} characters")
            return {
                "synthesis": synthesis,
                "documents_analyzed": [
                    doc.get('title', f'Document {i+1}')
                    for i, doc in enumerate(documents)
                ],
                "num_documents": len(documents)
            }
        except Exception as e:
            log.error("Synthesis generation failed", exception=e)
            raise
    

    def _prepare_papers_context(self, documents, max_chunks_per_doc):
        """ Combine multiple documents and max_chunks_per_doc into a single context 
            and return as string"""
        papers_sections = []
        for i, doc in enumerate(documents):
            title = doc.get('title', f'Paper {i+1}')
            chunks = doc.get('chunks', [])
            selected_chunks = chunks[:max_chunks_per_doc]
            combined_text = "\n".join(selected_chunks)
            max_chars = 1500
            if len(combined_text) > max_chars:
                combined_text = combined_text[:max_chars] + "..."
            section = f"Paper: {title}\n{combined_text}"
            papers_sections.append(section)
        papers_context = "\n\n---\n\n".join(papers_sections)
        return papers_context