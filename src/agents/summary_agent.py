from src.agents.base_agent import BaseAgent
from config.prompts import prompts
from src.utils.logger import log


class SummaryAgent(BaseAgent):
    """ Generate comprehensive summaries of research papers """
    
    def __init__(self, **kwargs):
        """Initialize summary agent."""
        super().__init__(
            name="SummaryAgent",
            temperature=0.5,
            max_tokens=600,
            **kwargs
        )
    
    def execute(self, title, chunks, max_chunks=10):
        """ Generate summary of a document using title and chunks upto max_chunks
            and return dict with summary and metadata  """
        try:
            log.info(f"Generating summary for: {title}")
            context = self._prepare_context(chunks, max_chunks)
            prompt = prompts.get_summary_prompt(
                title=title,
                context=context
            )
            summary = self._generate(
                prompt=prompt,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            log.success(f"Summary generated: {len(summary)} characters")
            return {
                "summary": summary,
                "title": title,
                "chunks_used": min(len(chunks), max_chunks),
                "total_chunks": len(chunks)
            }
        except Exception as e:
            log.error(f"Summary generation failed for {title}", exception=e)
            raise

    
    def _prepare_context(self, chunks, max_chunks):
        """ combine list of chunks into a single context string upto max_chunks """
        selected_chunks = chunks[:max_chunks]
        context = "\n\n".join(selected_chunks)
        max_context_chars = 3000 
        if len(context) > max_context_chars:
            context = context[:max_context_chars] + "..."
        return context