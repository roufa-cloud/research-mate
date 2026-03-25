from src.agents.base_agent import BaseAgent
from config.prompts import prompts
from src.utils.logger import log


class QuestionAgent(BaseAgent):
    """ Answer specific questions about documents """
    
    def __init__(self, **kwargs):
        """ initialize question agent """
        super().__init__(
            name="QuestionAgent",
            temperature=0.3,  # for factual answers
            max_tokens=500,
            **kwargs
        )
    

    def execute(self, question, chunks, max_chunks=5):
        """ Answer question using relevant chunks upto max chunks and 
            return dict with answer and metadata """
        try:
            log.info(f"Answering question: '{question[:50]}...'")
            context = self._prepare_context(chunks, max_chunks)
            prompt = prompts.get_question_prompt(
                question=question,
                context=context
            )
            answer = self._generate(
                prompt=prompt,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            log.success(f"Answer generated: {len(answer)} characters")
            return {
                "answer": answer,
                "question": question,
                "chunks_used": min(len(chunks), max_chunks)
            }
        except Exception as e:
            log.error(f"Question answering failed", exception=e)
            raise
    

    def _prepare_context(self, chunks, max_chunks):
        """ combine list of chunks into a single context string upto max_chunks """
        selected_chunks = chunks[:max_chunks]
        context = "\n\n".join(selected_chunks)
        max_context_chars = 3000 #if too long
        if len(context) > max_context_chars:
            context = context[:max_context_chars] + "..."
        return context