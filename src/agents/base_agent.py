from abc import ABC, abstractmethod
from src.llm.ollama_client import OllamaClient
from src.utils.logger import log


class BaseAgent(ABC):
    """ Abstract base class for all agents """
    
    def __init__(self, name, ollama_client:OllamaClient=None, temperature=0.5, 
                 max_tokens=500):
        """ Initialize base agent with a name, ollama client and parameters """
        self.name = name
        self.client = ollama_client or OllamaClient()
        self.temperature = temperature
        self.max_tokens = max_tokens
        log.info(f"Agent initialized: {self.name}")
    

    @abstractmethod
    def execute(self, **kwargs):
        """ Execute agent's main task with agent-specific parameters and 
            return agent execuation results """
        pass

    
    def _generate(self, prompt, temperature=None, max_tokens=None):
        """ Generate text using LLM taking input prompt and generation setting 
            and return generated response """
        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens if max_tokens is not None else self.max_tokens
        try:
            response = self.client.generate(
                prompt=prompt,
                temperature=temp,
                max_tokens=tokens
            )
            return response
        except Exception as e:
            log.error(f"Generation failed in {self.name}", exception=e)
            raise
    

    def _generate_with_context(self, question, context, system_prompt=None, 
                               temperature=None, max_tokens=None):
        """ Generate response using question, context, saystem prompt and gen settings
            and return generated response """
        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens if max_tokens is not None else self.max_tokens 
        try:
            response = self.client.generate_with_context(
                question=question,
                context=context,
                system_prompt=system_prompt,
                temperature=temp,
                max_tokens=tokens
                )
            return response
        except Exception as e:
            log.error(f"Context generation failed in {self.name}", exception=e)
            raise

    
    def get_name(self):
        """ Get agent name"""
        return self.name