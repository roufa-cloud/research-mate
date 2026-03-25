from typing import Literal
from src.agents.base_agent import BaseAgent
from config.prompts import prompts
from src.utils.logger import log


WorkflowType = Literal["SUMMARY", "COMPARE", "SYNTHESIS", "QUESTION"]


class QueryRouter(BaseAgent):
    """ Route queries to appropriate workflow """
    
    def __init__(self, **kwargs):
        """ Initialize query router """
        super().__init__(
            name="QueryRouter",
            temperature=0.1,
            max_tokens=20,
            **kwargs
        )
    

    def execute(self, query, num_documents=1):
        """ Route query to appropriate workflow based on num_documents and
            return a dict with workflow and reasoning """
        try:
            log.info(f"Routing query: '{query[:50]}...'")
            routing_prompt = prompts.get_route_prompt(query)
            # routing decision
            response = self._generate(
                prompt=routing_prompt,
                temperature=0.1,  # for consistency
                max_tokens=20
            ).strip().upper()
            
            # parse response
            workflow = self._parse_workflow(response, num_documents)
            log.info(f"Routed to workflow: {workflow}")
            return {
                "workflow": workflow,
                "reasoning": f"Query classified as {workflow}",
                "raw_response": response
            }
            
        except Exception as e:
            log.error("Query routing failed", exception=e)
            # default to question workflow
            return {
                "workflow": "QUESTION",
                "reasoning": "Error in routing, defaulting to QUESTION",
                "error": str(e)
            }
    

    def _parse_workflow(self, response: str, num_documents: int) -> WorkflowType:
        """ parse LLM response and num_documents to determine and return workflow type """
        response_upper = response.upper()
        if "SUMMARY" in response_upper or "SUMMARIZE" in response_upper:
            return "SUMMARY"
        
        elif "COMPARE" in response_upper or "COMPARISON" in response_upper:
            # compare if multiple documents
            if num_documents >= 2:
                return "COMPARE"
            else:
                log.warning("Compare requested but only 1 document, using SUMMARY")
                return "SUMMARY"
        
        elif "SYNTHESIS" in response_upper or "SYNTHESIZE" in response_upper:
            # synthesize if multiple documents
            if num_documents >= 2:
                return "SYNTHESIS"
            else:
                log.warning("Synthesis requested but only 1 document, using SUMMARY")
                return "SUMMARY"
        
        else:
            # default to QUESTION 
            return "QUESTION"