import requests
import json
from src.utils.logger import log
from config.settings import settings


class OllamaClient:
    """Client for interacting with Ollama API """
    
    def __init__(self, host=None, model=None, timeout=None):
        """ Initialize Ollama client with host URL, specific model and request timeout """
        self.host = host or settings.OLLAMA_HOST
        self.model = model or settings.OLLAMA_MODEL
        self.timeout = timeout or settings.OLLAMA_TIMEOUT
        self.host = self.host.rstrip('/')
        self.generate_url = f"{self.host}/api/generate"
        self.chat_url = f"{self.host}/api/chat"
        self.models_url = f"{self.host}/api/tags"
        log.info(f"OllamaClient initialized: {self.host}, model: {self.model}")
        self._verify_connection()
    

    def _verify_connection(self):
        """ verify if ollama server is reachable and return status boolean """
        try:
            response = requests.get(self.models_url, timeout=5)
            response.raise_for_status()
            log.success("Connected to Ollama server successfully")
            return True
            
        except requests.exceptions.ConnectionError:
            log.error(
                f"Cannot connect to Ollama at {self.host}. "
                f"Is Ollama running? Try: ollama serve")
            raise
            
        except Exception as e:
            log.error(f"Failed to verify Ollama connection", exception=e)
            raise
    

    def list_models(self):
        """ retrieve and return a list of dicts of available local models """
        try:
            response = requests.get(self.models_url, timeout=10)
            response.raise_for_status()
            data = response.json()
            models = data.get('models', [])
            log.info(f"Found {len(models)} available models")
            return models
            
        except Exception as e:
            log.error("Failed to list models", exception=e)
            return []
    

    def generate(self, prompt, model=None, temperature=0.7, max_tokens=500, stream=False):
        """ Generate text completion for prompt using specified model parameters """
        try:
            model = model or self.model
            payload = {
                "model": model,
                "prompt": prompt,
                "stream": stream,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                }
            }
            
            log.debug(f"Generating with model: {model}, temp: {temperature}")
            response = requests.post(
                self.generate_url,
                json=payload,
                timeout=self.timeout
            )
            response.raise_for_status()
            
            if stream:
                return self._handle_stream(response)
            else:
                data = response.json()
                generated_text = data.get('response', '')
                log.debug(f"Generated {len(generated_text)} characters")
                return generated_text
            
        except requests.exceptions.Timeout:
            log.error(f"Request timeout after {self.timeout} seconds")
            raise
            
        except Exception as e:
            log.error("Failed to generate text", exception=e)
            raise
    

    def chat(self, messages, model=None, temperature=0.7, max_tokens=500, stream=False):
        """ perform chat completion using conversation history and return
            generated response """
        try:
            model = model or self.model
            payload = {
                "model": model,
                "messages": messages,
                "stream": stream,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                }
            }
            
            log.debug(f"Chat request with {len(messages)} messages")
            response = requests.post(
                self.chat_url,
                json=payload,
                timeout=self.timeout)
            response.raise_for_status()
            
            if stream:
                return self._handle_stream(response)
            else:
                data = response.json()
                message = data.get('message', {})
                content = message.get('content', '')
                log.debug(f"Generated chat response: {len(content)} characters")
                return content
            
        except Exception as e:
            log.error("Failed to generate chat response", exception=e)
            raise
    

    def _handle_stream(self, response):
        """ process streaming response object and return
            full text output """
        full_response = []
        for line in response.iter_lines():
            if line:
                try:
                    data = json.loads(line)
                    chunk = data.get('response', '') or data.get('message', {}).get('content', '')
                    if chunk:
                        full_response.append(chunk)
                        
                except json.JSONDecodeError:
                    continue
        return ''.join(full_response)
    

    def generate_with_context(self, question, context, system_prompt=None, temperature=0.3, max_tokens=500):
        """ Generate answer based on question and context using optional system prompt ans return 
            generated response """
        try:
            if system_prompt is None:
                system_prompt = (
                    "You are a helpful research assistant. Answer questions "
                    "based on the provided context. Be concise and accurate. "
                    "If the context doesn't contain the answer, say so."
                )

            messages = [{"role": "system", "content": system_prompt},
                        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]
            
            response = self.chat(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens )
            return response
            
        except Exception as e:
            log.error("Failed to generate answer with context", exception=e)
            raise
    

    def check_model_exists(self, model_name):
        """ Check local Ollama registry for model_name and returns boolean"""
        try:
            models = self.list_models()
            model_names = [m.get('name', '') for m in models]
            return model_name in model_names
            
        except Exception as e:
            log.error(f"Failed to check model existence: {model_name}", exception=e)
            return False




class LLMResponseGenerator:
    """High-level interface for generating LLM responses """
    
    def __init__(self, ollama_client: OllamaClient = None):
        """ initialize response generator OllamaClient instance """
        self.client = ollama_client or OllamaClient()
        log.info("LLMResponseGenerator initialized")
    

    def summarize_text(self, text, max_length=200, temperature=0.5):
        """ Summarize text within token limit and sampling temperature """
        prompt = f"""Summarize the following text concisely:
{text}
Summary:"""  
        return self.client.generate(
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_length
        )
    
    
    def answer_question(self, question, context, temperature=0.3, max_tokens=500):
        """ answer question based on context and return generated response """
        return self.client.generate_with_context(
            question=question,
            context=context,
            temperature=temperature,
            max_tokens=max_tokens
        )
    

    def compare_texts(self, text1, text2, aspect="content", max_tokens=500):
        """ Compare two texts based on aspect abd return comparison """
        prompt = f"""Compare the following two texts in terms of {aspect}:

Text 1:
{text1}

Text 2:
{text2}

Comparison:"""
        
        return self.client.generate(
            prompt=prompt,
            temperature=0.5,
            max_tokens=max_tokens
        )
    

    def synthesize_insights(self, texts,max_tokens=600):
        """ Synthesize insights from a list of multiple text excerpts and
            return key insights """
        combined_text = "\n\n---\n\n".join(
            [f"Excerpt {i+1}:\n{text}" for i, text in enumerate(texts)]
        )
        
        prompt = f"""Based on the following excerpts from research papers, synthesize the key insights, common themes, and important findings:
{combined_text}
Synthesis:"""
        
        return self.client.generate(
            prompt=prompt,
            temperature=0.5,
            max_tokens=max_tokens
        )