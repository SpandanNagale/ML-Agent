"""
BaseAgent — Shared LLM interface for all agents.
Handles Ollama API communication, JSON parsing, streaming, and conversation management.
"""

import json
import re
import requests
from typing import Generator


OLLAMA_BASE_URL = "http://localhost:11434"

# Model constants
GEMMA4 = "gemma4:latest"
QWEN_CODER = "qwen2.5-coder:14b"


class BaseAgent:
    """Base class for all pipeline agents.
    
    Each agent has its own system prompt, model assignment, and conversation history.
    """

    agent_name: str = "BaseAgent"
    model: str = QWEN_CODER  # default; override in subclass
    system_prompt: str = "You are a helpful AI assistant."

    def __init__(self, ollama_url: str = OLLAMA_BASE_URL):
        self.ollama_url = ollama_url
        self.conversation_history: list[dict] = []
        # Ollama reports these per call (prompt_eval_count/eval_count); kept
        # here mainly for bench/ token accounting, which has no other way to
        # see them since _call_llm only returns the message content.
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def _call_llm(self, prompt: str, expect_json: bool = True) -> str:
        """Call the local Ollama LLM."""
        self.conversation_history.append({"role": "user", "content": prompt})

        # Prune conversation history to prevent context overflow
        if len(self.conversation_history) > 8:
            self.conversation_history = (
                self.conversation_history[:2]
                + [{"role": "user", "content": "Earlier conversation summarized for context window management."}]
                + self.conversation_history[-4:]
            )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                *self.conversation_history
            ],
            "stream": False,
            "options": {
                "temperature": 0.3,
                "num_predict": 8192
            }
        }

        if expect_json:
            payload["format"] = "json"

        try:
            response = requests.post(
                f"{self.ollama_url}/api/chat",
                json=payload,
                timeout=180
            )
            response.raise_for_status()
            result = response.json()
            content = result["message"]["content"]
            self.total_prompt_tokens += result.get("prompt_eval_count", 0) or 0
            self.total_completion_tokens += result.get("eval_count", 0) or 0
            self.conversation_history.append({"role": "assistant", "content": content})
            return content
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.ollama_url}. "
                "Make sure Ollama is running: `ollama serve`"
            )
        except Exception as e:
            raise RuntimeError(f"LLM call failed ({self.agent_name}): {e}")

    def _call_llm_stream(self, prompt: str) -> Generator[str, None, None]:
        """Call LLM with streaming for real-time output."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                *self.conversation_history,
                {"role": "user", "content": prompt}
            ],
            "stream": True,
            "options": {
                "temperature": 0.3,
                "num_predict": 8192
            }
        }

        try:
            response = requests.post(
                f"{self.ollama_url}/api/chat",
                json=payload,
                timeout=180,
                stream=True
            )
            full_content = ""
            for line in response.iter_lines():
                if line:
                    chunk = json.loads(line)
                    if not chunk.get("done"):
                        token = chunk["message"]["content"]
                        full_content += token
                        yield token

            self.conversation_history.append({"role": "user", "content": prompt})
            self.conversation_history.append({"role": "assistant", "content": full_content})
        except Exception as e:
            yield f"Error: {e}"

    def _get_json_response(self, prompt: str, max_retries: int = 3) -> dict:
        """Helper to get and parse JSON from the LLM, with retries on failure."""
        current_prompt = prompt
        for attempt in range(max_retries):
            response_text = self._call_llm(current_prompt, expect_json=True)

            # Clean up potential markdown wrapping
            text = response_text.strip()
            if text.startswith('```json'):
                text = text[7:]
            elif text.startswith('```'):
                text = text[3:]
            if text.endswith('```'):
                text = text[:-3]
            text = text.strip()

            try:
                return json.loads(text)
            except json.JSONDecodeError as e:
                if attempt == max_retries - 1:
                    raise RuntimeError(
                        f"Invalid JSON from {self.agent_name}: {e}\n"
                        f"Response snippet: {text[:200]}..."
                    )
                current_prompt = (
                    f"Your previous JSON response was invalid. Error: {e}. "
                    "Please fix the JSON formatting issues and output ONLY valid JSON."
                )

    def _extract_code_blocks(self, response_text: str) -> list[str]:
        """Extract Python code blocks from LLM response."""
        return re.findall(r'```python\s+(.*?)\s+```', response_text, re.DOTALL | re.IGNORECASE)

    def reset(self):
        """Reset conversation history for a new run."""
        self.conversation_history = []

    def check_model_available(self) -> tuple[bool, str]:
        """Check if the assigned model is available in Ollama."""
        try:
            resp = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            models = [m["name"] for m in resp.json().get("models", [])]
            if any(self.model in m for m in models):
                return True, f"Model '{self.model}' available"
            return False, f"Model '{self.model}' not found. Available: {models}. Run: ollama pull {self.model}"
        except Exception as e:
            return False, f"Ollama not reachable: {e}"
