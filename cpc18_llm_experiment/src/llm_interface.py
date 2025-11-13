"""
LLM API Interface for CPC18 Experiment.

This module provides a unified interface for interacting with different LLM providers.
"""
import os
from typing import Dict, Any, Optional
import openai
from anthropic import Anthropic


class LLMInterface:
    """Unified interface for different LLM providers."""

    def __init__(self, provider: str, model: str, api_key: Optional[str] = None):
        """
        Initialize LLM interface.

        Args:
            provider: LLM provider name (e.g., 'openai', 'anthropic')
            model: Model identifier
            api_key: API key (if not provided, will use environment variables)
        """
        self.provider = provider.lower()
        self.model = model
        self.api_key = api_key

        if self.provider == "openai":
            openai.api_key = api_key or os.getenv("OPENAI_API_KEY")
        elif self.provider == "anthropic":
            self.client = Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
        else:
            raise ValueError(f"Unsupported provider: {provider}")

    def generate(self, prompt: str, temperature: float = 1.0, max_tokens: int = 100) -> str:
        """
        Generate a response from the LLM.

        Args:
            prompt: Input prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            Generated text response
        """
        if self.provider == "openai":
            return self._generate_openai(prompt, temperature, max_tokens)
        elif self.provider == "anthropic":
            return self._generate_anthropic(prompt, temperature, max_tokens)
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

    def _generate_openai(self, prompt: str, temperature: float, max_tokens: int) -> str:
        """Generate response using OpenAI API."""
        response = openai.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content.strip()

    def _generate_anthropic(self, prompt: str, temperature: float, max_tokens: int) -> str:
        """Generate response using Anthropic API."""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.content[0].text.strip()


def create_llm_interface(provider: str, model: str, api_key: Optional[str] = None) -> LLMInterface:
    """
    Factory function to create an LLM interface.

    Args:
        provider: LLM provider name
        model: Model identifier
        api_key: Optional API key

    Returns:
        LLMInterface instance
    """
    return LLMInterface(provider, model, api_key)
