from abc import ABC, abstractmethod

from deep_research_agent.config import Settings


class LLMClient(ABC):
    @abstractmethod
    def complete(self, system: str, prompt: str) -> str:
        raise NotImplementedError


class OfflineLLM(LLMClient):
    """Deterministic fallback for demos without API keys."""

    def complete(self, system: str, prompt: str) -> str:
        prompt_lower = prompt.lower()
        if "decompose" in prompt_lower or "planner" in system.lower():
            return (
                "1. Map the main entities and definitions.\n"
                "2. Identify causal factors and supporting evidence.\n"
                "3. Compare competing explanations or alternatives.\n"
                "4. Verify claims against retrieved sources.\n"
                "5. Synthesize implications and confidence."
            )
        if "critique" in system.lower():
            return (
                "Check whether every major claim cites retrieved evidence. "
                "Flag missing counterarguments, stale sources, and causal leaps."
            )
        return (
            "Synthesize the retrieved evidence into a concise report. Highlight "
            "what is supported, what is uncertain, and what should be verified next."
        )


class OpenAILLM(LLMClient):
    def __init__(self, api_key: str, model: str) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model
        self._offline_fallback = OfflineLLM()

    def complete(self, system: str, prompt: str) -> str:
        from openai import RateLimitError

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            return response.choices[0].message.content or ""
        except RateLimitError as exc:
            print(
                "Warning: OpenAI rate limit or quota reached; "
                "using deterministic offline responses for this run."
            )
            return self._offline_fallback.complete(system, prompt)


def build_llm(settings: Settings) -> LLMClient:
    if not settings.openai_api_key:
        print(
            "Warning: OPENAI_API_KEY is not set; "
            "using deterministic offline responses."
        )
        return OfflineLLM()
    return OpenAILLM(settings.openai_api_key, settings.openai_model)
