
from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI


# --------------------------------------------------
# CUSTOM EXCEPTIONS
# --------------------------------------------------

class LLMConfigurationError(Exception):
    """Raised when LLM configuration is missing or invalid."""


class LLMConnectionError(Exception):
    """Raised when communication with the LLM fails."""


class LLMResponseError(Exception):
    """Raised when the LLM returns an invalid response."""


# --------------------------------------------------
# CONFIGURATION MODEL
# --------------------------------------------------

@dataclass(frozen=True)
class LLMConfig:
    provider: str
    base_url: str
    model: str
    api_key: str


# --------------------------------------------------
# LOAD ENVIRONMENT CONFIGURATION
# --------------------------------------------------

def load_llm_config() -> LLMConfig:
    """
    Load LLM configuration from the project's .env file.

    The .env file is expected in the project root,
    one directory above the agent folder.
    """

    project_root = Path(__file__).resolve().parent.parent
    env_file = project_root / ".env"

    if not env_file.is_file():
        raise LLMConfigurationError(
            f".env file not found at: {env_file}"
        )

    load_dotenv(dotenv_path=env_file, override=False)

    provider = os.getenv(
        "LLM_PROVIDER",
        "openai_compatible"
    ).strip().lower()

    base_url = os.getenv(
        "LLM_BASE_URL",
        ""
    ).strip()

    model = os.getenv(
        "LLM_MODEL",
        ""
    ).strip()

    api_key = os.getenv(
        "LLM_API_KEY",
        ""
    ).strip()

    if provider not in {"openai_compatible", "ollama"}:
        raise LLMConfigurationError(
            "LLM_PROVIDER must be 'openai_compatible' or 'ollama'."
        )

    if not base_url:
        raise LLMConfigurationError(
            "LLM_BASE_URL is missing from .env."
        )

    if not model:
        raise LLMConfigurationError(
            "LLM_MODEL is missing from .env."
        )

    if provider == "openai_compatible" and not api_key:
        raise LLMConfigurationError(
            "LLM_API_KEY is missing from .env."
        )

    if provider == "ollama" and not api_key:
        api_key = "ollama"

    return LLMConfig(
        provider=provider,
        base_url=base_url,
        model=model,
        api_key=api_key,
    )


# --------------------------------------------------
# LLM CLIENT
# --------------------------------------------------

class LLMClient:
    """
    Client for communicating with OpenAI-compatible
    LLM providers and local Ollama endpoints.
    """

    def __init__(
        self,
        config: LLMConfig | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
    ):

        self.config = config or load_llm_config()

        try:
            self.client = OpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=timeout,
                max_retries=max_retries,
            )

        except Exception as exc:
            raise LLMConfigurationError(
                f"Unable to initialize LLM client: {exc}"
            ) from exc

    # --------------------------------------------------
    # CHAT COMPLETION
    # --------------------------------------------------

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> str:
        """
        Send prompts to the configured LLM and return
        its JSON-formatted text response.
        """

        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("System prompt cannot be empty.")

        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise ValueError("User prompt cannot be empty.")

        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
        ):
            raise ValueError("Temperature must be numeric.")

        if not 0.0 <= temperature <= 2.0:
            raise ValueError(
                "Temperature must be between 0 and 2."
            )

        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],
                temperature=temperature,
                response_format={"type": "json_object"},
            )

        except Exception as exc:
            raise LLMConnectionError(
                f"LLM API request failed: {exc}"
            ) from exc

        if not response.choices:
            raise LLMResponseError(
                "LLM returned no response choices."
            )

        content = response.choices[0].message.content

        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError(
                "LLM returned empty or invalid content."
            )

        return content.strip()
