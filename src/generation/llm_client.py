from google import genai
from google.genai import types
from loguru import logger
from config import GEMINI_API_KEY


class GeminiClient:
    """
    Gemini API client for answer generation.
    """

    def __init__(self, model: str = "gemini-2.5-flash"):
        self.client = genai.Client(api_key=GEMINI_API_KEY)
        self.model_name = model
        logger.info(f"Gemini client ready — model: {model}")

    def generate(
        self,
        prompt: str,
        temperature: float = 0.1,   # low temp for factual legal answers
        max_tokens: int = 1024,
    ) -> str:
        """Generate a response from a fully-formed prompt string."""

        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=config
        )

        return response.text.strip()