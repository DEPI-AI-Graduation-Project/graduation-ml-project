
from openai import OpenAI

from LLMS.config import settings


class LLMClient:

    def __init__(self):

        if not settings.LLM_API_KEY:
            raise ValueError(
                "LLM_API_KEY is missing. "
                "Please configure your .env file."
            )

        self.client = OpenAI(
            api_key=settings.LLM_API_KEY,
            base_url=settings.LLM_BASE_URL,
            timeout=60
        )

        self.model = settings.LLM_MODEL

    def generate(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> str:

        response = self.client.chat.completions.create(

            model=self.model,

            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],

            temperature=settings.LLM_TEMPERATURE,

            max_tokens=settings.LLM_MAX_TOKENS
        )

        return (
            response.choices[0].message.content or ""
        ).strip()
