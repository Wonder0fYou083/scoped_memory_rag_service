import asyncio
import os
from dotenv import load_dotenv
from openai import AsyncOpenAI

async def main() -> None:
    load_dotenv()

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    model = os.environ.get(
        "DEEPSEEK_MODEL",
        "deepseek-v4-flash",
    )

    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY is missing")

    client = AsyncOpenAI(
        api_key=api_key,
        base_url="https://api.deepseek.com",
    )

    response = await client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You extract durable user memories. "
                    "Always return JSON."
                ),
            },
            {
                "role": "user",
                "content": """
Return JSON in this format:
{
  "memories": [
    {
      "slot": "preferred_role",
      "value": "sniper"
    }
  ]
}

Input:
I prefer playing sniper in Call of Duty.
""",
            },
        ],
        response_format={"type": "json_object"},
        temperature=0,
        max_tokens=300,
        stream=False,
    )

    content = response.choices[0].message.content

    if not content:
        raise RuntimeError("DeepSeek returned empty content")

    print(content)


if __name__ == "__main__":
    asyncio.run(main())