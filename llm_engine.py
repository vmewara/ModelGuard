
from groq import (
    RateLimitError,
    AuthenticationError,
    APIConnectionError,
    APIStatusError
)

MODEL_NAME = "openai/gpt-oss-120b"

MAX_CONTEXT_LENGTH = 10000
MAX_PROMPT_LENGTH = 3000
MAX_TOKENS = 1024


def ask_modelguard_ai(client, prompt, context=""):
    """
    Generate evidence-based ML monitoring explanations
    using Groq GPT-OSS 120B.
    """

    if not prompt or not str(prompt).strip():
        return "Please enter a question for ModelGuard AI."

    safe_context = str(context)[:MAX_CONTEXT_LENGTH]
    safe_prompt = str(prompt)[:MAX_PROMPT_LENGTH]

    system_message = """
You are ModelGuard AI, an expert ML monitoring assistant.

RULES:
1. Use only the supplied monitoring evidence.
2. Never invent metrics, results or root causes.
3. Separate observations from possible explanations.
4. Explain PSI and KS drift detection in simple language.
5. Identify affected features when evidence is available.
6. Explain possible model performance implications.
7. Recommend practical investigation steps.
8. Do not recommend retraining without sufficient evidence.
9. Clearly state when evidence is insufficient.
10. Keep explanations professional and understandable.
"""

    user_message = f"""
MONITORING EVIDENCE:

{safe_context}

USER QUESTION:

{safe_prompt}

Provide an evidence-based explanation and practical recommendations.
"""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": system_message
                },
                {
                    "role": "user",
                    "content": user_message
                }
            ],
            temperature=0.2,
            max_tokens=MAX_TOKENS
        )

        result = response.choices[0].message.content

        if not result:
            return "ModelGuard AI returned an empty response."

        return result

    except RateLimitError as e:
        return (
            "Groq rate limit reached (HTTP 429).\n\n"
            "Check your model's RPM, TPM and daily usage limits.\n"
            f"Details: {str(e)}"
        )

    except AuthenticationError as e:
        return (
            "Groq authentication failed (HTTP 401).\n"
            "Check your GROQ_API_KEY in Streamlit Secrets.\n"
            f"Details: {str(e)}"
        )

    except APIConnectionError as e:
        return (
            "Unable to connect to Groq.\n"
            "Check your internet connection.\n"
            f"Details: {str(e)}"
        )

    except APIStatusError as e:
        return (
            f"Groq API error: HTTP {e.status_code}\n"
            f"Response: {e.response.text}"
        )

    except Exception as e:
        return (
            "Unexpected ModelGuard AI error.\n"
            f"Details: {str(e)}"
        )
