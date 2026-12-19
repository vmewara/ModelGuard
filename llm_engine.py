
from groq import (
    RateLimitError,
    AuthenticationError,
    APIConnectionError,
    APIStatusError
)


# ModelGuard AI configuration
MODEL_NAME = "openai/gpt-oss-120b"

MAX_CONTEXT_LENGTH = 12000
MAX_PROMPT_LENGTH = 4000
MAX_TOKENS = 1024


def ask_modelguard_ai(client, prompt, context=""):
    """
    ModelGuard AI:
    Generate evidence-based ML monitoring explanations
    using Groq GPT-OSS 120B.
    """

    system_message = """
    You are ModelGuard AI, an expert ML monitoring assistant.

    Your responsibility is to explain machine learning
    monitoring results using the evidence supplied.

    RULES:

    1. Use only the supplied monitoring evidence.
    2. Never invent metrics, results or root causes.
    3. Clearly distinguish observations from possible explanations.
    4. Explain PSI and KS drift detection in simple language.
    5. Identify features showing significant distribution changes
       when the evidence provides them.
    6. Explain possible model performance implications.
    7. Recommend practical investigation steps.
    8. Do not claim that a model requires retraining without evidence.
    9. If evidence is insufficient, clearly state the limitation.
    10. Keep explanations professional and understandable.
    """

    # Validate input
    if not prompt or not str(prompt).strip():
        return "Please enter a question for ModelGuard AI."

    # Limit context and prompt size
    safe_context = str(context)[:MAX_CONTEXT_LENGTH]
    safe_prompt = str(prompt)[:MAX_PROMPT_LENGTH]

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
            "Groq rate limit reached.\n\n"
            "Please check your account's RPM, TPM and TPD limits.\n"
            f"Details: {str(e)}"
        )

    except AuthenticationError:

        return (
            "Groq authentication failed.\n"
            "Please verify your API key in Streamlit Secrets."
        )

    except APIConnectionError:

        return (
            "Unable to connect to Groq.\n"
            "Please check your network connection."
        )

    except APIStatusError as e:

        if e.status_code == 413:
            return (
                "Request payload too large.\n"
                "Reduce the monitoring evidence sent to Groq."
            )

        return (
            f"Groq API error: HTTP {e.status_code}\n"
            f"Details: {str(e)}"
        )

    except Exception as e:

        return (
            "Unexpected ModelGuard AI error.\n"
            f"Details: {str(e)}"
        )
