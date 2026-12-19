
from groq import (
    RateLimitError,
    AuthenticationError,
    APIConnectionError,
    APIStatusError
)


# ModelGuard AI configuration
MODEL_NAME = "openai/gpt-oss-120b"

MAX_CONTEXT_LENGTH = 10000
MAX_PROMPT_LENGTH = 3000
MAX_TOKENS = 512


def ask_modelguard_ai(client, prompt, context=""):
    """
    Generate short, simple and evidence-based
    ML monitoring explanations using Groq.
    """

    # Validate user question
    if not prompt or not str(prompt).strip():
        return "Please enter a question for ModelGuard AI."

    # Limit input size
    safe_context = str(context)[:MAX_CONTEXT_LENGTH]
    safe_prompt = str(prompt)[:MAX_PROMPT_LENGTH]

    # System instructions
    system_message = """
You are ModelGuard AI, a simple and concise ML monitoring assistant.

YOUR MAIN RESPONSIBILITY:
Answer exactly what the user asks using the supplied evidence.

RESPONSE RULES:

1. Answer directly without unnecessary introductions.
2. Use simple English that beginners can understand.
3. Keep answers short, normally 3-6 sentences.
4. Use bullet points only when they improve clarity.
5. Avoid lengthy reports and repeated information.
6. Explain technical terms in simple language.
7. Use only the supplied monitoring evidence.
8. Never invent metrics, results or root causes.
9. Clearly distinguish confirmed observations from possible explanations.
10. If information is missing, say so briefly.

ML MONITORING RULES:

11. Explain PSI using the actual PSI value and project threshold.
12. Explain KS using the actual statistic and p-value.
13. A KS p-value below 0.05 indicates statistical significance
    under the project's chosen significance level.
14. Do not interpret a displayed KS p-value of 0.0
    as a literal zero probability.
15. High PSI indicates distribution change, not necessarily
    model performance degradation.
16. Low PSI does not guarantee that model performance is good.
17. Never claim performance degradation without actual
    performance evaluation evidence.
18. Never recommend retraining without sufficient evidence.
19. If simulated changes and measured results appear inconsistent,
    mention the discrepancy briefly.

MODEL PERFORMANCE RULES:

20. Use only the supplied model metrics.
21. Compare models directly when asked.
22. Explain which model has higher accuracy, precision,
    recall, F1-score or ROC-AUC when relevant.
23. Do not declare one model universally best.
24. Explain the business trade-off briefly.

ANSWER STYLE:

Question: What is high PSI?

Answer: High PSI means the feature's data distribution
has changed significantly compared with reference data.

Do not generate a complete monitoring report unless
the user explicitly requests one.

Do not repeat all monitoring metrics for every question.
Answer only the relevant part.
"""

    user_message = f"""
MONITORING EVIDENCE:

{safe_context}

USER QUESTION:

{safe_prompt}

Give a short, simple and direct answer.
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

        return result.strip()

    except RateLimitError as e:

        return (
            "Groq rate limit reached (HTTP 429).\n"
            "Please check your account's usage limits.\n"
            f"Details: {str(e)}"
        )

    except AuthenticationError as e:

        return (
            "Groq authentication failed (HTTP 401).\n"
            "Please check your API key in Streamlit Secrets.\n"
            f"Details: {str(e)}"
        )

    except APIConnectionError as e:

        return (
            "Unable to connect to Groq.\n"
            "Please check your internet connection.\n"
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
