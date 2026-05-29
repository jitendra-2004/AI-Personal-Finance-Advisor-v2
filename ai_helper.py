from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence
import tomllib

try:
    from google import genai
    from google.genai import types
except ImportError as exc:  # pragma: no cover - depends on runtime environment.
    genai = None
    types = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


SYSTEM_PROMPT = (
    "You are a financial assistant for Indian users. "
    "Give only short, practical, general financial guidance. "
    "Do not give regulated advice, risky investment suggestions, stock tips, or guaranteed returns. "
    "State uncertainty clearly and encourage consulting a licensed professional for personalized decisions. "
    "Format with bullet points."
)
MODEL_CANDIDATES = (
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-1.5-flash",
)


def _load_local_secrets_file() -> dict[str, str]:
    candidate_paths = [
        Path(__file__).resolve().parent / ".streamlit" / "secrets.toml",
        Path.cwd() / ".streamlit" / "secrets.toml",
    ]
    for path in candidate_paths:
        if not path.exists():
            continue
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if isinstance(data, dict):
            return {str(key): str(value).strip() for key, value in data.items()}
    return {}


def load_api_key() -> str | None:
    try:
        import streamlit as st

        if "GOOGLE_API_KEY" in st.secrets:
            return str(st.secrets["GOOGLE_API_KEY"]).strip()
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass

    local_secrets = _load_local_secrets_file()
    if "GOOGLE_API_KEY" in local_secrets:
        return local_secrets["GOOGLE_API_KEY"]
    if "GEMINI_API_KEY" in local_secrets:
        return local_secrets["GEMINI_API_KEY"]

    return (
        os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GENAI_API_KEY")
    )


def _format_chat_history(history: Sequence[dict[str, str]]) -> str:
    if not history:
        return "No prior conversation."

    lines: list[str] = []
    for message in history[-8:]:
        role = "User" if message.get("role") == "user" else "Assistant"
        content = str(message.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "No prior conversation."


def build_contextual_prompt(
    *,
    user_message: str,
    age: float,
    monthly_income: float,
    monthly_expenses: float,
    total_debt: float,
    current_investments: float,
    risk_tolerance: str,
    chat_history: Sequence[dict[str, str]] | None = None,
) -> str:
    history_text = _format_chat_history(chat_history or [])
    monthly_surplus = monthly_income - monthly_expenses
    return (
        "Use the profile context below only to personalize the explanation.\n"
        "Do not claim to be a financial advisor and do not give regulated advice.\n\n"
        "Profile context:\n"
        f"- Age: {age}\n"
        f"- Monthly income (INR): {monthly_income}\n"
        f"- Monthly expenses (INR): {monthly_expenses}\n"
        f"- Monthly surplus (INR): {monthly_surplus}\n"
        f"- Total debt (INR): {total_debt}\n\n"
        f"- Current investments (INR): {current_investments}\n"
        f"- Risk tolerance: {risk_tolerance}\n\n"
        f"Recent conversation:\n{history_text}\n\n"
        f"Latest user question:\n{user_message.strip()}"
    )


class GeminiFinanceHelper:
    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = (api_key or load_api_key() or "").strip()

    @property
    def is_available(self) -> bool:
        return bool(self.api_key) and genai is not None and types is not None

    @property
    def unavailable_reason(self) -> str:
        if not self.api_key:
            return "Add `GOOGLE_API_KEY` or `GEMINI_API_KEY` in Streamlit secrets or environment variables."
        if _IMPORT_ERROR is not None:
            return "Install the `google-genai` package to enable the AI sidebar."
        return ""

    def generate_reply(
        self,
        *,
        user_message: str,
        age: float,
        monthly_income: float,
        monthly_expenses: float,
        total_debt: float,
        current_investments: float,
        risk_tolerance: str,
        chat_history: Sequence[dict[str, str]] | None = None,
    ) -> str:
        if not self.is_available:
            return "AI service is temporarily unavailable."

        prompt = build_contextual_prompt(
            user_message=user_message,
            age=age,
            monthly_income=monthly_income,
            monthly_expenses=monthly_expenses,
            total_debt=total_debt,
            current_investments=current_investments,
            risk_tolerance=risk_tolerance,
            chat_history=chat_history,
        )

        client = genai.Client(api_key=self.api_key)
        for model_name in MODEL_CANDIDATES:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.3,
                        max_output_tokens=700,
                    ),
                )
                response_text = getattr(response, "text", None)
                if response_text:
                    return response_text.strip()

                candidates = getattr(response, "candidates", None) or []
                for candidate in candidates:
                    content = getattr(candidate, "content", None)
                    parts = getattr(content, "parts", None) or []
                    texts = [getattr(part, "text", "") for part in parts if getattr(part, "text", "")]
                    if texts:
                        return "\n".join(texts).strip()

                return "I couldn't generate a response right now. Please try again."
            except Exception as exc:  # pragma: no cover - depends on runtime/API.
                error_text = str(exc).lower()
                if any(token in error_text for token in ("404", "not found", "unsupported", "model")):
                    continue
                return "AI service is temporarily unavailable."

        return "AI service is temporarily unavailable."
