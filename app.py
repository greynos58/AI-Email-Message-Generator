import json
import os
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel
import streamlit as st
import streamlit.components.v1 as components

# Load environment variables from the .env file (if present).
# override=False ensures existing system environment variables take priority.
load_dotenv(override=False)

# Default Gemini model used when GEMINI_MODEL is not set in the environment.
# gemini-2.5-flash was deprecated in favor of gemini-3.5-flash-lite.
DEFAULT_MODEL = "gemini-3.5-flash-lite"

# Supported operating modes in the sidebar.
MODE_AUTO = "Auto Detect (AI)"
MODE_MANUAL = "Manual Settings"
MODE_OPTIONS = [MODE_AUTO, MODE_MANUAL]

# Supported options for the sidebar controls.
GENERATION_TYPES = [
    "Professional Email",
    "Formal Email",
    "WhatsApp Message",
    "Casual Message",
    "Apology Message",
    "Follow-up Message",
]
EMAIL_TYPES = {"Professional Email", "Formal Email"}

TONE_OPTIONS = [
    "Professional",
    "Formal",
    "Friendly",
    "Persuasive",
    "Apologetic",
]

LENGTH_OPTIONS = ["Short", "Medium", "Detailed"]

# Descriptions sent to the AI so each length option produces consistent output.
LENGTH_GUIDANCE = {
    "Short": "Keep it brief and to the point (about 2 to 4 concise sentences).",
    "Medium": "Write a balanced, well-paced message (about 1 to 2 short paragraphs).",
    "Detailed": "Write a thorough, well-structured message covering all details clearly (2 to 4 paragraphs).",
}


class DetectedSettings(BaseModel):
    """Structured JSON schema expected from Gemini during Auto Detect analysis."""

    generation_type: Literal[
        "Professional Email",
        "Formal Email",
        "WhatsApp Message",
        "Casual Message",
        "Apology Message",
        "Follow-up Message",
    ]
    tone: Literal[
        "Professional",
        "Formal",
        "Friendly",
        "Persuasive",
        "Apologetic",
    ]
    length: Literal["Short", "Medium", "Detailed"]
    explanation: str


MISSING_API_KEY_MESSAGE = (
    "Gemini API key is missing. Add `GEMINI_API_KEY` to your local `.env` file "
    "or configure it in Streamlit Cloud Secrets, then restart or rerun the app."
)


def get_config_value(key: str, default: str = "") -> str:
    """
    Read a setting from environment variables (.env or OS) first,
    then fall back to Streamlit Secrets (st.secrets), and finally to default.
    """
    env_value = os.getenv(key, "").strip()
    if env_value:
        return env_value

    try:
        secret_value = st.secrets.get(key, "")
        if secret_value is not None:
            secret_str = str(secret_value).strip()
            if secret_str:
                return secret_str
    except Exception:
        # Missing or inaccessible Streamlit secrets (normal locally) must not crash.
        pass

    return default


def get_gemini_config() -> tuple[str, str]:
    """Read Google Gemini configuration from env variables or Streamlit secrets safely."""
    api_key = get_config_value("GEMINI_API_KEY")
    model_name = get_config_value("GEMINI_MODEL", DEFAULT_MODEL) or DEFAULT_MODEL
    return api_key, model_name


def is_api_key_configured(api_key: str) -> bool:
    """Return True if an API key is present and not an example placeholder."""
    return bool(api_key) and api_key not in {
        "your_gemini_api_key",
        "your_gemini_api_key_here",
    }


def _format_gemini_api_error(exc: errors.APIError) -> str:
    """Convert a Gemini APIError into a clear, beginner-friendly message."""
    error_text = f"{exc.message or ''} {exc.details or ''}".lower()
    status = (exc.status or "").upper()

    if exc.code in (401, 403) or "api key" in error_text or "api_key_invalid" in error_text:
        return (
            "Invalid Gemini API key or insufficient permissions. "
            "Please check that your `GEMINI_API_KEY` in `.env` or Streamlit Secrets is valid and active."
        )
    if exc.code == 429 or status == "RESOURCE_EXHAUSTED":
        return (
            "Gemini API quota or rate limit exceeded. "
            "Please wait a moment and try again, or check your Google AI Studio quota."
        )
    if exc.code == 404:
        return (
            "The selected Gemini model was not found or is unavailable. "
            "Please check `GEMINI_MODEL` in `.env` or Streamlit Secrets (for example, `gemini-3.5-flash-lite`)."
        )
    return (
        f"Gemini API returned an error (code {exc.code}). "
        "Please check your request and try again."
    )


def _is_network_error(exc: Exception) -> bool:
    """Return True if an exception indicates a network or connection issue."""
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
        return True
    exc_name = type(exc).__name__.lower()
    exc_module = type(exc).__module__.lower()
    return (
        any(term in exc_name for term in ("connect", "timeout", "network", "request"))
        and any(lib in exc_module for lib in ("httpx", "httpcore", "requests", "urllib", "aiohttp"))
    )


def build_analysis_prompts(
    purpose: str,
    recipient: str = "",
    subject: str = "",
    important_points: str = "",
) -> tuple[str, str]:
    """Build system instructions and user input for intelligent Auto Detect analysis."""
    instructions = (
        "You are an intelligent communication assistant. Analyse the user's message "
        "details and choose the single best generation_type, tone, and length.\n\n"
        "Allowed generation_type values:\n"
        "- Professional Email: Business, workplace, client, or general academic emails.\n"
        "- Formal Email: Official, institutional, or respectful requests requiring formal etiquette.\n"
        "- WhatsApp Message: Conversational or personal chat messages (e.g., wishes, quick updates, "
        "friendly notes to friends/family, or casual peer chats) when email is not requested.\n"
        "- Casual Message: Relaxed, informal direct messages that are not specifically WhatsApp.\n"
        "- Apology Message: Messages whose primary intent is apologizing or making amends.\n"
        "- Follow-up Message: Messages checking in on a previous interview, application, meeting, or request.\n\n"
        "Allowed tone values: Professional, Formal, Friendly, Persuasive, Apologetic.\n"
        "Allowed length values:\n"
        "- Short: Very brief notes, quick pings, or explicitly short messages.\n"
        "- Medium: Balanced standard emails, thoughtful personal wishes, apologies, or typical requests.\n"
        "- Detailed: Thorough explanations or messages with several detailed points.\n\n"
        "Classification rules:\n"
        "- Understand the true intent, recipient relationship, and context—do not rely only on single keywords.\n"
        "- Distinguish clearly between formal and casual communication.\n"
        "- Do not assume every message to a professor or senior contact must be Formal if the user asks for another style.\n"
        "- Do not default every request to Professional Email; choose WhatsApp Message, Casual Message, "
        "Apology Message, or Follow-up Message whenever appropriate.\n"
        "- Return valid JSON with generation_type, tone, length, and a short 1-sentence explanation."
    )

    lines = [f"Purpose / Situation:\n{purpose.strip()}"]
    if recipient.strip():
        lines.append(f"Recipient: {recipient.strip()}")
    if subject.strip():
        lines.append(f"Subject: {subject.strip()}")
    if important_points.strip():
        lines.append(f"Important Points to Include:\n{important_points.strip()}")

    return instructions, "\n\n".join(lines)


def validate_detected_settings(data: dict) -> tuple[dict | None, str | None]:
    """Validate structured JSON output against the allowed UI options."""
    if not isinstance(data, dict):
        return None, "AI analysis returned an unexpected format. Please try again."

    generation_type = data.get("generation_type")
    tone = data.get("tone")
    length = data.get("length")
    explanation = str(data.get("explanation") or "").strip()

    if generation_type not in GENERATION_TYPES:
        return None, "AI suggested an unsupported generation type. Please try again or use Manual Settings."
    if tone not in TONE_OPTIONS:
        return None, "AI suggested an unsupported tone. Please try again or use Manual Settings."
    if length not in LENGTH_OPTIONS:
        return None, "AI suggested an unsupported length. Please try again or use Manual Settings."

    if not explanation:
        explanation = f"Selected {generation_type} with a {tone.lower()} tone and {length.lower()} length."

    return {
        "generation_type": generation_type,
        "tone": tone,
        "length": length,
        "explanation": explanation,
    }, None


def analyze_message_inputs(
    purpose: str,
    recipient: str = "",
    subject: str = "",
    important_points: str = "",
) -> tuple[dict | None, str | None]:
    """
    Use Gemini to infer Generation Type, Tone, Length, and a brief explanation.
    Returns (validated_settings_dict, error_message).
    """
    api_key, model_name = get_gemini_config()

    if not is_api_key_configured(api_key):
        return None, MISSING_API_KEY_MESSAGE

    instructions, user_prompt = build_analysis_prompts(
        purpose=purpose,
        recipient=recipient,
        subject=subject,
        important_points=important_points,
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=instructions,
                response_mime_type="application/json",
                response_schema=DetectedSettings,
            ),
        )
        raw_text = (response.text or "").strip()
        if not raw_text:
            return None, "Gemini returned an empty analysis. Please try again."

        parsed_json = json.loads(raw_text)
        return validate_detected_settings(parsed_json)

    except json.JSONDecodeError:
        return None, "Could not parse the AI analysis response. Please try analysing again."
    except errors.APIError as exc:
        return None, _format_gemini_api_error(exc)
    except Exception as exc:
        if _is_network_error(exc):
            return None, (
                "Could not connect to the Gemini API. "
                "Please check your internet connection and try again."
            )
        return None, "Something unexpected went wrong while analysing your message. Please try again."


def build_prompts(
    generation_type: str,
    tone: str,
    length: str,
    purpose: str,
    recipient: str = "",
    subject: str = "",
    important_points: str = "",
) -> tuple[str, str]:
    """Build system instructions and the user prompt for Gemini generate_content."""
    is_email = generation_type in EMAIL_TYPES

    format_instruction = (
        "Format this as a complete email starting with a 'Subject:' line, "
        "followed by a greeting, well-structured body, and a polite sign-off."
        if is_email
        else "Format this as a ready-to-send direct message (no email 'Subject:' header needed unless natural)."
    )

    instructions = (
        "You are an expert writing assistant that drafts clear, natural, and "
        "grammatically correct emails and messages.\n"
        "Follow these rules strictly:\n"
        f"- Message type: {generation_type}. {format_instruction}\n"
        f"- Tone: {tone}.\n"
        f"- Length: {length}. {LENGTH_GUIDANCE[length]}\n"
        "- Stay strictly relevant to the user's instructions.\n"
        "- Do NOT invent personal facts, dates, times, names, phone numbers, "
        "promises, or commitments that were not provided.\n"
        "- If an essential detail (such as a sender name) is missing, use a simple "
        "bracketed placeholder like [Your Name] instead of making up details.\n"
        "- Output only the final email or message text with no extra commentary."
    )

    # Assemble only the fields the user provided.
    prompt_lines = [
        f"Generation Type: {generation_type}",
        f"Tone: {tone}",
        f"Length: {length}",
    ]
    if recipient.strip():
        prompt_lines.append(f"Recipient: {recipient.strip()}")
    if is_email and subject.strip():
        prompt_lines.append(f"Subject: {subject.strip()}")
    prompt_lines.append(f"Purpose / Situation:\n{purpose.strip()}")
    if important_points.strip():
        prompt_lines.append(f"Important Points to Include:\n{important_points.strip()}")

    user_prompt = "\n\n".join(prompt_lines)
    return instructions, user_prompt


def generate_message(params: dict) -> tuple[str | None, str | None]:
    """
    Call the Google Gemini API and return (generated_text, error_message).
    API and network errors are caught and converted into friendly messages.
    """
    api_key, model_name = get_gemini_config()

    if not is_api_key_configured(api_key):
        return None, MISSING_API_KEY_MESSAGE

    instructions, user_prompt = build_prompts(
        generation_type=params["generation_type"],
        tone=params["tone"],
        length=params["length"],
        purpose=params["purpose"],
        recipient=params.get("recipient", ""),
        subject=params.get("subject", ""),
        important_points=params.get("important_points", ""),
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=instructions,
            ),
        )
        generated_text = (response.text or "").strip()

        if not generated_text:
            return None, "Gemini returned an empty response. Please try generating again."

        return generated_text, None

    except errors.APIError as exc:
        return None, _format_gemini_api_error(exc)
    except Exception as exc:
        if _is_network_error(exc):
            return None, (
                "Could not connect to the Gemini API. "
                "Please check your internet connection and try again."
            )
        return None, "Something unexpected went wrong while generating the message. Please try again."


def render_copy_button(text_to_copy: str) -> None:
    """Render a browser-native Copy button that copies the current text to clipboard."""
    # json.dumps safely escapes quotes, newlines, and special characters for JavaScript.
    safe_text_json = json.dumps(text_to_copy)
    html_code = f"""
    <style>
        body {{
            margin: 0;
            padding: 0;
            background: transparent;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }}
        .copy-btn {{
            width: 100%;
            height: 40px;
            border: 1px solid #E9E8ED;
            border-radius: 10px;
            background-color: #FFFFFF;
            color: #17233B;
            font-size: 0.9rem;
            font-weight: 600;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 6px;
            transition: all 0.18s ease;
            box-shadow: 0 1px 2px rgba(23, 35, 59, 0.04);
        }}
        .copy-btn:hover {{
            border-color: #7657E8;
            color: #7657E8;
            background-color: #FAF8FF;
            transform: translateY(-1px);
        }}
        .copy-btn.copied {{
            background-color: #ECFDF5;
            border-color: #10B981;
            color: #047857;
            box-shadow: 0 2px 8px rgba(16, 185, 129, 0.16);
        }}
    </style>
    <button id="copyBtn" class="copy-btn" onclick="copyText()">📋 Copy Draft</button>
    <script>
        function copyText() {{
            const text = {safe_text_json};
            const btn = document.getElementById("copyBtn");

            function showSuccess() {{
                btn.textContent = "✓ Copied to clipboard!";
                btn.classList.add("copied");
                setTimeout(() => {{
                    btn.textContent = "📋 Copy Draft";
                    btn.classList.remove("copied");
                }}, 2200);
            }}

            if (navigator.clipboard && window.isSecureContext) {{
                navigator.clipboard.writeText(text).then(showSuccess).catch(() => fallbackCopy(text, showSuccess));
            }} else {{
                fallbackCopy(text, showSuccess);
            }}
        }}

        function fallbackCopy(text, onSuccess) {{
            const textarea = document.createElement("textarea");
            textarea.value = text;
            textarea.style.position = "fixed";
            textarea.style.opacity = "0";
            document.body.appendChild(textarea);
            textarea.focus();
            textarea.select();
            try {{
                document.execCommand("copy");
                onSuccess();
            }} finally {{
                document.body.removeChild(textarea);
            }}
        }}
    </script>
    """
    components.html(html_code, height=44)


def format_output_metadata(generation_type: str, tone: str, length: str) -> str:
    """Format the metadata caption from a set of message settings."""
    return f"**{generation_type}** · Tone: **{tone}** · Length: **{length}**"


def build_input_signature(
    purpose: str,
    recipient: str,
    subject: str,
    important_points: str,
) -> tuple[str, str, str, str]:
    """Build a normalized signature to detect when message inputs change."""
    return (
        purpose.strip(),
        recipient.strip(),
        subject.strip(),
        important_points.strip(),
    )


def record_analysis_result(
    analysis: dict,
    input_signature: tuple[str, str, str, str],
    sync_widgets_immediately: bool,
) -> None:
    """Store validated AI analysis results in session state."""
    detected_tuple = (
        analysis["generation_type"],
        analysis["tone"],
        analysis["length"],
    )
    st.session_state["analyzed_signature"] = input_signature
    st.session_state["analyzed_settings"] = detected_tuple
    st.session_state["analysis_explanation"] = analysis["explanation"]
    st.session_state["analysis_error"] = None

    if sync_widgets_immediately:
        st.session_state["generation_type"] = analysis["generation_type"]
        st.session_state["tone"] = analysis["tone"]
        st.session_state["length"] = analysis["length"]
    else:
        # Defer widget state sync until the start of the next rerun (before sidebar renders).
        st.session_state["pending_widget_sync"] = {
            "generation_type": analysis["generation_type"],
            "tone": analysis["tone"],
            "length": analysis["length"],
        }


def resolve_params_with_auto_detect(
    base_params: dict,
    settings_mode: str,
    current_signature: tuple[str, str, str, str],
) -> tuple[dict | None, bool, str | None]:
    """
    In Auto Detect mode, analyse stale/unanalyzed inputs first and return
    (resolved_params, needs_rerun, error_message).
    """
    resolved = dict(base_params)
    if (
        settings_mode == MODE_AUTO
        and resolved["purpose"].strip()
        and current_signature != st.session_state.get("analyzed_signature")
    ):
        with st.spinner("Analysing your message..."):
            analysis, analysis_err = analyze_message_inputs(
                purpose=resolved["purpose"],
                recipient=resolved.get("recipient", ""),
                subject=resolved.get("subject", ""),
                important_points=resolved.get("important_points", ""),
            )
        if analysis_err:
            return None, False, analysis_err
        if analysis:
            record_analysis_result(
                analysis=analysis,
                input_signature=current_signature,
                sync_widgets_immediately=False,
            )
            resolved["generation_type"] = analysis["generation_type"]
            resolved["tone"] = analysis["tone"]
            resolved["length"] = analysis["length"]
            return resolved, True, None
    return resolved, False, None


def init_session_state() -> None:
    """Initialize Streamlit session state keys used across reruns."""
    defaults = {
        "settings_mode": MODE_AUTO,
        "generation_type": GENERATION_TYPES[0],
        "tone": TONE_OPTIONS[0],
        "length": LENGTH_OPTIONS[1],
        "recipient_input": "",
        "subject_input": "",
        "purpose_input": "",
        "important_points_input": "",
        "analyzed_signature": None,
        "analyzed_settings": None,
        "analysis_explanation": "",
        "analysis_error": None,
        "pending_widget_sync": None,
        "generated_text": "",
        "output_editor": "",
        "last_params": None,
        "last_error": None,
        "regenerate_requested": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def apply_pending_widget_sync() -> None:
    """Apply queued detected settings before sidebar widgets are instantiated."""
    pending = st.session_state.pop("pending_widget_sync", None)
    if pending:
        st.session_state["generation_type"] = pending["generation_type"]
        st.session_state["tone"] = pending["tone"]
        st.session_state["length"] = pending["length"]


def apply_custom_styles() -> None:
    """Apply premium SaaS typography, warm ivory palette, cards, and pill controls."""
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

            :root {
                --bg-ivory: #F8F7F4;
                --navy: #17233B;
                --violet: #7657E8;
                --violet-dark: #5F3FD9;
                --lavender: #EEE9FF;
                --card-white: #FFFFFF;
                --text-main: #202124;
                --text-muted: #777B87;
                --border-light: #E9E8ED;
            }

            html {
                scroll-behavior: smooth;
            }

            /* Remove default Streamlit clutter */
            #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
            [data-testid="stStatusWidget"], header[data-testid="stHeader"],
            [data-testid="stSidebarCollapsedControl"], section[data-testid="stSidebar"] {
                display: none !important;
            }

            .stApp, [data-testid="stAppViewContainer"] {
                background-color: #F8F7F4 !important;
                color: #202124 !important;
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
            }

            .block-container {
                padding-top: 1.15rem !important;
                padding-bottom: 2.5rem !important;
                padding-left: 2rem !important;
                padding-right: 2rem !important;
                max-width: 1220px !important;
            }

            /* Navigation Bar */
            .saas-nav {
                display: flex;
                align-items: center;
                justify-content: space-between;
                padding: 0.75rem 1.25rem;
                background: rgba(255, 255, 255, 0.88);
                backdrop-filter: blur(10px);
                border: 1px solid #E9E8ED;
                border-radius: 14px;
                box-shadow: 0 2px 12px rgba(23, 35, 59, 0.04);
                margin-bottom: 1.75rem;
            }
            .saas-brand {
                display: flex;
                align-items: center;
                gap: 0.68rem;
                text-decoration: none;
            }
            .saas-logo {
                width: 34px;
                height: 34px;
                border-radius: 10px;
                background: linear-gradient(135deg, #17233B 0%, #7657E8 100%);
                display: inline-flex;
                align-items: center;
                justify-content: center;
                box-shadow: 0 4px 10px rgba(118, 87, 232, 0.22);
                flex-shrink: 0;
            }
            .saas-brand-text {
                font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
                font-size: 1.02rem;
                font-weight: 700;
                color: #17233B;
                letter-spacing: -0.02em;
            }
            .saas-nav-right {
                display: flex;
                align-items: center;
                gap: 0.9rem;
            }
            .saas-nav-link {
                font-size: 0.875rem;
                font-weight: 500;
                color: #777B87;
                text-decoration: none;
                transition: color 0.15s ease;
            }
            .saas-nav-link:hover {
                color: #17233B;
            }
            .status-pill {
                display: inline-flex;
                align-items: center;
                gap: 6px;
                padding: 0.32rem 0.72rem;
                border-radius: 9999px;
                font-size: 0.78rem;
                font-weight: 600;
                border: 1px solid #E9E8ED;
                background: #FFFFFF;
                color: #202124;
            }
            .status-dot-ok {
                width: 7px;
                height: 7px;
                border-radius: 50%;
                background: #10B981;
                display: inline-block;
            }
            .status-dot-warn {
                width: 7px;
                height: 7px;
                border-radius: 50%;
                background: #F59E0B;
                display: inline-block;
            }

            /* Hero Section */
            .saas-hero {
                display: grid;
                grid-template-columns: 1.15fr 0.85fr;
                gap: 2.5rem;
                align-items: center;
                padding: 1.5rem 0.5rem 2.25rem 0.5rem;
            }
            .hero-badge {
                display: inline-flex;
                align-items: center;
                gap: 0.45rem;
                padding: 0.35rem 0.85rem;
                border-radius: 9999px;
                background-color: #EEE9FF;
                color: #6342D8;
                font-size: 0.76rem;
                font-weight: 700;
                letter-spacing: 0.04em;
                text-transform: uppercase;
                margin-bottom: 1.05rem;
            }
            .hero-title {
                font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
                font-size: clamp(2.15rem, 4.1vw, 3.3rem);
                font-weight: 800;
                line-height: 1.1;
                letter-spacing: -0.035em;
                color: #17233B;
                margin: 0 0 1rem 0;
            }
            .hero-title-accent {
                color: #7657E8;
            }
            .hero-subtitle {
                font-size: 1.1rem;
                line-height: 1.6;
                color: #777B87;
                max-width: 540px;
                margin: 0 0 1.65rem 0;
            }
            .hero-actions {
                display: flex;
                align-items: center;
                gap: 1rem;
                flex-wrap: wrap;
            }
            .hero-cta {
                display: inline-flex;
                align-items: center;
                gap: 0.5rem;
                padding: 0.82rem 1.55rem;
                background: linear-gradient(135deg, #7657E8 0%, #6342D8 100%);
                color: #FFFFFF !important;
                font-size: 0.96rem;
                font-weight: 600;
                border-radius: 12px;
                text-decoration: none !important;
                box-shadow: 0 8px 20px rgba(118, 87, 232, 0.28);
                transition: transform 0.18s ease, box-shadow 0.18s ease;
            }
            .hero-cta:hover {
                transform: translateY(-2px);
                box-shadow: 0 10px 24px rgba(118, 87, 232, 0.36);
            }
            .hero-meta-note {
                font-size: 0.84rem;
                color: #777B87;
                font-weight: 500;
            }

            /* Hero Visual Preview Card */
            .hero-visual {
                position: relative;
                background: #FFFFFF;
                border: 1px solid #E9E8ED;
                border-radius: 18px;
                padding: 1.25rem 1.35rem;
                box-shadow: 0 16px 40px rgba(23, 35, 59, 0.07);
            }
            .hero-visual-top {
                display: flex;
                align-items: center;
                justify-content: space-between;
                padding-bottom: 0.85rem;
                border-bottom: 1px solid #E9E8ED;
                margin-bottom: 0.9rem;
            }
            .hero-dots {
                display: flex;
                gap: 6px;
            }
            .hero-dots span {
                width: 9px;
                height: 9px;
                border-radius: 50%;
                background: #E9E8ED;
                display: inline-block;
            }
            .hero-chip-row {
                display: flex;
                gap: 6px;
                flex-wrap: wrap;
            }
            .hero-chip {
                font-size: 0.72rem;
                font-weight: 600;
                padding: 0.22rem 0.6rem;
                border-radius: 9999px;
                background: #EEE9FF;
                color: #6342D8;
            }
            .hero-chip-neutral {
                background: #F8F7F4;
                color: #17233B;
                border: 1px solid #E9E8ED;
            }
            .hero-preview-subject {
                font-size: 0.85rem;
                font-weight: 600;
                color: #17233B;
                margin-bottom: 0.55rem;
            }
            .hero-preview-body {
                font-size: 0.83rem;
                line-height: 1.55;
                color: #777B87;
                margin: 0;
            }
            .hero-preview-footer {
                margin-top: 0.95rem;
                padding-top: 0.75rem;
                border-top: 1px dashed #E9E8ED;
                display: flex;
                justify-content: space-between;
                align-items: center;
                font-size: 0.75rem;
                color: #777B87;
            }

            /* Workspace Cards */
            .st-key-input_card, .st-key-output_card {
                background-color: #FFFFFF !important;
                border: 1px solid #E9E8ED !important;
                border-radius: 18px !important;
                padding: 1.45rem 1.55rem !important;
                box-shadow: 0 8px 28px rgba(23, 35, 59, 0.05) !important;
            }

            .panel-header {
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 0.5rem;
                margin-bottom: 0.35rem;
            }
            .panel-title {
                font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
                font-size: 1.18rem;
                font-weight: 700;
                color: #17233B;
                margin: 0;
                letter-spacing: -0.015em;
            }
            .panel-kicker {
                font-size: 0.76rem;
                font-weight: 600;
                color: #7657E8;
                background: #EEE9FF;
                padding: 0.22rem 0.62rem;
                border-radius: 9999px;
            }
            .panel-desc {
                font-size: 0.86rem;
                color: #777B87;
                margin: 0 0 0.85rem 0;
            }

            /* Field Labels */
            .stTextInput label, .stTextArea label, .stSelectbox label, .stRadio label {
                font-size: 0.84rem !important;
                font-weight: 600 !important;
                color: #17233B !important;
            }

            /* Text Inputs, TextAreas & Selectboxes */
            .stTextInput input, .stTextArea textarea {
                background-color: #FCFBF9 !important;
                border: 1px solid #E9E8ED !important;
                border-radius: 10px !important;
                color: #202124 !important;
                font-size: 0.92rem !important;
                transition: border-color 0.16s ease, box-shadow 0.16s ease, background-color 0.16s ease !important;
            }
            .stTextInput input:focus, .stTextArea textarea:focus {
                background-color: #FFFFFF !important;
                border-color: #7657E8 !important;
                box-shadow: 0 0 0 3px rgba(118, 87, 232, 0.14) !important;
            }
            .stSelectbox [data-baseweb="select"] > div {
                background-color: #FCFBF9 !important;
                border: 1px solid #E9E8ED !important;
                border-radius: 10px !important;
                color: #202124 !important;
            }
            .stSelectbox [data-baseweb="select"] > div:focus-within {
                border-color: #7657E8 !important;
                box-shadow: 0 0 0 3px rgba(118, 87, 232, 0.14) !important;
            }

            /* Output Writing Canvas */
            .st-key-output_editor textarea {
                background-color: #FCFBF9 !important;
                border: 1px solid #E9E8ED !important;
                border-radius: 12px !important;
                padding: 1rem 1.1rem !important;
                font-size: 0.95rem !important;
                line-height: 1.65 !important;
                color: #202124 !important;
            }
            .st-key-output_editor textarea:focus {
                background-color: #FFFFFF !important;
            }

            /* Segmented Mode Selector (React Aria + BaseWeb compatible) */
            .st-key-settings_mode [role="radiogroup"] {
                display: grid !important;
                grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
                gap: 6px !important;
                background: #F4F3F0 !important;
                padding: 4px !important;
                border-radius: 11px !important;
                border: 1px solid #E9E8ED !important;
                width: 100% !important;
            }
            .st-key-settings_mode [role="radiogroup"] > div,
            .st-key-tone [role="radiogroup"] > div,
            .st-key-length [role="radiogroup"] > div {
                margin: 0 !important;
                padding: 0 !important;
            }
            .st-key-settings_mode label[data-testid="stRadioOption"],
            .st-key-settings_mode label[data-baseweb="radio"] {
                margin: 0 !important;
                padding: 0.48rem 0.65rem !important;
                border-radius: 8px !important;
                width: 100% !important;
                display: flex !important;
                justify-content: center !important;
                align-items: center !important;
                transition: all 0.16s ease !important;
                cursor: pointer !important;
            }
            .st-key-settings_mode label[data-testid="stRadioOption"] > div > div:first-child,
            .st-key-settings_mode label[data-baseweb="radio"] > div:first-child {
                display: none !important;
            }
            .st-key-settings_mode label[data-testid="stRadioOption"] p,
            .st-key-settings_mode label[data-baseweb="radio"] p,
            .st-key-tone label[data-testid="stRadioOption"] p,
            .st-key-tone label[data-baseweb="radio"] p,
            .st-key-length label[data-testid="stRadioOption"] p,
            .st-key-length label[data-baseweb="radio"] p {
                margin: 0 !important;
                font-size: 0.86rem !important;
                font-weight: 500 !important;
                color: #4A4E5A !important;
                white-space: nowrap !important;
            }
            .st-key-settings_mode label[data-testid="stRadioOption"][data-selected="true"],
            .st-key-settings_mode [data-selected="true"] > label[data-testid="stRadioOption"],
            .st-key-settings_mode label[data-baseweb="radio"]:has(input:checked) {
                background: #FFFFFF !important;
                box-shadow: 0 2px 8px rgba(23, 35, 59, 0.08) !important;
            }
            .st-key-settings_mode label[data-testid="stRadioOption"][data-selected="true"] p,
            .st-key-settings_mode [data-selected="true"] > label[data-testid="stRadioOption"] p,
            .st-key-settings_mode label[data-baseweb="radio"]:has(input:checked) p {
                color: #7657E8 !important;
                font-weight: 600 !important;
            }

            /* Modern Pill Controls for Tone & Length */
            .st-key-tone [role="radiogroup"] {
                display: flex !important;
                flex-wrap: wrap !important;
                gap: 8px !important;
            }
            .st-key-length [role="radiogroup"] {
                display: grid !important;
                grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
                gap: 8px !important;
                width: 100% !important;
            }
            .st-key-tone label[data-testid="stRadioOption"],
            .st-key-length label[data-testid="stRadioOption"],
            .st-key-tone label[data-baseweb="radio"],
            .st-key-length label[data-baseweb="radio"] {
                margin: 0 !important;
                padding: 0.44rem 0.92rem !important;
                border-radius: 9999px !important;
                border: 1px solid #E9E8ED !important;
                background: #FFFFFF !important;
                display: flex !important;
                justify-content: center !important;
                align-items: center !important;
                cursor: pointer !important;
                transition: all 0.16s ease !important;
            }
            .st-key-length label[data-testid="stRadioOption"],
            .st-key-length label[data-baseweb="radio"] {
                width: 100% !important;
            }
            .st-key-tone label[data-testid="stRadioOption"] > div > div:first-child,
            .st-key-length label[data-testid="stRadioOption"] > div > div:first-child,
            .st-key-tone label[data-baseweb="radio"] > div:first-child,
            .st-key-length label[data-baseweb="radio"] > div:first-child {
                display: none !important;
            }
            .st-key-tone label[data-testid="stRadioOption"]:hover,
            .st-key-length label[data-testid="stRadioOption"]:hover,
            .st-key-tone label[data-baseweb="radio"]:hover,
            .st-key-length label[data-baseweb="radio"]:hover {
                border-color: #7657E8 !important;
                background: #FAF8FF !important;
                transform: translateY(-1px);
            }
            .st-key-tone label[data-testid="stRadioOption"][data-selected="true"],
            .st-key-tone [data-selected="true"] > label[data-testid="stRadioOption"],
            .st-key-length label[data-testid="stRadioOption"][data-selected="true"],
            .st-key-length [data-selected="true"] > label[data-testid="stRadioOption"],
            .st-key-tone label[data-baseweb="radio"]:has(input:checked),
            .st-key-length label[data-baseweb="radio"]:has(input:checked) {
                background: #EEE9FF !important;
                border: 1.5px solid #7657E8 !important;
                box-shadow: 0 2px 10px rgba(118, 87, 232, 0.16) !important;
            }
            .st-key-tone label[data-testid="stRadioOption"][data-selected="true"] p,
            .st-key-tone [data-selected="true"] > label[data-testid="stRadioOption"] p,
            .st-key-length label[data-testid="stRadioOption"][data-selected="true"] p,
            .st-key-length [data-selected="true"] > label[data-testid="stRadioOption"] p,
            .st-key-tone label[data-baseweb="radio"]:has(input:checked) p,
            .st-key-length label[data-baseweb="radio"]:has(input:checked) p {
                color: #5F3FD9 !important;
                font-weight: 600 !important;
            }

            /* Buttons */
            .st-key-generate_btn button {
                background: linear-gradient(135deg, #7657E8 0%, #6241D8 100%) !important;
                color: #FFFFFF !important;
                border: none !important;
                border-radius: 12px !important;
                height: 46px !important;
                font-size: 0.96rem !important;
                font-weight: 600 !important;
                box-shadow: 0 6px 18px rgba(118, 87, 232, 0.28) !important;
                transition: transform 0.18s ease, box-shadow 0.18s ease !important;
            }
            .st-key-generate_btn button:hover {
                transform: translateY(-1px) !important;
                box-shadow: 0 10px 24px rgba(118, 87, 232, 0.36) !important;
            }
            .st-key-analyse_btn button {
                background: #F6F4FF !important;
                color: #5F3FD9 !important;
                border: 1px solid #DCD4FF !important;
                border-radius: 10px !important;
                height: 40px !important;
                font-weight: 600 !important;
                transition: all 0.16s ease !important;
            }
            .st-key-analyse_btn button:hover {
                background: #EEE9FF !important;
                border-color: #7657E8 !important;
            }
            .st-key-regen_btn button {
                background: #FFFFFF !important;
                color: #17233B !important;
                border: 1px solid #E9E8ED !important;
                border-radius: 10px !important;
                height: 40px !important;
                font-weight: 600 !important;
                transition: all 0.18s ease !important;
            }
            .st-key-regen_btn button:hover {
                border-color: #7657E8 !important;
                color: #7657E8 !important;
                background: #FAF8FF !important;
                transform: translateY(-1px);
            }

            /* Metadata & Empty Canvas */
            .meta-bar {
                display: flex;
                flex-wrap: wrap;
                align-items: center;
                gap: 6px;
                margin-bottom: 0.65rem;
            }
            .meta-chip {
                font-size: 0.76rem;
                font-weight: 600;
                padding: 0.24rem 0.65rem;
                border-radius: 9999px;
                background: #F8F7F4;
                color: #17233B;
                border: 1px solid #E9E8ED;
            }
            .meta-chip-accent {
                background: #EEE9FF;
                color: #5F3FD9;
                border-color: #DDD4FF;
            }
            .ai-reason-box {
                background: #FAF8FF;
                border: 1px solid #E3DAFF;
                border-left: 3px solid #7657E8;
                border-radius: 10px;
                padding: 0.65rem 0.85rem;
                font-size: 0.84rem;
                color: #202124;
                line-height: 1.48;
                margin: 0.45rem 0 0.75rem 0;
            }
            .empty-canvas {
                background: #FCFBF9;
                border: 1.5px dashed #DFDDE6;
                border-radius: 14px;
                padding: 3.1rem 1.5rem;
                text-align: center;
                margin-top: 0.6rem;
            }
            .empty-canvas-icon {
                width: 48px;
                height: 48px;
                border-radius: 14px;
                background: #EEE9FF;
                color: #7657E8;
                display: inline-flex;
                align-items: center;
                justify-content: center;
                font-size: 1.35rem;
                margin-bottom: 0.85rem;
            }
            .empty-canvas-title {
                font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
                font-size: 1.05rem;
                font-weight: 700;
                color: #17233B;
                margin: 0 0 0.35rem 0;
            }
            .empty-canvas-sub {
                font-size: 0.88rem;
                color: #777B87;
                max-width: 340px;
                margin: 0 auto;
                line-height: 1.5;
            }
            .count-bar {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-top: 0.5rem;
                font-size: 0.8rem;
                color: #777B87;
            }

            /* Footer */
            .saas-footer {
                margin-top: 2.5rem;
                padding-top: 1.25rem;
                border-top: 1px solid #E9E8ED;
                display: flex;
                justify-content: space-between;
                align-items: center;
                flex-wrap: wrap;
                gap: 0.75rem;
                font-size: 0.82rem;
                color: #777B87;
            }

            /* Mobile Responsive Adjustments */
            @media (max-width: 768px) {
                .block-container {
                    padding-left: 1rem !important;
                    padding-right: 1rem !important;
                    padding-top: 0.75rem !important;
                }
                .saas-nav-links {
                    display: none !important;
                }
                .saas-hero {
                    grid-template-columns: 1fr !important;
                    gap: 1.5rem !important;
                    padding: 0.75rem 0 1.5rem 0 !important;
                }
                .st-key-input_card, .st-key-output_card {
                    padding: 1.1rem 1rem !important;
                }
                .st-key-settings_mode label[data-testid="stRadioOption"] p,
                .st-key-settings_mode label[data-baseweb="radio"] p {
                    font-size: 0.80rem !important;
                }
                .st-key-length label[data-testid="stRadioOption"],
                .st-key-length label[data-baseweb="radio"] {
                    padding: 0.42rem 0.4rem !important;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_navbar(api_configured: bool, model_name: str) -> None:
    """Render clean top SaaS navigation bar with SVG logo and status pill."""
    dot_cls = "status-dot-ok" if api_configured else "status-dot-warn"
    status_label = f"Gemini ready · {model_name}" if api_configured else "API key needed"
    st.markdown(
        f"""
        <nav class="saas-nav">
            <a class="saas-brand" href="#top">
                <span class="saas-logo">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M12 3l1.9 4.6L18.5 9.5l-4.6 1.9L12 16l-1.9-4.6L5.5 9.5l4.6-1.9L12 3z"/>
                        <path d="M5 19h14"/>
                    </svg>
                </span>
                <span class="saas-brand-text">AI Email &amp; Message Generator</span>
            </a>
            <div class="saas-nav-right">
                <a class="saas-nav-link saas-nav-links" href="#generator">Workspace</a>
                <span class="status-pill"><span class="{dot_cls}"></span>{status_label}</span>
            </div>
        </nav>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    """Render the homepage hero section with headline, CTA, and AI writing preview."""
    st.markdown(
        """
        <section class="saas-hero" id="top">
            <div>
                <div class="hero-badge">✦ AI-Powered Writing Assistant</div>
                <h1 class="hero-title">Words that work.<br/><span class="hero-title-accent">Messages that connect.</span></h1>
                <p class="hero-subtitle">
                    Create thoughtful emails and messages in seconds with the power of AI.
                    Auto-detect the right format, tone, and length—then refine and copy in one click.
                </p>
                <div class="hero-actions">
                    <a class="hero-cta" href="#generator">Start Writing →</a>
                    <span class="hero-meta-note">6 formats · 5 tones · Auto Detect or Manual</span>
                </div>
            </div>
            <div class="hero-visual">
                <div class="hero-visual-top">
                    <div class="hero-dots"><span></span><span></span><span></span></div>
                    <div class="hero-chip-row">
                        <span class="hero-chip">Auto Detect (AI)</span>
                        <span class="hero-chip hero-chip-neutral">Professional Email</span>
                        <span class="hero-chip hero-chip-neutral">Medium</span>
                    </div>
                </div>
                <div class="hero-preview-subject">Subject: Follow-up on Project Milestone &amp; Next Steps</div>
                <p class="hero-preview-body">
                    Hi Dr. Sharma,<br/><br/>
                    I hope you are doing well. I wanted to share a brief update that 80% of the
                    implementation is complete and ready for review ahead of Friday's deadline.
                </p>
                <div class="hero-preview-footer">
                    <span>✦ Drafted cleanly with Gemini</span>
                    <span>Copy · Edit · Regenerate</span>
                </div>
            </div>
        </section>
        <div id="generator"></div>
        """,
        unsafe_allow_html=True,
    )


def render_footer(api_configured: bool, model_name: str) -> None:
    """Render a minimal, clean SaaS footer."""
    status_text = "API key configured securely" if api_configured else "API key not configured (.env or Streamlit Secrets)"
    st.markdown(
        f"""
        <div class="saas-footer">
            <span><strong>AI Email &amp; Message Generator</strong> · Write better messages in seconds with AI.</span>
            <span>Powered by Google Gemini (<code>{model_name}</code>) · {status_text}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Main entry point for the Streamlit application."""
    st.set_page_config(
        page_title="AI Email & Message Generator",
        page_icon="✉️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    init_session_state()
    apply_pending_widget_sync()
    apply_custom_styles()

    api_key, model_name = get_gemini_config()
    api_configured = is_api_key_configured(api_key)

    # Top navigation bar and hero section
    render_navbar(api_configured, model_name)
    render_hero()

    # Compute input signature from session state to detect input edits without keystroke API calls.
    current_state_signature = build_input_signature(
        purpose=st.session_state.get("purpose_input", ""),
        recipient=st.session_state.get("recipient_input", ""),
        subject=st.session_state.get("subject_input", ""),
        important_points=st.session_state.get("important_points_input", ""),
    )

    # Main two-column responsive SaaS workspace (stacks vertically on mobile)
    input_col, output_col = st.columns([1.02, 1.08], gap="large")

    # Left Panel: Input & Configuration Card
    with input_col:
        with st.container(border=True, key="input_card"):
            st.markdown(
                """
                <div class="panel-header">
                    <h2 class="panel-title">Compose Message</h2>
                    <span class="panel-kicker">Step 1 · Inputs</span>
                </div>
                <p class="panel-desc">Choose Auto Detect or customise format, tone, and length manually.</p>
                """,
                unsafe_allow_html=True,
            )

            settings_mode = st.radio(
                "Writing Mode",
                options=MODE_OPTIONS,
                key="settings_mode",
                horizontal=True,
                help="Auto Detect analyses your message details with AI; Manual Settings gives full manual control.",
            )

            # Auto Detect action runs BEFORE the setting controls so widgets update cleanly on the same run.
            if settings_mode == MODE_AUTO:
                has_prior_analysis = st.session_state.get("analyzed_signature") is not None
                inputs_changed = (
                    has_prior_analysis
                    and current_state_signature != st.session_state.get("analyzed_signature")
                )
                analyse_label = (
                    "🔄 Re-analyse Message" if inputs_changed else "🔍 Analyse My Message"
                )

                if st.button(analyse_label, key="analyse_btn", use_container_width=True):
                    purpose_for_analysis = st.session_state.get("purpose_input", "")
                    if not purpose_for_analysis.strip():
                        st.session_state["analysis_error"] = (
                            "Please enter **Purpose / Situation** before analysing."
                        )
                    else:
                        with st.spinner("Analysing intent, tone, and length..."):
                            analysis, err = analyze_message_inputs(
                                purpose=purpose_for_analysis,
                                recipient=st.session_state.get("recipient_input", ""),
                                subject=st.session_state.get("subject_input", ""),
                                important_points=st.session_state.get("important_points_input", ""),
                            )
                        if err:
                            st.session_state["analysis_error"] = err
                        elif analysis:
                            record_analysis_result(
                                analysis=analysis,
                                input_signature=current_state_signature,
                                sync_widgets_immediately=True,
                            )

                if st.session_state.get("analysis_error"):
                    st.error(st.session_state["analysis_error"])

            generation_type = st.selectbox(
                "Message or Email Type",
                options=GENERATION_TYPES,
                key="generation_type",
                help="Choose the format of your email or message.",
            )

            # Keep Recipient & Subject side-by-side cleanly when Subject is visible
            if settings_mode == MODE_AUTO or generation_type in EMAIL_TYPES:
                rec_col, subj_col = st.columns(2, gap="small")
                with rec_col:
                    recipient = st.text_input(
                        "Recipient (optional)",
                        key="recipient_input",
                        placeholder="e.g., Prof. Mehta, Alex",
                    )
                with subj_col:
                    subject = st.text_input(
                        "Subject (optional, for emails)",
                        key="subject_input",
                        placeholder="e.g., Assignment Extension",
                    )
            else:
                recipient = st.text_input(
                    "Recipient (optional)",
                    key="recipient_input",
                    placeholder="e.g., Prof. Mehta, Hiring Manager, Alex",
                )
                subject = st.session_state.get("subject_input", "")

            purpose = st.text_area(
                "Purpose / Situation *",
                key="purpose_input",
                height=120,
                placeholder=(
                    "Describe why you are writing this message. e.g., Ask my professor for a "
                    "two-day extension on the AI project report due to a family emergency."
                ),
            )

            important_points = st.text_area(
                "Important Points to Include (optional)",
                key="important_points_input",
                height=86,
                placeholder=(
                    "Key facts or details to include, e.g., Completed 80% of the work; can submit by Friday."
                ),
            )

            tone = st.radio(
                "Tone",
                options=TONE_OPTIONS,
                key="tone",
                horizontal=True,
                help="Select the writing style and attitude.",
            )

            length = st.radio(
                "Length",
                options=LENGTH_OPTIONS,
                key="length",
                horizontal=True,
            )

            if settings_mode == MODE_AUTO and st.session_state.get("analysis_explanation"):
                explanation_html = st.session_state["analysis_explanation"].replace("<", "&lt;").replace(">", "&gt;")
                st.markdown(
                    f'<div class="ai-reason-box"><strong>🤖 AI Detection:</strong> {explanation_html}</div>',
                    unsafe_allow_html=True,
                )
                analyzed_sig = st.session_state.get("analyzed_signature")
                analyzed_vals = st.session_state.get("analyzed_settings")
                if analyzed_sig is not None and current_state_signature != analyzed_sig:
                    st.warning(
                        "Inputs changed since last analysis. Click **Re-analyse Message** or **Generate with AI** to refresh.",
                        icon="📝",
                    )
                elif analyzed_vals and (generation_type, tone, length) != analyzed_vals:
                    st.caption("✏️ Customised from AI suggestion — your selection will be used.")

            generate_clicked = st.button(
                "✨ Generate with AI",
                key="generate_btn",
                type="primary",
                use_container_width=True,
            )

            current_signature = build_input_signature(
                purpose=purpose,
                recipient=recipient,
                subject=subject,
                important_points=important_points,
            )

            current_params = {
                "generation_type": generation_type,
                "tone": tone,
                "length": length,
                "recipient": recipient,
                "subject": subject,
                "purpose": purpose,
                "important_points": important_points,
            }

            if generate_clicked:
                if not purpose.strip():
                    st.warning("Please enter the **Purpose / Situation** before generating.")
                else:
                    gen_params, needs_rerun, analysis_err = resolve_params_with_auto_detect(
                        base_params=current_params,
                        settings_mode=settings_mode,
                        current_signature=current_signature,
                    )

                    if analysis_err:
                        st.session_state["last_error"] = analysis_err
                    elif gen_params is not None:
                        with st.spinner("Crafting your message with Gemini..."):
                            result_text, error_msg = generate_message(gen_params)

                        if error_msg:
                            st.session_state["last_error"] = error_msg
                        else:
                            st.session_state["last_error"] = None
                            st.session_state["last_params"] = gen_params
                            st.session_state["generated_text"] = result_text
                            # Safe to update output_editor here because the widget is in output_col.
                            st.session_state["output_editor"] = result_text

                    if needs_rerun:
                        st.rerun()

    # Right Panel: Output Writing Canvas Card
    with output_col:
        with st.container(border=True, key="output_card"):
            st.markdown(
                """
                <div class="panel-header">
                    <h2 class="panel-title">Writing Canvas</h2>
                    <span class="panel-kicker">Step 2 · Refine &amp; Copy</span>
                </div>
                <p class="panel-desc">Edit the generated draft directly, copy it, or regenerate a fresh take.</p>
                """,
                unsafe_allow_html=True,
            )

            # Handle deferred Regenerate action BEFORE rendering the text_area widget
            if st.session_state.pop("regenerate_requested", False):
                regen_base = (
                    current_params
                    if purpose.strip()
                    else st.session_state.get("last_params")
                )
                regen_params = None
                needs_rerun = False
                analysis_err = None

                if regen_base is not None:
                    regen_params, needs_rerun, analysis_err = resolve_params_with_auto_detect(
                        base_params=regen_base,
                        settings_mode=settings_mode,
                        current_signature=current_signature,
                    )

                if analysis_err:
                    st.session_state["last_error"] = analysis_err
                elif regen_params:
                    with st.spinner("Regenerating a fresh version..."):
                        result_text, error_msg = generate_message(regen_params)

                    if error_msg:
                        st.session_state["last_error"] = error_msg
                    else:
                        st.session_state["last_error"] = None
                        st.session_state["last_params"] = regen_params
                        st.session_state["generated_text"] = result_text
                        st.session_state["output_editor"] = result_text

                if needs_rerun:
                    st.rerun()

            if st.session_state.get("last_error"):
                st.error(st.session_state["last_error"])

            if st.session_state.get("generated_text") and st.session_state.get("last_params"):
                used_params = st.session_state["last_params"]
                st.markdown(
                    f"""
                    <div class="meta-bar">
                        <span class="meta-chip meta-chip-accent">{used_params['generation_type']}</span>
                        <span class="meta-chip">Tone: {used_params['tone']}</span>
                        <span class="meta-chip">Length: {used_params['length']}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(
                    "Generated with: "
                    + format_output_metadata(
                        used_params["generation_type"],
                        used_params["tone"],
                        used_params["length"],
                    )
                )
                if (generation_type, tone, length) != (
                    used_params["generation_type"],
                    used_params["tone"],
                    used_params["length"],
                ):
                    st.caption(
                        "Selection updated to "
                        + format_output_metadata(generation_type, tone, length)
                        + " — click **Generate with AI** or **Regenerate** to apply."
                    )

                edited_text = st.text_area(
                    "Editable Output",
                    key="output_editor",
                    height=340,
                    label_visibility="collapsed",
                )

                copy_col, regen_col = st.columns(2, gap="small")
                with copy_col:
                    render_copy_button(edited_text)
                with regen_col:
                    if st.button("🔄 Regenerate", key="regen_btn", use_container_width=True):
                        st.session_state["regenerate_requested"] = True
                        st.rerun()

                word_count = len(edited_text.split()) if edited_text.strip() else 0
                st.markdown(
                    f"""
                    <div class="count-bar">
                        <span>Ready to review and copy</span>
                        <span>Words: <strong>{word_count}</strong> &nbsp;·&nbsp; Characters: <strong>{len(edited_text)}</strong></span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="meta-bar">
                        <span class="meta-chip meta-chip-accent">{generation_type}</span>
                        <span class="meta-chip">Tone: {tone}</span>
                        <span class="meta-chip">Length: {length}</span>
                    </div>
                    <div class="empty-canvas">
                        <div class="empty-canvas-icon">✦</div>
                        <p class="empty-canvas-title">Your AI writing canvas is ready</p>
                        <p class="empty-canvas-sub">
                            Describe your purpose on the left and click <strong>Generate with AI</strong>
                            to craft an editable, ready-to-send draft here.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    render_footer(api_configured, model_name)


if __name__ == "__main__":
    main()
