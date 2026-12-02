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
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }}
        .copy-btn {{
            width: 100%;
            height: 38px;
            border: 1px solid rgba(49, 51, 63, 0.2);
            border-radius: 0.5rem;
            background-color: #ffffff;
            color: #31333f;
            font-size: 0.95rem;
            font-weight: 500;
            cursor: pointer;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }}
        .copy-btn:hover {{
            border-color: #ff4b4b;
            color: #ff4b4b;
        }}
        .copy-btn.copied {{
            background-color: #ecfdf5;
            border-color: #10b981;
            color: #065f46;
        }}
    </style>
    <button id="copyBtn" class="copy-btn" onclick="copyText()">📋 Copy</button>
    <script>
        function copyText() {{
            const text = {safe_text_json};
            const btn = document.getElementById("copyBtn");

            function showSuccess() {{
                btn.textContent = "✅ Copied!";
                btn.classList.add("copied");
                setTimeout(() => {{
                    btn.textContent = "📋 Copy";
                    btn.classList.remove("copied");
                }}, 2000);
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
    components.html(html_code, height=42)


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
    """Apply clean, minimal CSS to improve spacing and visual clarity."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 2rem;
                padding-bottom: 2rem;
                max-width: 1180px;
            }
            .app-subtitle {
                color: #5f6672;
                font-size: 1.08rem;
                margin-top: -0.5rem;
                margin-bottom: 1.5rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Main entry point for the Streamlit application."""
    st.set_page_config(
        page_title="AI Email & Message Generator",
        page_icon="✉️",
        layout="wide",
    )

    init_session_state()
    apply_pending_widget_sync()
    apply_custom_styles()

    # Header section
    st.title("✉️ AI Email & Message Generator")
    st.markdown(
        '<p class="app-subtitle">Write better messages in seconds with AI.</p>',
        unsafe_allow_html=True,
    )

    # Compute input signature from session state so the sidebar can detect input changes.
    sidebar_signature = build_input_signature(
        purpose=st.session_state.get("purpose_input", ""),
        recipient=st.session_state.get("recipient_input", ""),
        subject=st.session_state.get("subject_input", ""),
        important_points=st.session_state.get("important_points_input", ""),
    )

    # Sidebar controls for operating mode, message style, and configuration status
    with st.sidebar:
        st.header("⚙️ Message Settings")
        settings_mode = st.radio(
            "Mode",
            options=MODE_OPTIONS,
            key="settings_mode",
            help="Auto Detect analyses your message details with AI; Manual Settings gives full manual control.",
        )

        # Auto Detect controls run BEFORE the three setting widgets so analysis can update them cleanly.
        if settings_mode == MODE_AUTO:
            has_prior_analysis = st.session_state.get("analyzed_signature") is not None
            inputs_changed = (
                has_prior_analysis
                and sidebar_signature != st.session_state.get("analyzed_signature")
            )
            analyse_label = (
                "🔄 Re-analyse Message" if inputs_changed else "🔍 Analyse My Message"
            )

            if st.button(analyse_label, use_container_width=True):
                purpose_for_analysis = st.session_state.get("purpose_input", "")
                if not purpose_for_analysis.strip():
                    st.session_state["analysis_error"] = (
                        "Please enter **Purpose / Situation** in Message Details before analysing."
                    )
                else:
                    with st.spinner("Analysing your message..."):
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
                            input_signature=sidebar_signature,
                            sync_widgets_immediately=True,
                        )

            if st.session_state.get("analysis_error"):
                st.error(st.session_state["analysis_error"])

        generation_type = st.selectbox(
            "Generation Type",
            options=GENERATION_TYPES,
            key="generation_type",
            help="Choose the format of your email or message.",
        )
        tone = st.selectbox(
            "Tone",
            options=TONE_OPTIONS,
            key="tone",
            help="Select the writing style and attitude.",
        )
        length = st.radio(
            "Length",
            options=LENGTH_OPTIONS,
            key="length",
            horizontal=True,
        )

        if settings_mode == MODE_AUTO:
            if st.session_state.get("analysis_explanation"):
                st.info(st.session_state["analysis_explanation"], icon="🤖")
                analyzed_sig = st.session_state.get("analyzed_signature")
                analyzed_vals = st.session_state.get("analyzed_settings")
                if analyzed_sig is not None and sidebar_signature != analyzed_sig:
                    st.warning(
                        "Message details changed since last analysis. Click **Re-analyse Message** "
                        "or **Generate Message** to refresh AI suggestions.",
                        icon="📝",
                    )
                elif analyzed_vals and (generation_type, tone, length) != analyzed_vals:
                    st.caption("✏️ Customised from AI suggestion — your edits will be used.")
            else:
                st.caption(
                    "Click **Analyse My Message** to preview AI-detected settings, "
                    "or click **Generate Message** directly."
                )

        st.divider()
        st.subheader("Quick Guide")
        if settings_mode == MODE_AUTO:
            st.markdown(
                "1. Enter your **Purpose / Situation** and optional details.\n"
                "2. Click **Analyse My Message** (or **Generate Message** directly).\n"
                "3. Fine-tune any detected setting if needed, then copy or regenerate."
            )
        else:
            st.markdown(
                "1. Pick the **Generation Type**, **Tone**, and **Length**.\n"
                "2. Describe your **Purpose / Situation**.\n"
                "3. Click **Generate Message**, then edit or copy your draft."
            )

        # Show configuration status without ever revealing the API key
        api_key, model_name = get_gemini_config()
        st.divider()
        st.caption(f"Model: `{model_name}`")
        if is_api_key_configured(api_key):
            st.success("API key configured securely.", icon="🔒")
        else:
            st.warning("API key not configured (`.env` or Secrets).", icon="⚠️")

    # Main two-column responsive layout
    input_col, output_col = st.columns([1, 1.15], gap="large")

    # Left column: User inputs
    with input_col:
        st.subheader("📝 Message Details")

        recipient = st.text_input(
            "Recipient (optional)",
            key="recipient_input",
            placeholder="e.g., Prof. Mehta, Hiring Manager, Alex",
        )

        # In Auto Detect mode, always allow entering Subject so AI can consider it;
        # in Manual mode, show Subject specifically for email formats.
        subject = ""
        if settings_mode == MODE_AUTO or generation_type in EMAIL_TYPES:
            subject = st.text_input(
                "Subject (optional, for emails)",
                key="subject_input",
                placeholder="e.g., Request for Assignment Deadline Extension",
            )
        else:
            subject = st.session_state.get("subject_input", "")

        purpose = st.text_area(
            "Purpose / Situation *",
            key="purpose_input",
            height=130,
            placeholder=(
                "Describe why you are writing this message. "
                "e.g., Ask my professor for a two-day extension on the AI project report "
                "because I had a family emergency."
            ),
        )

        important_points = st.text_area(
            "Important Points to Include (optional)",
            key="important_points_input",
            height=100,
            placeholder=(
                "Add any key details, facts, or points you want mentioned. "
                "e.g., I have completed 80% of the implementation and can submit by Friday."
            ),
        )

        generate_clicked = st.button(
            "✨ Generate Message",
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
                    with st.spinner("Drafting your message..."):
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

    # Right column: Generated output, editor, Copy and Regenerate actions
    with output_col:
        st.subheader("📄 Generated Output")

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
                    "Sidebar settings updated to: "
                    + format_output_metadata(generation_type, tone, length)
                    + " — click **Generate Message** or **Regenerate** to apply."
                )

            # Editable text area bound to session_state["output_editor"]
            edited_text = st.text_area(
                "Edit your generated message below if needed:",
                key="output_editor",
                height=310,
            )

            # Action buttons row: Copy and Regenerate
            copy_col, regen_col = st.columns(2)
            with copy_col:
                render_copy_button(edited_text)
            with regen_col:
                if st.button("🔄 Regenerate", use_container_width=True):
                    st.session_state["regenerate_requested"] = True
                    st.rerun()

            word_count = len(edited_text.split()) if edited_text.strip() else 0
            st.caption(f"Words: {word_count} | Characters: {len(edited_text)}")
        else:
            st.caption(
                "Selected settings: "
                + format_output_metadata(generation_type, tone, length)
            )
            st.info(
                "Fill in the details on the left and click **Generate Message** "
                "to create your email or message."
            )


if __name__ == "__main__":
    main()
