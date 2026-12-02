# AI Email & Message Generator

Write better messages in seconds with AI.

**AI Email & Message Generator** is a beginner-friendly Generative AI web application built with **Python**, **Streamlit**, Google's official **`google-genai` Python SDK**, and **python-dotenv**. It helps you draft clear, natural, and well-structured emails and messages tailored to your chosen format, tone, and length.

---

## Features

- **Two Operating Modes**
  - **Auto Detect (AI)** *(default)*: Analyses your message details with Gemini structured JSON output to choose the best Generation Type, Tone, and Length—complete with a short explanation—while keeping all three settings editable.
  - **Manual Settings**: Lets you independently pick Generation Type, Tone, and Length without AI overrides.
- **6 Generation Types**
  - Professional Email
  - Formal Email
  - WhatsApp Message
  - Casual Message
  - Apology Message
  - Follow-up Message
- **Customizable Inputs**
  - Recipient (optional)
  - Subject (for email formats)
  - Purpose / Situation (required)
  - Important points to include (optional)
  - Tone: `Professional`, `Formal`, `Friendly`, `Persuasive`, `Apologetic`
  - Length: `Short`, `Medium`, `Detailed`
- **Editable Output & Actions**
  - Edit the generated draft directly in a text area
  - One-click **Copy** button
  - **Regenerate** button for a fresh draft
- **Safe & Reliable**
  - Loads `GEMINI_API_KEY` and `GEMINI_MODEL` securely from `.env`
  - Validates required inputs and displays friendly error messages for missing keys, invalid keys, quota limits, network errors, and API issues

---

## Model Note

The default model is set to **`gemini-3.5-flash-lite`** (with **`gemini-3.8-flash`** also supported). Google deprecated `gemini-2.5-flash` and routes legacy requests to `gemini-3.5-flash-lite` as of December 1, 2026, so this project uses `gemini-3.5-flash-lite` directly as the recommended active Flash model.

---

## Project Structure

```text
ai-email-message-generato/
├── app.py              # Main Streamlit application and Google Gemini SDK integration
├── requirements.txt    # Python dependencies
├── .env.example        # Template for environment variables
├── .gitignore          # Files and folders excluded from Git (including .env)
└── README.md           # Project documentation and setup instructions
```

---

## Setup & Installation

### 1. Create and activate a virtual environment (recommended)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure your Google Gemini API key

1. Copy `.env.example` to `.env`:
   - **Windows (PowerShell):**
     ```powershell
     Copy-Item .env.example .env
     ```
   - **macOS / Linux:**
     ```bash
     cp .env.example .env
     ```
2. Open `.env` and replace `your_gemini_api_key` with your real Gemini API key from Google AI Studio:
   ```env
   GEMINI_API_KEY=your_real_gemini_api_key
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```

> **Security note:** Never commit your `.env` file or share your API key publicly. `.gitignore` is already configured to ignore `.env`.

---

## Run the Application

```bash
streamlit run app.py
```

Streamlit will start a local server and open the app in your browser (usually at `http://localhost:8501`).

---

## How to Use

1. In the left **sidebar**, choose **Auto Detect (AI)** *(default)* or **Manual Settings**.
2. In **Message Details**, enter the **Purpose / Situation** (required), along with optional **Recipient**, **Subject**, and **Important Points to Include**.
3. In **Auto Detect (AI)** mode, click **Analyse My Message** to preview and customize the AI-detected settings, or click **Generate Message** directly to auto-detect and generate in one step.
4. Review or edit the result in the **Generated Output** box, then click **Copy** or **Regenerate** as needed.
