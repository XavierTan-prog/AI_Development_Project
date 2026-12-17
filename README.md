# PromptPop: an AI-made quiz game (Capstone Project)

> **Usage of AI Disclaimer:**
> This project is created through the use of Anthropic Claude and also runs AI models from Groq during the runtime of the application / game.

## Contents

1. [Name of project and what this project about](#section-1-name-of-project-and-what-this-project-about)
2. [Problem Statement](#section-2-problem-statement)
3. [Technology Stack](#section-3-technology-stack)
4. [Setup Guide](#section-4-setup-guide)
5. [Usage Examples](#section-5-usage-examples)
6. [Known Limitations](#section-6-known-limitations)
7. [Future Improvements](#section-7-future-improvements)

---

## Section 1: Name of project and what this project about

- **Name of Project:** PromptPop
- **Target Audience:** Primary school to University level students

This project is a Web-based game that is about making quiz questions through the use of a LLM model that tests player knowledge on different subjects like Mathematics, Science, etc. The aim is to help users to be able to understand and test their knowledge of a variety of subjects.

---

## Section 2: Problem Statement

Students preparing for tests or exams often seek additional support in assessing their understanding of specific topics. However, existing study materials may not always provide sufficient practice questions or cater to different levels of difficulty.
Therefore, there is a need for an AI-powered application that generates customised quiz questions across various topics and difficulty levels, allowing students to effectively test their knowledge, identify areas for improvement, and reinforce their learning.

---

## Section 3: Technology Stack

- **Language used:** Python
- **AI API used:** Groq REST API

From `requirements.txt`:

| Library | Version | Used for |
|---|---|---|
| Flask | 3.0.3 | web app |
| groq | 1.7.0 | AI requests |
| pydantic | 2.14.4 | checking the AI's output |
| python-dotenv | 1.2.4 | settings |
| gunicorn | 27.0.1 | web server in Docker |
| pytest | 9.2.0 | tests |

---

## Section 4: Setup Guide

PromptPop can be run in two ways: with **Docker** (recommended, to just run and play it) or directly with **Flask** (to change the code and run the tests). Both start with steps 4.1 and 4.2.

Commands are shown for **Windows (PowerShell)**. Where macOS or Linux is different, its command follows underneath.

### 4.1 Get the code and create your `.env` file

1. Download the project from GitHub, using [Git](https://git-scm.com/downloads), or choose **Code → Download ZIP** on the [repository page](https://github.com/XavierTan-prog/AI_Development_Project) and unzip it:

   ```powershell
   git clone https://github.com/XavierTan-prog/AI_Development_Project.git
   cd AI_Development_Project
   ```

2. Copy the example settings file to a new file called `.env`:

   ```powershell
   Copy-Item .env.example .env
   ```

   macOS / Linux:

   ```bash
   cp .env.example .env
   ```

3. Open `.env` in a text editor and fill in the values:

   | Setting | What to put |
   |---|---|
   | `GROQ_API_KEY` | Your API key from [console.groq.com](https://console.groq.com), under **API Keys** |
   | `GROQ_MODEL` | The main AI model, tried first: `qwen/qwen3.8-27b` |
   | `GROQ_BACKUP_MODELS` | Backup models, tried in order if the main one fails: `openai/gpt-oss-20b,openai/gpt-oss-120b` (already filled in) |
   | `SECRET_KEY` | A long random string, which keeps players' games secure. With Python installed, make one with the command below; otherwise any long random mix of letters and numbers works |

   ```powershell
   python -c "import secrets; print(secrets.token_hex(32))"
   ```

   macOS / Linux:

   ```bash
   python3 -c "import secrets; print(secrets.token_hex(32))"
   ```

> **Never commit or share your `.env` file**: it contains your API key. It is already listed in `.gitignore`, so Git ignores it.

### 4.2 Choose how to run it

| | Docker way (recommended) | Flask way |
|---|---|---|
| **Best for** | Just running and playing PromptPop | Changing the code and running the tests |
| **You need** | [Docker Desktop](https://www.docker.com/products/docker-desktop/) | [Python 3.15](https://www.python.org/downloads/) |
| **Start with** | `docker compose up --build` | `flask --app app run --debug` |
| **Server** | gunicorn, as it would run for real | Flask's development server, which restarts when you save a file |

### 4.3 Option A: Run with Docker

1. Start **Docker Desktop** and wait until it shows that Docker is running.
2. From the project folder, build and start PromptPop. The first time takes a minute or two:

   ```powershell
   docker compose up --build
   ```

3. Open **http://localhost:5000** in your browser.
4. Optional check: in a second terminal, this should show the container as **healthy**:

   ```powershell
   docker compose ps
   ```

5. To stop PromptPop:

   ```powershell
   docker compose down
   ```

These commands are the same on Windows, macOS and Linux.

Good to know:

- After changing any code, run `docker compose up --build` again so Docker rebuilds the image.
- `docker compose logs -f` shows the server's output (press Ctrl+C to stop watching).
- The attempt log is still written to the `logs/` folder on your computer.

### 4.4 Option B: Run with Flask

1. Create and activate a virtual environment, which keeps the project's libraries separate from the rest of your computer:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   macOS / Linux:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install the libraries:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Start PromptPop:

   ```powershell
   flask --app app run --debug
   ```

4. Open **http://127.0.0.1:5000** in your browser. Press **Ctrl+C** in the terminal to stop it.

The next time, you only need to activate the virtual environment (step 1's second command) and run step 3.

### 4.5 Optional extras (Flask way)

Run these with the virtual environment active:

| Command | What it does |
|---|---|
| `pytest` | Runs the 289 automated tests. They use a fake AI, so they need no internet connection and no Groq tokens |
| `python -m app.quiz_generator "Volcanoes" easy` | Makes a quiz in the terminal, without the website |
| `python scripts/summarise_logs.py` | Shows how reliable the AI has been and how many tokens it has used |

The browser tests in `tests/test_browser.py` are skipped unless Playwright is installed. To run them:

```powershell
pip install playwright
python -m playwright install chromium
pytest tests/test_browser.py
```

### 4.6 Troubleshooting

| Problem | Fix |
|---|---|
| "running scripts is disabled on this system" when activating the virtual environment (Windows) | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate it again |
| "flask is not recognized" or "command not found: flask" | The virtual environment isn't active. Activate it again (4.4, step 1) |
| Docker says it "cannot connect", or mentions a "pipe" or "docker daemon" | Docker Desktop isn't running. Start it and wait until it's ready |
| "Port 5000 is already in use" / "address already in use" | Another copy of PromptPop is running. Stop it with `docker compose down` or Ctrl+C. On macOS, the AirPlay Receiver can also use port 5000: turn it off in System Settings → General → AirDrop & Handoff |
| A warning that "SECRET_KEY isn't set" | Add `SECRET_KEY` to your `.env` file (4.1, step 3) |
| Every quiz says it comes from PromptPop's own question bank | The AI request failed. Check `GROQ_API_KEY` and `GROQ_MODEL` in `.env`, then run `python scripts/summarise_logs.py` to see why |

---

## Section 5: Usage Examples

**User's input:** The user inputs are from clicking a button from the main page of the topic of their choice and the level at which the topic being tested should be at. (Can be found from the Screenshots folder or from the website's topic and levels pages).

**Application's Output:** The user would see that once they have picked their topic and difficulty level, there is a loading circle showing the generation of the quizes. During this time, the prompt is being crafted and sent to the AI model to generate the quiz. The users will then see a page with a quiz question with 4 options to choose from and a results page that will show the quiz results. (Can be found from the Screenshots folder or from the website's quiz and results pages).

<img src="screenshots/Topic page.png" alt="User Input" width="40%"> <img src="screenshots/Quiz page.png" alt="Application Output" width="40%">

---

## Section 6: Known Limitations

1. It does not handle topics well when the token limit is reached, retries used up, invalid quizzes or a missing key as it will just pull from a question bank of "General Knowledge". Preset topics fall back to their own pool. Only custom topics get General Knowledge

2. Groq's free account allows 1,000 output tokens a minute for the model `qwen/qwen3.8-27b`. A Hard quiz writes about 1,000–2,400, so after one Hard quiz the next attempt is often refused and the player gets the question bank instead. To soften this, PromptPop switches to backup models (`openai/gpt-oss-20b`, then `openai/gpt-oss-120b`), which Groq limits separately, before using the question bank.

3. The AI's answer key can be wrong. In one Hard maths quiz, the explanation worked out 9, but the marked answer was −9. The checks verify the quiz's structure, not whether the answers are correct.

4. Games live in memory. A server restart clears games in progress, and that's why Docker runs exactly one worker.
---

## Section 7: Future Improvements
1. Addition of high scores into the website for better game feel. Would probably have usage with SQLite to store details.
2. Adding in more specific filters like "Primary school level", etc. This is to help scope down better for students to levels more fitting for the education level that they are currently at and they could have "Easy, Medium or Hard" for their level.
