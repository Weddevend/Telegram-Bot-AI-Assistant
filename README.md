# FileAI: a Telegram agent for documents and media files

INF 376 Natural Language Processing, final project, **track F (Agentic AI)**.

Send a file and describe the task in English. For example, "What is the late payment penalty in the
contract?", "Add up the three invoices and save the total to Word", "Compress the video". A LangGraph agent picks the
tools, checks its own answer and asks before it deletes anything.

## How it works

```mermaid
graph LR
    start([request]) --> agent
    agent -- tool calls --> tools --> agent
    agent -- delete_files --> confirm
    confirm -- yes --> tools
    confirm -- no --> agent
    agent -- draft answer --> review
    review -- FAIL, at most 2 times --> agent
    review -- PASS --> finish([answer and files])
```

- **agent**: the LLM chooses a tool or writes a draft answer.
- **tools**: runs the calls. An error goes back to the LLM as `{"ok": false, "error": "..."}`, so the agent can change the arguments. The same failing call is blocked after two attempts.
- **confirm**: stops the graph (`interrupt`) until the user presses Delete or Cancel in Telegram.
- **review**: the LLM compares the draft with the request and the log of tool calls. A rejected draft returns to the agent with the reason.
- Limits: 12 agent turns and 1100 seconds per request.

| Group | Tools |
|---|---|
| Find and read | `list_files`, `search_documents` (BM25 over PDF, DOCX and TXT), `read_document`, `summarize_text` |
| Documents | `create_document`, `extract_pdf_text`, `merge_pdfs`, `extract_pdf_pages`, `docx_to_pdf`, `pdf_to_docx` |
| Other | `calculate`, `delete_files` |
| Images | `compress_image`, `remove_background`, `images_to_pdf`, `remove_image_watermark` |
| Video and audio | `compress_video`, `extract_audio`, `transcribe_video` (local Whisper), `remove_video_watermark` |
| YouTube | `get_video_info` (oEmbed API), `download_youtube`, `get_subtitles` |

| File | Content |
|---|---|
| `fileai/agent.py`, `prompts.py` | the graph, its limits and trace; all prompts |
| `fileai/llm.py` | Gemini, Claude, OpenRouter or another OpenAI-compatible API |
| `fileai/tools.py`, `documents.py` | the tools; reading and BM25 search |
| `fileai/background.py`, `watermarks.py` | background and watermark removal |
| `fileai/bot.py`, `texts.py` | Telegram handlers; messages and buttons |
| `fileai/storage.py`, `postgres.py` | file IDs, names and limits; PostgreSQL storage |
| `evaluation/` | documents, tasks, checks, runs, report and the notebook |

## Project requirements

| Requirement | Where |
|---|---|
| At least 4 tools, 2 written by us | 23 tools; own document search, calculator, database listing, external API |
| A branch or loop | `confirm` branch, `review` loop |
| Tool errors do not crash the agent | `_tools` in `agent.py`, tests in `tests/test_graph.py` |
| 20 test tasks, half with 2+ tools | `evaluation/tasks.json` has 38 test tasks, 23 requiring 2+ tool calls, and 6 development tasks |
| Baseline, agent without the loop, full agent | `python -m evaluation.run`, setups `none`, `simple`, `full` |
| Solved tasks, steps, LLM calls | `results_table` in `evaluation/report.py` |
| Three complete traces and grouped errors | Sections 4 and 5 of the notebook include one failed trace and an audit of 34 events on 15 tasks. |
| Notebook with saved outputs | Open the notebook in the extracted project with a Python 3.12 kernel. |
| Presentation | The defense package includes nine slides and speaker notes. |

## Evaluation

The current release includes 44 English tasks, 18 synthetic files and 40 optional diagnostic cases.
The original benchmark included English and Russian inputs. Its recorded scores were 2/38, 36/38 and
37/38. These historical results do not estimate the score of the English revision. In T21 the
agent now writes an employee guide from an English leave policy. T28 requests an English summary.

Install the notebook dependencies with `python -m pip install -r requirements-eval.txt jupyterlab`.
Open `evaluation/final_project.ipynb` and use Run All to inspect the archived evidence offline.
The optional live demo requires a provider key and incurs API charges.

To collect new measurements with a configured model, use the command line.

```bash
python -m evaluation.run --split dev     # while you change prompts
python -m evaluation.run --split test    # once, at the end
python -m evaluation.diagnostics --limit 40   # optional follow-up, after all three setups
```

Every finished run is saved with its full trace in `evaluation/results/english/`. After a rate limit, the same command
continues where it stopped. An interrupted run does not count as a failure.

The offline notebook reads `evaluation/results/historical.jsonl`, a summary of the 114 original runs.
The three complete traces are in `evaluation/results/traces/`. The audit in `errors.csv` includes
intermediate decisions and repeated reviews. Keep it separate from the number of failed tasks.

One **step** is one tool call or one drafted answer, so the LLM without tools always makes 1 step. **LLM calls**
include the self-check and the calls inside `summarize_text`.

The documents are synthetic and the checks are automatic (regular expressions, page counts, file contents), so
read the failed answers too: a correct answer in an unexpected form can be marked as failed.

## Setup

Python 3.12 is recommended. The bot also needs FFmpeg, LibreOffice for DOCX to PDF, and Deno for YouTube.

**Windows (PowerShell)**

```powershell
winget install Gyan.FFmpeg DenoLand.Deno TheDocumentFoundation.LibreOffice
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

**macOS**

```bash
brew install python@3.12 ffmpeg deno && brew install --cask libreoffice
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env && chmod 600 .env
```

Fill in `.env`:

- `MODEL_NAME` and one key. The name decides the provider: `gemini-...` uses `GEMINI_API_KEY`, `claude-...` uses `ANTHROPIC_API_KEY`, names with a slash use `OPENROUTER_API_KEY`. The model must support tools. For another OpenAI-compatible provider set `LLM_BASE_URL` too.
- `TELEGRAM_BOT_TOKEN`: from BotFather.
- `ALLOWED_TELEGRAM_USER_ID`: your numeric ID for private use. Blank opens the bot to everyone in private chats.
- The bot uses English for menus, replies, progress updates and generated summaries.
- `STORAGE=local` keeps files in `storage/` and needs no database. `STORAGE=postgres` (default) uses `DATABASE_URL`; its role needs `CREATEDB`, because each user gets a separate database.

```bash
python -m fileai.doctor --online   # dependencies and tool support of the model
python -m pytest -q
python main.py
```

Whisper and rembg download their models on first use. Only one process can use a bot token at a time.

## Using the bot

1. Send a file. Press a button under it or write the task in your own words.
2. Several photos or files can be sent as one album with a caption.
3. Reply to an older file to work with it. `/files` lists stored files; tools accept names as well as IDs.
4. Deleting files from a chat request always needs a button press (or the word "yes"). A new request cancels the question.
5. `/reset` or "clear my database" deletes all your files and the chat memory at once, without the LLM.

## Privacy and limits

- Requests, file names, and the text that the agent reads or summarizes go to the LLM provider. Photos, video and audio are processed on your computer.
- Text inside documents is treated as data, never as instructions. Even if the model is deceived, files are not deleted without the user's confirmation.
- Files live for 24 hours (checked on requests and at startup), 500 MB per user. Telegram limits: 20 MB in, 49 MB out.
- The model never sees paths. Tools accept only file IDs or names of the same user. Commands run without a shell.
- No OCR: the bot says that a scan has no text. Encrypted PDFs and DOCX files with external links are rejected.
- Background removal uses BiRefNet-lite when about 8.5 GB of memory is free and ISNet otherwise (`BACKGROUND_MODEL=best` or `light` overrides this). Thin hair and transparent objects can still be imperfect.
- Watermark removal is for your own images. It finds only text marks and can leave traces.
- YouTube: single public videos up to 30 minutes, no DRM or login bypass. Download only what the rights holder allows.
- LangSmith tracing is off by default. When on, the bot sends only status and duration.
