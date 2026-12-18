# Verification record

## English edition

The English edition contains six development tasks and 38 test tasks. Each scripted reference
passed the grader, and each empty response failed. The notebook executed offline and verified
all 40 diagnostic references. Its model scores describe the original bilingual experiment.
No new paid model runs were used to test the translation.

On Windows with Python 3.12, 193 tests passed and nine were skipped. Eight require a disposable
PostgreSQL database and one requires a model download. Windows denied the symbolic link creation
required by `test_symlink_block` (error 1314), so that test failed before the assertion.

The following entries describe earlier builds.

## Earlier LangGraph version (18 December 2026)

Checked on Linux with Python 3.12:

- The automated suite passes, including the storage tests on a real PostgreSQL server, real FFmpeg, LibreOffice and pdf2docx conversions.
- For each of the 39 evaluation tasks a hand-written correct solution passes the checks and an empty answer fails them.
- The notebook runs from top to bottom against a local stand-in for the LLM API. Those outputs are not results and were not saved.

Not checked: a real LLM with the new graph, a live Telegram chat, Whisper, rembg, YouTube downloads, and a run on Windows.

The sections below describe the earlier LangChain AgentExecutor version. Its LangSmith traces do not show the new graph.

## Watermark processing checks (December 2026)

The local tests exercise automatic light and dark lettering detection, tilted text, PNG transparency, a fixed video overlay with one missing sample, and the no-detection case. The photo tests compare output pixels against synthetic clean references. The video tests decode the generated MP4. Run them with:

```sh
python -m pytest -q tests/test_optional_media.py tests/test_fileai.py -k "watermark or inpainting or translucent or auto_mask or fixed_video"
```

## Earlier development checks (November 2026)

- Full `pip install -r requirements.txt` completed successfully in `.venv`; `pip check` found no broken requirements. Exact versions are recorded in `requirements-lock.txt`.
- FFmpeg and Deno are installed through Homebrew.
- Automated suite: **31 passed, zero skipped**. This includes real DOCX/PDF conversion in both directions, image inpainting, video compression, audio extraction and video delogo on synthetic media.
- Telegram authentication and application startup/shutdown succeeded for `@MHA_AI_Agent_bot`; access is restricted to the configured owner. No webhook conflict was found. No messages were sent during this check.
- Real OpenRouter tool calling, LCEL summary and a follow-up question passed again using synthetic text.
- Real background removal produced a valid RGBA PNG from a synthetic image. The current rembg release selected its default local segmentation model.
- Local Whisper `base` transcribed synthesized English speech and wrote valid TXT/SRT outputs. Recognition was approximate: the artificial product name was misspelled. This is a functionality check, not an accuracy benchmark.
- Model files are stored in ignored `models/`, not in source archives.
- Live YouTube downloads/subtitles and a user-driven Telegram file exchange have not been tested. Public oEmbed and Telegram authentication have been tested.

## Live API checks

- OpenRouter public catalog: HTTP 200; `nvidia/nemotron-3-ultra-550b-a55b:free` advertised tool support and was selected in the local `.env`.
- OpenRouter credential check: HTTP 200.
- Telegram `getMe`: HTTP 200. No Telegram messages were sent, no polling process started, and no webhook modified.
- LangSmith project-list authentication: HTTP 200.
- YouTube oEmbed: HTTP 200 for a public reference video. No YouTube video was downloaded.
- Real OpenRouter demonstration: successful `summarize_text` tool call, nested LCEL summary, output TXT creation, final answer, and a correct follow-up identifying the previous topic.

The live demonstration used only the harmless sentence “Solar panels turn sunlight into electricity.” It did not upload user documents. These are actual observed executions, separate from README sample conversations and the simulated offline demo.

## Verified actual LangSmith traces

Read back from the service after upload. All inspected runs had empty inputs and outputs; neither root run reported an error. Links require access to the user's LangSmith account. They were not publicly shared.

- [Agent → summarize_text → LCEL → real LLM](https://smith.langchain.com/o/ab2591fc-ffe5-4cfb-aa85-36912aeffaaf/projects/p/d38603e2-b882-4f9b-b712-50820c283d13/r/01a213d6-cc10-778b-a43c-0bfa50d172ca?poll=true): 25 inspected runs; types chain, llm, parser, prompt, tool.
- [Follow-up using conversation history](https://smith.langchain.com/o/ab2591fc-ffe5-4cfb-aa85-36912aeffaaf/projects/p/d38603e2-b882-4f9b-b712-50820c283d13/r/01a213d7-07eb-77d9-863a-ab7b510af6c5?poll=true): 13 inspected runs; types chain, llm, parser, prompt.

For the defense, capture the visible run tree or grant the instructor access. No fabricated screenshots or public trace URLs are provided.
