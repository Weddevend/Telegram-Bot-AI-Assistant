"""Run the tasks on three setups and save every run with its full trace.

    python -m evaluation.run --split dev            # while you change prompts
    python -m evaluation.run --split test           # once, at the end

Finished runs are kept, so after a rate limit the same command continues where it stopped.
"""
import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from openai import (APIConnectionError, AuthenticationError, InternalServerError, PermissionDeniedError,
                    RateLimitError)

from fileai.agent import MODES, FileAgent, make_llm
from fileai.doctor import explain_rate_limit
from fileai.storage import ROOT, Workspace

from .checks import failed_checks
from .corpus import build

FOLDER = Path(__file__).parent
RESULTS = FOLDER / 'results'
NAMES = {'none': 'LLM, no tools', 'simple': 'Agent, no self-check or confirmation',
         'full': 'Agent, with self-check and confirmation'}


class Interrupted(Exception):
    """The API failed during the self-check, so the run cannot be counted."""


# Not the agent's fault: stop, save nothing for this run and continue later.
STOP = (RateLimitError, AuthenticationError, PermissionDeniedError, APIConnectionError, InternalServerError,
        Interrupted)
PAUSES = (20, 60)  # seconds before the second and the third attempt


class PatientChat(ChatOpenAI):
    """Waits for a busy model. The standard client retries within 4 seconds, and every failed attempt
    counts towards the daily quota of free models."""

    def _generate(self, *args, **kwargs):
        for pause in PAUSES:
            try:
                return super()._generate(*args, **kwargs)
            except (RateLimitError, APIConnectionError, InternalServerError) as exc:
                print(f'[{type(exc).__name__}, next attempt in {pause}s] ', end='', flush=True)
                time.sleep(pause)
        return super()._generate(*args, **kwargs)


def load_tasks(split=None):
    tasks = json.loads((FOLDER / 'tasks.json').read_text(encoding='utf-8'))
    return [t for t in tasks if split in (None, t['split'])]


def load_runs(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line]


def run_task(task, setup, llm, corpus: list[Path]) -> dict:
    """One task in a fresh workspace. The user's answer to a confirmation is fixed in the task."""
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        ws = Workspace(Path(folder))
        originals = {}
        for source in reversed(corpus):  # the first corpus file ends up as the newest
            target = ws.allocate(source.suffix)
            shutil.copyfile(source, target)
            ws.store(target, source.name)
            originals[source.name] = source
        agent = FileAgent(ws, llm, setup)
        context = json.dumps(ws.recent(), ensure_ascii=False)
        crash = None
        try:
            reply = agent.run(task['text'], context)
            for _ in range(5):
                if not reply.confirm:
                    break
                reply = agent.resume(task.get('confirm', False))
            answer = reply.text
            skipped = [e['skipped'] for e in agent.trace if e.get('skipped')]
            if skipped:
                raise Interrupted(skipped[0])
        except STOP:
            raise
        except Exception as exc:
            answer, crash = '', f'{type(exc).__name__}: {str(exc)[:300]}'
        created = [ws.root / f for f in dict.fromkeys(ws.deliveries) if (ws.root / f).is_file()]
        names = {name for _, name in ws.recent()}
        asked = any(e['type'] == 'confirm' for e in agent.trace)
        failed = failed_checks(task, answer, created, names, originals, asked)
        return {'task': task['id'], 'setup': setup, 'solved': not failed and not crash, 'failed_checks': failed,
                'answer': answer, 'created_files': [ws.label(p.name) for p in created], 'crash': crash,
                **agent.stats, 'seconds': round(time.monotonic() - started, 1), 'trace': agent.trace}


def run_all(llm, model: str, split='test', setups=MODES, repeats=1, limit=None, path=None, quiet=False):
    """Task by task over all setups, so an interrupted run still compares equal sets of tasks."""
    path = Path(path or RESULTS / f'{split}_runs.jsonl')
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r['model'], r['setup'], r['task'], r['repeat']) for r in load_runs(path)}
    todo = [(task, setup, repeat) for repeat in range(repeats) for task in load_tasks(split)[:limit]
            for setup in setups if (model, setup, task['id'], repeat) not in done]
    if not quiet:
        print(f'{len(todo)} runs to do, {len(done)} already saved in {path.name}')
    with tempfile.TemporaryDirectory() as folder:
        corpus = build(Path(folder)) if todo else []
        for number, (task, setup, repeat) in enumerate(todo, 1):
            if not quiet:
                print(f"{number}/{len(todo)} {task['id']} {setup:6} ", end='', flush=True)
            try:
                record = run_task(task, setup, llm, corpus)
            except STOP as exc:
                print(f'\nStopped: {type(exc).__name__}. {number - 1} new runs are saved. '
                      'Run the same command later to continue.')
                if isinstance(exc, RateLimitError) or 'RateLimit' in str(exc):
                    print(explain_rate_limit(exc))
                return False
            with path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'model': model, 'repeat': repeat, **record}, ensure_ascii=False) + '\n')
            if not quiet:
                print(f"{'solved' if record['solved'] else 'FAILED':6} "
                      f"steps={record['steps']} llm={record['llm_calls']} {record['seconds']}s", flush=True)
    return True


def connect(model=None):
    """LLM from environment variables or .env. Free OpenRouter models allow 20 requests a minute."""
    load_dotenv(ROOT / '.env')
    os.environ['LANGSMITH_TRACING'] = os.environ['LANGCHAIN_TRACING_V2'] = 'false'
    model = model or os.getenv('MODEL_NAME', '').strip()
    key = os.getenv('OPENROUTER_API_KEY', '').strip()
    if not model or not key:
        raise SystemExit('Set OPENROUTER_API_KEY and MODEL_NAME in .env or in Colab secrets.')
    if model.endswith(':free'):
        os.environ.setdefault('LLM_RPM', '18')
    return make_llm(SimpleNamespace(model=model, api_key=key), max_retries=0, chat=PatientChat), model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--split', choices=['dev', 'test'], default='dev')
    parser.add_argument('--setups', nargs='+', choices=MODES, default=MODES)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--limit', type=int, help='only the first N tasks')
    parser.add_argument('--model', help='instead of MODEL_NAME')
    args = parser.parse_args()
    llm, model = connect(args.model)
    run_all(llm, model, args.split, args.setups, args.repeats, args.limit)
    from .report import results_table, to_frame
    print('\n' + results_table(to_frame(args.split, model)).to_string())


if __name__ == '__main__':
    main()
