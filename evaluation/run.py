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

from fileai.agent import MODES, FileAgent
from fileai.doctor import explain_rate_limit
from fileai.llm import NO_ACCESS, RATE_LIMIT, TEMPORARY, api_key, make_llm, provider
from fileai.storage import ROOT, Workspace

from .checks import failed_checks
from .corpus import build

FOLDER = Path(__file__).parent
RESULTS = FOLDER / 'results' / 'english'  # Never resume from the earlier bilingual experiment.
NAMES = {'none': 'LLM, no tools', 'simple': 'Agent, no self-check or confirmation',
         'full': 'Agent, with self-check and confirmation'}


class Interrupted(Exception):
    """The API failed during the self-check, so the run cannot be counted."""


# Not the agent's fault: stop, save nothing for this run and continue later.
STOP = (*TEMPORARY, *NO_ACCESS, Interrupted)
PAUSES = (20, 60)  # seconds before the second and the third attempt


def patient(chat):
    """Make a chat class wait for a busy model. The standard clients retry within seconds, and failed
    attempts can count towards a daily quota."""

    class PatientChat(chat):
        def _generate(self, *args, **kwargs):
            for pause in PAUSES:
                try:
                    return super()._generate(*args, **kwargs)
                except TEMPORARY as exc:
                    print(f'[{type(exc).__name__}, next attempt in {pause}s] ', end='', flush=True)
                    time.sleep(pause)
            return super()._generate(*args, **kwargs)

    return PatientChat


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
        failed = failed_checks(task, answer, created, names, originals, asked, agent.trace)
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
                if isinstance(exc, RATE_LIMIT) or 'RateLimit' in str(exc):
                    print(explain_rate_limit(exc, model))
                return False
            with path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'model': model, 'repeat': repeat, **record}, ensure_ascii=False) + '\n')
            if not quiet:
                print(f"{'solved' if record['solved'] else 'FAILED':6} "
                      f"steps={record['steps']} llm={record['llm_calls']} {record['seconds']}s", flush=True)
    return True


def connect(model=None):
    """LLM from environment variables or .env, slowed down to the usual free limits per minute."""
    load_dotenv(ROOT / '.env')
    os.environ['LANGSMITH_TRACING'] = os.environ['LANGCHAIN_TRACING_V2'] = 'false'
    model = model or os.getenv('MODEL_NAME', '').strip()
    if not model:
        raise SystemExit('Set MODEL_NAME in .env or in Colab secrets.')
    try:
        key = api_key(model)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if not os.getenv('LLM_RPM') and (model.endswith(':free') or provider(model) == 'gemini'):
        os.environ['LLM_RPM'] = '18' if model.endswith(':free') else '10'
    return make_llm(SimpleNamespace(model=model, api_key=key), max_retries=0, wrap=patient), model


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
