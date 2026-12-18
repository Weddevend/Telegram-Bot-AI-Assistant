"""Tables, error list and traces from the saved runs. No number here is typed by hand."""
import csv
import json
from pathlib import Path

import pandas as pd

from .run import MODES, NAMES, RESULTS, load_runs, load_tasks

GROUPS = {'answer': 'Wrong or missing fact in the answer', 'not_answer': 'Unsupported claim in the answer',
          'kept_originals': 'Unwanted deletion', 'tool': 'Missing or incorrect tool call',
          'file': 'Requested file is missing or wrong', 'no_new_files': 'Unwanted action',
          'exists': 'Unwanted action', 'asked': 'Unwanted action', 'deleted': 'Requested action was not done'}


def to_frame(split='test', model=None, path=None, every_run=False):
    runs = load_runs(path or RESULTS / f'{split}_runs.jsonl')
    if not runs:
        raise SystemExit(f'No saved runs. Start with: python -m evaluation.run --split {split}')
    df = pd.DataFrame(runs)
    df = df[df.model == (model or df.model.iloc[-1])]
    tasks = {t['id']: t for t in load_tasks()}
    df = df.assign(min_tools=df.task.map(lambda i: tasks[i]['min_tools']))
    if every_run:
        return df.reset_index(drop=True)
    # Compare the setups only on the runs that all of them have finished.
    complete = df.groupby(['task', 'repeat']).setup.transform('nunique') == df.setup.nunique()
    if not complete.all():
        print(f'Note: {(~complete).sum()} runs are left out because not every setup has finished them yet.')
    return df[complete].reset_index(drop=True)


def results_table(df):
    rows = {}
    for setup in MODES:
        part = df[df.setup == setup]
        if part.empty:
            continue
        one, many = part[part.min_tools < 2], part[part.min_tools >= 2]
        rows[NAMES[setup]] = {
            'Tasks solved': f'{part.solved.sum()} / {len(part)}', 'Share': f'{part.solved.mean():.0%}',
            '0-1 tool': f'{one.solved.sum()} / {len(one)}', '2+ tools': f'{many.solved.sum()} / {len(many)}',
            'Avg. steps': round(part.steps.mean(), 1), 'Avg. LLM calls': round(part.llm_calls.mean(), 1),
            'Avg. seconds': round(part.seconds.mean(), 1)}
    return pd.DataFrame(rows).T


def best_setup(df):
    return df.groupby('setup').solved.mean().reindex(MODES).idxmax()


def compare(df, first='simple', second='full'):
    """Tasks that only one of two setups solved."""
    wide = df.pivot_table(index=['task', 'repeat'], columns='setup', values='solved', aggfunc='first').astype(bool)
    def ids(mask):
        return [task if df.repeat.max() == 0 else f'{task}#{repeat}' for task, repeat in wide[mask].index]
    return {'fixed': ids(~wide[first] & wide[second]), 'broken': ids(wide[first] & ~wide[second])}


def collect_errors(df, setup=None):
    """Errors of one setup: failed checks (final) and mistakes on the way (tool errors, rejected drafts).

    The group is only a first guess made from the type of the failed check. Read each row, correct the
    group and write a comment in errors.csv; your edits are kept when this function runs again.
    """
    setup = setup or best_setup(df)
    tasks = {t['id']: t for t in load_tasks()}
    rows = []
    for run in df[df.setup == setup].to_dict('records'):
        task, found = tasks[run['task']], []
        if run['crash']:
            found.append(('final', 'Crash', run['crash']))
        elif run['failed_checks']:  # one unsolved run is one final error, however many checks failed
            group = GROUPS[next(iter(run['failed_checks'][0]))]
            found.append(('final', group, f"failed: {json.dumps(run['failed_checks'], ensure_ascii=False)} | "
                                          f"files: {run['created_files']} | answer: {run['answer'][:400]}"))
        for event in run['trace']:
            if event['type'] == 'tool' and not event['ok'] and not task.get('expects_error'):
                result = event['result']
                error = json.loads(result)['error'] if result.startswith('{') else result
                found.append(('on the way', 'Tool call with an error',
                              f"{event['name']}({json.dumps(event['args'], ensure_ascii=False)[:200]}) -> {error[:200]}"))
            elif event['type'] == 'review' and not event['passed']:
                found.append(('on the way', 'Draft rejected by the self-check',
                              f"{event['problem']} | draft: {event['draft'][:300]}"))
            elif event['type'] == 'limit':
                found.append(('on the way', 'Step limit', f"{event['turns']} turns"))
        for number, (stage, group, evidence) in enumerate(found, 1):
            rows.append({'id': f"{run['task']}-{run['repeat']}-{number}", 'task': run['task'], 'request': task['text'],
                         'stage': stage, 'solved_in_the_end': run['solved'], 'group': group,
                         'evidence': evidence, 'comment': ''})
    return pd.DataFrame(rows, columns=['id', 'task', 'request', 'stage', 'solved_in_the_end', 'group',
                                       'evidence', 'comment'])


def label_errors(errors, path=None):
    """Write errors.csv and bring back the groups and comments that were edited by hand."""
    path = Path(path or RESULTS / 'errors.csv')
    if path.exists():
        with path.open(encoding='utf-8-sig', newline='') as stream:
            old = {(r['id'], r['evidence']): r for r in csv.DictReader(stream)}
        errors = errors.copy()
        for i, row in errors.iterrows():
            saved = old.get((row['id'], row['evidence']))
            if saved:
                errors.loc[i, ['group', 'comment']] = saved['group'], saved['comment']
    path.parent.mkdir(parents=True, exist_ok=True)
    errors.to_csv(path, index=False, encoding='utf-8-sig')  # the BOM lets Excel show Cyrillic
    return errors


def pick_traces(df, setup='full'):
    """Three runs to show: two solved ones with the most tool calls and one failed."""
    part = df[df.setup == setup].sort_values('tool_calls', ascending=False)
    return [*part[part.solved].head(2).to_dict('records'), *part[~part.solved].head(1).to_dict('records')]


def show_trace(run, width=500):
    task = next(t for t in load_tasks() if t['id'] == run['task'])
    lines = [f"{run['task']} | {NAMES[run['setup']]} | {'SOLVED' if run['solved'] else 'FAILED'}",
             f"Request:  {task['text']}", f"Expected: {task['expected']}"]
    for number, event in enumerate(run['trace'], 1):
        kind = event['type']
        if kind == 'llm':
            calls = ', '.join(c['name'] for c in event['tool_calls'])
            line = f'LLM      wants tools: {calls}' if calls else f"LLM      draft: {event['text'][:width]}"
        elif kind == 'tool':
            line = (f"TOOL     {event['name']}({json.dumps(event['args'], ensure_ascii=False)[:width]}) "
                    f"[{event['seconds']}s]\n{'':13}-> {event['result'][:width]}")
        elif kind == 'review':
            line = 'REVIEW   PASS' if event['passed'] else f"REVIEW   FAIL: {event['problem']}"
        elif kind == 'confirm':
            line = f"CONFIRM  delete {event['files']}: {'yes' if event['approved'] else 'no'}"
        else:
            line = 'LIMIT    too many steps'
        lines.append(f'{number:>3} {line}')
    if run['failed_checks'] or run['crash']:
        lines.append(f"Failed:   {json.dumps(run['failed_checks'], ensure_ascii=False)} {run['crash'] or ''}")
    return '\n'.join(lines)


def save_traces(runs, folder=None):
    folder = Path(folder or RESULTS / 'traces')
    folder.mkdir(parents=True, exist_ok=True)
    for run in runs:
        name = f"{run['task']}_{'solved' if run['solved'] else 'failed'}.json"
        (folder / name).write_text(json.dumps(run, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
