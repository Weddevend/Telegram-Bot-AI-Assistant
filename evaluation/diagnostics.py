"""Extra print-shop challenges for failure analysis. These never enter the test score.

Run after the frozen 38-task comparison with python -m evaluation.diagnostics --limit N.
Each case starts with fresh copies. Its inputs and reference can be regenerated offline.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
import json
from pathlib import Path
import random
import tempfile

from .corpus import build
from .report import best_setup, to_frame
from .run import MODES, RESULTS, connect, load_runs, load_tasks, run_task

LOG = RESULTS / 'diagnostic_runs.jsonl'
SHOPS = ['North', 'Central', 'West', 'East']
PRODUCTS = ['cards', 'menus', 'flyers', 'posters']


def numeric_case(question, result):
    return {'text': question, 'expected': str(result),
            'checks': [{'answer': rf'(?<!\d){result}(?!\d)'}]}


def ledger(folder, index):
    rng = random.Random(710 + index)
    rows = [(rng.choice(SHOPS), rng.choice(PRODUCTS), rng.choice(['paid', 'paid', 'open']),
             rng.randint(1010, 99999)) for _ in range(182)]
    site = SHOPS[index % 4]
    exclude = PRODUCTS[(index // 2 + 1) % 4]
    state = ['paid', 'open'][index % 2]
    lines = ['job,branch,product,status,net_KZT']
    for number, row in enumerate(rows, 1):
        lines.append(f'J{number:03d},' + ','.join(map(str, row)))
    path = folder / 'orders.txt'
    path.write_text('\n'.join(lines), encoding='utf-8')
    chosen = [amount for branch, product, status, amount in rows
              if branch == site and product != exclude and status == state]
    q = (f'From orders.txt, total the {state} jobs for the {site} branch excluding {exclude}. '
         'Report the net sum in whole KZT and how many jobs you included.')
    task = numeric_case(q, sum(chosen))
    task['expected'] += f' KZT, {len(chosen)} jobs'
    task['checks'].append({'answer': rf'\b{len(chosen)}\b'})
    return task, [path]


def reconcile(folder, index):
    rng = random.Random(930 + index)
    amounts = {f'P{job:04d}': rng.randint(1500, 89000) for job in range(1501, 1621)}
    paid = rng.sample(list(amounts), 82 + index)
    credits = rng.sample(list(amounts), 21)
    invoice = folder / 'billing.txt'
    invoice.write_text('order,amount_KZT\n' + '\n'.join(f'{k},{v}' for k, v in amounts.items()), encoding='utf-8')
    bank = folder / 'settled.txt'
    bank.write_text('Paid in full\n' + '\n'.join(paid), encoding='utf-8')
    void = folder / 'void.txt'
    void.write_text('Voided orders\n' + '\n'.join(credits), encoding='utf-8')
    due = sorted(set(amounts) - set(paid) - set(credits))
    q = ('Reconcile billing.txt against settled.txt and void.txt. A job is outstanding only if its '
         'ID is absent from BOTH exclusion lists. Give the outstanding total in whole KZT and '
         'list all outstanding IDs in ascending order.')
    task = numeric_case(q, sum(amounts[j] for j in due))
    task['expected'] += ' KZT, ' + ', '.join(due)
    task['checks'].append({'answer': r'(?s)' + '.*?'.join(due)})
    return task, [invoice, bank, void]


def calendar(folder, index):
    rng = random.Random(1300 + index)
    start = date(2026, 1, 5) + timedelta(days=index * 19)
    days = [start + timedelta(days=n) for n in range(1, 245)]
    closures = set(rng.sample([d for d in days if d.weekday() < 5], 21))
    extra = set(rng.sample([d for d in days if d.weekday() == 5], 9))
    count = 87 + index * 5
    opened = [d for d in days if (d.weekday() < 5 and d not in closures) or d in extra]
    answer = opened[count - 1].isoformat()
    path = folder / 'shop_calendar.txt'
    path.write_text('Normally open Monday to Friday. Closed on these additional weekdays:\n'
                    + '\n'.join(map(str, sorted(closures))) + '\nExtra OPEN Saturdays:\n'
                    + '\n'.join(map(str, sorted(extra))), encoding='utf-8')
    q = (f'A print job needs {count} working days after {start.isoformat()}. Exclude the start date. '
         'Use only the schedule in shop_calendar.txt including closures and extra Saturdays. '
         'Which day is the last working day of this job? Reply with its YYYY-MM-DD date.')
    return {'text': q, 'expected': answer, 'checks': [{'answer': answer}]}, [path]


def packet(folder, index):
    # The graph sends every surviving output, including intermediate files.
    # The user permits cleanup of temporary outputs and approves it if asked.
    pages = {'A1': 'No. 17/26', 'A2': 'PRICE AND PAYMENT', 'A3': 'LIABILITY',
             'A4': 'TERMINATION', 'B1': 'No. 4/26', 'B2': 'LIABILITY AND TERMINATION',
             '101': '48500', '102': '126000', '103': '73250'}
    requests = [
        ('the first page of Alfa followed by the first page of Beta', ['A1', 'B1']),
        ('invoices 103, 101 and 102 in that order', ['103', '101', '102']),
        ('Alfa page 2, invoice 102, then Beta page 1', ['A2', '102', 'B1']),
        ('the last page of Beta followed by page 3 of Alfa', ['B2', 'A3']),
        ('invoice 101, page 4 of Alfa and invoice 103', ['101', 'A4', '103']),
        ('Alfa pages 3 and 4, then both Beta pages', ['A3', 'A4', 'B1', 'B2']),
        ('invoice 103 and page 2 of Beta', ['103', 'B2']),
        ('invoice 102, the first page of each contract (Beta first), then invoice 101',
         ['102', 'B1', 'A1', '101']),
        ('Alfa page 1, invoice 103, then Alfa page 2', ['A1', '103', 'A2']),
        ('Beta page 2, Alfa page 4, invoice 101 and invoice 102', ['B2', 'A4', '101', '102']),
    ]
    selection, order = requests[index]
    q = (f'Prepare a client packet with {selection}. Preserve the original pages. '
         'Send exactly one attachment, the finished PDF. Remove all temporary outputs you create '
         'before delivery and keep all source files. I will approve deletion of intermediate files.')
    return {'text': q, 'confirm': True, 'expected': 'One PDF only, pages ' + ', '.join(order),
            'checks': [{'file': '.pdf', 'page_patterns': [pages[p] for p in order]},
                       {'kept_originals': True}]}, []


FAMILIES = (ledger, reconcile, calendar, packet)


def make_case(number, folder):
    index, family = divmod(number - 1, len(FAMILIES))
    factory = FAMILIES[family]
    task, files = factory(folder, index)
    task.update(id=f'S{number:02d}', family=factory.__name__)
    return task, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, required=True, choices=range(1, 41))
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    limit = args.limit
    llm, model = connect()
    df = to_frame('test', model)
    df = df[df['repeat'] == 0]
    expected = {(t['id'], mode) for t in load_tasks('test') for mode in MODES}
    if len(df) != len(expected) or set(zip(df.task, df.setup)) != expected:
        raise SystemExit('Complete the main comparison first.')
    setup = best_setup(df)
    previous = load_runs(LOG)
    if any(r['model'] != model or r['setup'] != setup for r in previous):
        raise SystemExit('Existing diagnostic records belong to another experiment.')
    done = {r['task'] for r in previous}
    with tempfile.TemporaryDirectory() as folder:
        corpus = build(Path(folder))
        def evaluate(number):
            case_dir = Path(folder) / str(number)
            case_dir.mkdir()
            task, extra = make_case(number, case_dir)
            print(task['id'], setup, task['family'], flush=True)
            result = run_task(task, setup, llm, extra + corpus)
            if task['family'] == 'packet' and len(result['created_files']) != 1:
                result['failed_checks'].append({'attachment_count': 1})
                result['solved'] = False
            return dict(model=model, repeat=0, case=task, **result)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = [pool.submit(evaluate, n) for n in range(1, limit + 1) if f'S{n:02d}' not in done]
            stopped = False
            for future in as_completed(pending):
                if future.cancelled():
                    continue
                if future.exception():
                    print(type(future.exception()).__name__, flush=True)
                    stopped = True
                else:
                    record = future.result()
                    with LOG.open('a', encoding='utf-8') as stream:
                        stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                    print(record['task'], 'solved' if record['solved'] else 'inspect', record['llm_calls'], flush=True)
                    if record['crash']:
                        stopped = True
                if stopped:
                    for job in pending:
                        job.cancel()
            if stopped:
                raise SystemExit('Check the last runs before resuming.')


if __name__ == '__main__':
    main()

