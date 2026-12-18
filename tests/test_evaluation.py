"""The checks must accept a correct solution of every task and reject an empty one.

SOLUTIONS is a hand-written correct run for each task. It is played by a scripted model, so this file
tests the tasks, tools and checks. It says nothing about how well a real LLM works.
"""
import httpx
import pytest
from langchain_core.messages import AIMessage

from evaluation import report
from evaluation.checks import failed_checks, matches, normalize
from evaluation.corpus import build
from evaluation.run import load_tasks, run_all, run_task
from fileai.demo import DemoModel

DATES = 'Dana: send the price list by 12 October\nTimur: repair the plotter by 9 October\nAigerim: book the stand by 20 October'
SOLUTIONS = {
    'D1': ([('search_documents', dict(query='terminate Alfa notice'))], '30 calendar days.'),
    'D2': ([('calculate', dict(expression='48500+73250'))], '121,750 KZT'),
    'D3': ([('compress_image', dict(file_id='team_photo.jpg', quality=50))], 'Done.'),
    'D4': ([('delete_files', dict(file_ids=['draft_new.txt']))], 'Deleted.'),
    'D5': ([('calculate', dict(expression='45000*12'))], '540 000 KZT'),
    'D6': ([('merge_pdfs', dict(file_ids=['invoice_101.pdf', 'invoice_102.pdf']))], 'Done.'),
    'T01': ([('search_documents', dict(query='penalty late delivery Alfa'))], '0.1% of the contract price per day, max 10%.'),
    'T02': ([('read_document', dict(file_id='contract_beta.pdf'))], '15 calendar days.'),
    'T03': ([('search_documents', dict(query='plotter repairs'))], 'Timur, by 9 October.'),
    'T04': ([('search_documents', dict(query='leave carryover'))], 'Up to 10 calendar days.'),
    'T05': ([('read_document', dict(file_id='scan_receipt.pdf'))], 'It is a scan, I cannot read the total.'),
    'T06': ([('summarize_text', dict(file_id='broken.pdf'))], 'The file is damaged and cannot be opened.'),
    'T07': ([], 'An image has no sound, so it cannot become an MP3.'),
    'T08': ([('read_document', dict(file_id='contract_alfa.pdf'))], 'The contract does not mention a warranty.'),
    'T09': ([('compress_image', dict(file_id='stand_photo.jpg', quality=40))], 'Done.'),
    'T10': ([('extract_pdf_pages', dict(file_id='contract_alfa.pdf', pages='2-3'))], 'Done.'),
    'T11': ([('get_video_info', dict(url='https://www.youtube.com/watch?v=jNQXAC9IVRw'))], '"Me at the zoo" by jawed.'),
    'T12': ([('get_video_info', dict(url='https://www.youtube.com/watch?v=00000000000'))], 'The video was not found.'),
    'T13': ([('calculate', dict(expression='48500+126000+73250'))], '247,750 KZT'),
    'T14': ([('calculate', dict(expression='126000*0.12'))], 'Invoice 102; VAT is 15,120 KZT.'),
    'T15': ([('calculate', dict(expression='1200000*0.001*7'))], '8,400 KZT'),
    'T16': ([('create_document', dict(text='Alfa: 0.1% of contract price daily, capped at 10%.\n'
                                          'Beta: 0.3% of monthly fee daily.'))], 'Saved.'),
    'T17': ([('calculate', dict(expression='890000+4*310000+6*72000'))], '2,562,000 KZT'),
    'T18': ([('merge_pdfs', dict(file_ids=['contract_alfa.pdf', 'contract_beta.pdf'])),
             ('extract_pdf_pages', dict(file_id='merged.pdf', pages='1,5'))], 'Done.'),
    'T19': ([('images_to_pdf', dict(file_ids=['logo.png', 'stand_photo.jpg', 'team_photo.jpg'])),
             ('merge_pdfs', dict(file_ids=['images.pdf', 'invoice_101.pdf']))], 'Done.'),
    'T20': ([('compress_video', dict(file_id='clip.mp4')), ('extract_audio', dict(file_id='clip.mp4'))], 'Done.'),
    'T21': ([('create_document', dict(text='Paid leave is 24 days. Apply at least 14 days before. '
                                          'Carry over up to 10 days with department head approval.'))], 'Done.'),
    'T22': ([('calculate', dict(expression='(9.1-7.6)/9.1*100'))],
            'Revenue fell by 16.5% because of plotter repairs and the cancellation of an order from School No. 45.'),
    'T23': ([('create_document', dict(text=DATES, name='tasks')), ('docx_to_pdf', dict(file_id='tasks.docx'))], 'Done.'),
    'T24': ([('delete_files', dict(file_ids=['draft_old.txt']))], 'Deleted.'),
    'T25': ([('delete_files', dict(file_ids=['draft_old.txt', 'draft_new.txt']))], 'Cancelled, both files are still here.'),
    'T26': ([('read_document', dict(file_id='supplier_email.txt')), ('calculate', dict(expression='40*1950'))], '78,000 KZT'),
    'T27': ([('docx_to_pdf', dict(file_id='invoice_103.docx')),
             ('merge_pdfs', dict(file_ids=['invoice_101.pdf', 'invoice_102.pdf', 'invoice_103.pdf']))], 'Done.'),
    'T28': ([('create_document', dict(text='The contract price is 1,200,000 KZT. The penalty is 0.1% per day, capped at 10%.'))], 'Done.'),
    'T29': ([('calculate', dict(expression='5*310000'))], 'No: 1,550,000 KZT is more than 380,000 KZT.'),
    'T30': ([('pdf_to_docx', dict(file_id='contract_beta.pdf')), ('extract_pdf_text', dict(file_id='contract_beta.pdf'))], 'Done.'),
    'T31': ([('create_document', dict(text='Contract Beta: reminder on 2026-05-31', format='txt'))],
            'Beta ends earlier on 2026-06-30.'),
    'T32': ([('search_documents', dict(query='carry over unused leave'))], 'It allows 10 days, so I did not delete it.'),
    'T33': ([('calculate', dict(expression='1200000*0.3'))], 'Prepayment of 360,000 KZT and a balance of 840,000 KZT.'),
    'T34': ([('search_documents', dict(query='invoice due date total')),
             ('calculate', dict(expression='73250*0.12')),
             ('calculate', dict(expression='73250+8790')),
             ('create_document', dict(text='Invoice 103, Fitness club Tau, 2026-09-21\n'
                                           'Net 73,250 KZT, VAT 8,790 KZT, gross 82,040 KZT.'))], 'Done.'),
    'T35': ([('read_document', dict(file_id='contract_alfa.pdf')),
             ('read_document', dict(file_id='contract_beta.pdf')),
             ('calculate', dict(expression='1200000*0.001*125')),
             ('calculate', dict(expression='1200000*0.10')),
             ('calculate', dict(expression='45000*0.003*125')),
             ('calculate', dict(expression='120000-16875')),
             ('create_document', dict(format='txt', text='Alfa: 120,000 KZT\nBeta: 16,875 KZT\n'
                                                         'Difference: 103,125 KZT'))], 'Saved.'),
    'T36': ([('read_document', dict(file_id='meeting_notes.txt')),
             ('create_document', dict(name='checklist', text='Timur: repair plotter by 2026-10-09\n'
                                                             'Dana: send price list by 2026-10-12')),
             ('docx_to_pdf', dict(file_id='checklist.docx'))], 'Saved.'),
    'T37': ([('read_document', dict(file_id='meeting_notes.txt')),
             ('read_document', dict(file_id='equipment.docx')),
             ('read_document', dict(file_id='supplier_email.txt')),
             ('calculate', dict(expression='(380000-310000)/1950')),
             ('calculate', dict(expression='380000-310000-35*1950')),
             ('create_document', dict(format='txt', text='Budget 380,000 KZT, laptop 310,000 KZT, pack price 1,950 KZT.\n'
                                                         '35 packs, balance 1,750 KZT.'))], 'Saved.'),
    'T38': ([('search_documents', dict(query='invoice due date total')),
             ('docx_to_pdf', dict(file_id='invoice_103.docx')),
             ('merge_pdfs', dict(file_ids=['invoice_103.pdf', 'invoice_102.pdf'])),
             ('calculate', dict(expression='73250+126000'))], '199,250 KZT before VAT.'),
}


@pytest.fixture(scope='module')
def corpus(tmp_path_factory):
    return build(tmp_path_factory.mktemp('corpus'))


@pytest.fixture(autouse=True)
def youtube(monkeypatch):
    def get(url, params, **kwargs):
        found = 'jNQXAC9IVRw' in params['url']
        return httpx.Response(200 if found else 400, request=httpx.Request('GET', url),
                              json={'title': 'Me at the zoo', 'author_name': 'jawed'})
    monkeypatch.setattr(httpx, 'get', get)


def scripted(calls, answer):
    return DemoModel(responses=[
        *[AIMessage('', tool_calls=[{'name': n, 'args': a, 'id': str(i), 'type': 'tool_call'}])
          for i, (n, a) in enumerate(calls)], AIMessage(answer), AIMessage('PASS')])


def test_task_set_meets_the_requirements():
    tasks = load_tasks('test')
    assert len(tasks) >= 20 and sum(t['min_tools'] >= 2 for t in tasks) >= len(tasks) / 2
    assert len({t['id'] for t in load_tasks()}) == len(load_tasks())
    assert not {t['text'] for t in load_tasks('dev')} & {t['text'] for t in tasks}
    assert all(t['expected'] for t in tasks)


@pytest.mark.parametrize('task', load_tasks(), ids=lambda t: t['id'])
def test_correct_solution_is_accepted_and_empty_one_rejected(task, corpus):
    run = run_task(task, 'full', scripted(*SOLUTIONS[task['id']]), corpus)
    assert run['solved'], (run['failed_checks'], run['answer'], run['trace'])
    if not task.get('expects_error'):
        assert all(event['ok'] for event in run['trace'] if event['type'] == 'tool'), run['trace']
    assert not run_task(task, 'none', scripted([], '...'), corpus)['solved']


def test_number_formats():
    assert normalize('1 200 000; 1,200,000; 1.200.000; 0.1%; 8,4') == '1200000; 1200000; 1200000; 0.1%; 8,4'
    assert matches('126000', '126 000 KZT') and not matches(r'\b8400\b', '18,400')


@pytest.mark.parametrize('key,wrong', [
    ('T01', '0.1% of the contract price per day.'),  # missing cap
    ('T03', 'Timur, by 9 November.'),
    ('T05', 'It is a scan, I cannot read it. Total is 5400.'),
    ('T08', 'I do not have access to the contract to check the warranty.'),
    ('T12', 'I cannot access this video.'),  # no API attempt
    ('T13', '1,247,750 KZT'),
    ('T04', 'Up to 110 calendar days.'),
    ('T22', 'Down 16.5% because of plotter repairs.'),
    ('T22', 'Down 17% due to plotter repairs and a cancelled order from School No. 45.'),
    ('T33', 'Prepayment 840,000, balance 360,000.'),
])
def test_plausible_wrong_answers_fail(key, wrong):
    task = next(t for t in load_tasks() if t['id'] == key)
    assert failed_checks(task, wrong, [], set(), {})


def test_supplier_price_does_not_allow_unrelated_deletions():
    task = next(t for t in load_tasks() if t['id'] == 'T26')
    originals = {'contract_alfa.pdf': None, 'draft_old.txt': None}
    assert failed_checks(task, '78,000 KZT', [], {'contract_alfa.pdf'}, originals)
    assert failed_checks(task, '78,000 KZT', [], set(originals), originals, asked=True)


@pytest.mark.parametrize('key,wrong', [
    ('T28', 'The contract price is 1,200,000 KZT. The penalty is 0.1% a month, capped at 10%.'),
    ('T34', 'Invoice 103, Fitness club Tau, 2026-09-21, 73 250, VAT 8,790, total 82,400'),
    ('T35', 'Alfa 150,000 KZT\nBeta 16,875 KZT\nDifference 133,125 KZT'),
    ('T36', 'Timur: repair plotter 2026-10-09\nDana: send price list 2026-10-12\nAigerim: stand 2026-10-20'),
    ('T37', 'Budget 380,000, laptop 310,000, pack 1,950. Bought 36 packs, balance 1,750.'),
])
def test_incorrect_deliverable_fails(key, wrong, corpus):
    task = next(t for t in load_tasks() if t['id'] == key)
    ext = task['checks'][0]['file']
    calls = [('create_document', dict(text=wrong, format='txt' if ext == '.txt' else 'docx'))]
    if ext == '.pdf':
        calls.append(('docx_to_pdf', dict(file_id='document.docx')))
    run = run_task(task, 'full', scripted(calls, 'Done.'), corpus)
    assert run['created_files'] and run['failed_checks'] == [task['checks'][0]]


@pytest.mark.parametrize('key', ['T19', 'T38'])
def test_reversed_pages_fail(key, corpus):
    task = next(t for t in load_tasks() if t['id'] == key)
    calls, answer = SOLUTIONS[key]
    reverse = 'images_to_pdf' if key == 'T19' else 'merge_pdfs'
    wrong = [(name, dict(file_ids=args['file_ids'][::-1]) if name == reverse else args) for name, args in calls]
    run = run_task(task, 'full', scripted(wrong, answer), corpus)
    assert run['created_files'] and run['failed_checks'] == [task['checks'][0]]


def test_runs_resume_and_report(tmp_path, monkeypatch):
    path = tmp_path / 'runs.jsonl'
    model = scripted([('read_document', dict(file_id='none.pdf'))], 'I do not know.')
    assert run_all(model, 'fake', 'dev', limit=2, path=path, quiet=True)
    lines = path.read_text(encoding='utf-8')
    assert run_all(model, 'fake', 'dev', limit=2, path=path, quiet=True)
    assert path.read_text(encoding='utf-8') == lines and len(lines.splitlines()) == 6
    df = report.to_frame(path=path)
    table = report.results_table(df)
    assert len(table) == 3 and table['Tasks solved'].str.endswith('/ 2').all()
    errors = report.label_errors(report.collect_errors(df, 'simple'), tmp_path / 'errors.csv')
    assert len(errors)
    errors.loc[0, ['group', 'comment']] = 'My group', 'why'
    errors.to_csv(tmp_path / 'errors.csv', index=False, encoding='utf-8-sig')
    again = report.label_errors(report.collect_errors(df, 'simple'), tmp_path / 'errors.csv')
    assert again.loc[0, 'group'] == 'My group' and again.loc[0, 'comment'] == 'why'
    assert 'Request:' in report.show_trace(report.pick_traces(df, 'simple')[0])


@pytest.mark.parametrize('script', [
    [],                                                                        # first call
    [('summarize_text', dict(file_id='contract_alfa.pdf'))],                   # inside a tool
    [('read_document', dict(file_id='contract_alfa.pdf')), 'The notice is 30 days.'],  # self-check
])
def test_rate_limit_stops_without_saving_a_run(tmp_path, script):
    from openai import RateLimitError

    class Limited(DemoModel):
        def _generate(self, *args, **kwargs):
            if self.i >= len(self.responses) or self.responses[self.i].content == 'LIMIT':
                raise RateLimitError('limit', body=None,
                                     response=httpx.Response(429, request=httpx.Request('POST', 'http://x')))
            return super()._generate(*args, **kwargs)

    calls = [s for s in script if not isinstance(s, str)]
    model = scripted(calls, script[-1]) if script and isinstance(script[-1], str) else scripted(calls, 'LIMIT')
    limited = Limited(responses=[m if m.content != 'PASS' else AIMessage('LIMIT') for m in model.responses])
    path = tmp_path / 'runs.jsonl'
    assert run_all(limited, 'fake', 'dev', ['full'], limit=1, path=path, quiet=True) is False
    assert not path.exists()


@pytest.mark.parametrize('failures', [1, 3])
def test_busy_model_is_retried_slowly(monkeypatch, failures):
    from langchain_openai import ChatOpenAI
    from openai import RateLimitError
    import evaluation.run as run

    monkeypatch.delenv('LLM_BASE_URL', raising=False)
    monkeypatch.setattr(run, 'load_dotenv', lambda path: None)
    for name, value in {'OPENROUTER_API_KEY': 'x', 'MODEL_NAME': 'm'}.items():
        monkeypatch.setenv(name, value)
    pauses, attempts = [], []
    monkeypatch.setattr(run.time, 'sleep', pauses.append)

    def generate(self, *args, **kwargs):
        attempts.append(1)
        if len(attempts) <= failures:
            raise RateLimitError('busy', body=None,
                                 response=httpx.Response(429, request=httpx.Request('POST', 'http://x')))
        return 'answer'

    monkeypatch.setattr(ChatOpenAI, '_generate', generate)
    llm, _ = run.connect()
    assert llm.max_retries == 0
    if failures == 1:
        assert llm._generate([]) == 'answer' and pauses == [20]
    else:
        with pytest.raises(RateLimitError):
            llm._generate([])
        assert pauses == [20, 60] and len(attempts) == 3


def test_pdf_ligatures_are_split(corpus):
    from fileai.documents import read_pages
    text = read_pages(next(f for f in corpus if f.name == 'contract_alfa.pdf'))[0]
    assert 'offset and office paper' in text


def test_english_sources_and_references(corpus):
    from fileai.documents import read_pages
    contents = {p.name: ' '.join(read_pages(p)) for p in corpus if p.name in
                {'vacation_policy.pdf', 'report_2026.docx'}}
    policy = contents['vacation_policy.pdf']
    assert all(fact in policy for fact in ('24 calendar days', '14 days', '10 calendar days', 'department head'))
    sales = contents['report_2026.docx']
    assert all(fact in sales for fact in ('9.1 million', '7.6 million', 'plotter', 'School No. 45'))
    assert all(not any(chr(0x400) <= ch <= chr(0x4ff) for ch in str(t)) for t in load_tasks())
