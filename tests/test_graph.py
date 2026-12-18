"""LangGraph routes, new document tools and bot dialogs, all with a scripted model."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage

from fileai.agent import MAX_REVISIONS, FileAgent
from fileai.demo import DemoModel
from fileai.storage import LocalWorkspace, Workspace


def call(name, **args):
    return AIMessage(content='', tool_calls=[{'name': name, 'args': args, 'id': name, 'type': 'tool_call'}])


def say(text):
    return AIMessage(content=text)


def add(ws, name, text='data'):
    path = ws.allocate('.' + name.rsplit('.', 1)[1])
    path.write_text(text, encoding='utf-8')
    ws.store(path, name)
    return path.name


@pytest.fixture
def ws(tmp_path):
    return Workspace(tmp_path / 'files')


def agent_for(ws, *responses, mode='full'):
    return FileAgent(ws, DemoModel(responses=list(responses)), mode)


def context(ws):
    return json.dumps(ws.recent())


def tool(ws, tool_name, **args):
    return json.loads(agent_for(ws).tools[tool_name].invoke(args))


# --- self-check loop

def test_review_sends_draft_back_and_agent_fixes_it(ws):
    add(ws, 'contract.txt', 'The penalty is 0.1% per day.')
    agent = agent_for(ws, say('The penalty is 5%.'), say('FAIL: the number is not in the tool results.'),
                      call('search_documents', query='penalty'), say('0.1% per day (contract.txt).'), say('PASS'))
    assert agent.invoke('What is the penalty?', context(ws)).startswith('0.1%')
    assert agent.stats == {'steps': 3, 'llm_calls': 5, 'tool_calls': 1, 'rejected_drafts': 1}
    # The rejected draft and the automatic feedback stay out of the chat memory.
    assert [m.content for m in agent.history.messages] == ['What is the penalty?', '0.1% per day (contract.txt).']


def test_review_loop_is_bounded(ws):
    add(ws, 'a.txt')
    agent = agent_for(ws, *[say('draft'), say('FAIL: incomplete')] * 10)
    assert agent.invoke('Do it', context(ws)) == 'draft'
    assert agent.stats['rejected_drafts'] == MAX_REVISIONS + 1


def test_simple_mode_has_no_review_or_confirmation(ws):
    name = add(ws, 'old.txt')
    agent = agent_for(ws, call('delete_files', file_ids=[name]), say('Deleted.'), mode='simple')
    assert agent.invoke('Delete old.txt', context(ws)) == 'Deleted.'
    assert not ws.recent() and 'review' not in agent.graph.get_graph().nodes


def test_none_mode_makes_one_call(ws):
    agent = agent_for(ws, say('I cannot open files.'), mode='none')
    agent.invoke('Read a.txt')
    assert agent.stats == {'steps': 1, 'llm_calls': 1, 'tool_calls': 0, 'rejected_drafts': 0}


def test_llm_calls_inside_tools_are_counted(ws):
    agent = agent_for(ws, call('summarize_text', text='long text'), say('Summary.'), say('Done.'), mode='simple')
    agent.invoke('Summarize')
    assert agent.stats['llm_calls'] == 3


def test_endless_tool_calls_stop(ws):
    agent = agent_for(ws, *[call('calculate', expression='1/0')] * 30)
    assert 'step limit' in agent.invoke('Loop')
    results = [e['result'] for e in agent.trace if e['type'] == 'tool']
    assert 'already failed twice' in results[-1]


def test_unknown_tool_and_bad_arguments_do_not_crash(ws):
    agent = agent_for(ws, call('format_disk'), call('read_document', section='x'), say('Sorry.'), say('PASS'))
    assert agent.invoke('Break') == 'Sorry.'
    assert [e['ok'] for e in agent.trace if e['type'] == 'tool'] == [False, False]


# --- confirmation branch

@pytest.mark.parametrize('approved', [True, False])
def test_deletion_waits_for_user(ws, approved):
    old, kept = add(ws, 'old.txt'), add(ws, 'keep.txt')
    agent = agent_for(ws, call('delete_files', file_ids=['old.txt']), say('Finished.'), say('PASS'))
    reply = agent.run('Delete old.txt', context(ws))
    assert reply.confirm == ['old.txt'] and len(ws.recent()) == 2
    assert agent.resume(approved).text == 'Finished.'
    assert {f for f, _ in ws.recent()} == ({kept} if approved else {old, kept})


def test_new_request_cancels_confirmation(ws):
    add(ws, 'old.txt')
    agent = agent_for(ws, call('delete_files', file_ids=['old.txt']), say('Hello.'), say('PASS'))
    agent.run('Delete old.txt', context(ws))
    assert agent.run('Hi', context(ws)).text == 'Hello.'
    assert len(ws.recent()) == 1
    with pytest.raises(RuntimeError):
        agent.resume(True)


# --- new tools

def test_search_finds_english_word_forms_and_skips_broken_files(ws):
    add(ws, 'contract.txt', 'Penalties for late deliveries are 0.1% per day.')
    add(ws, 'notes.txt', 'Buy bread and milk.')
    broken = add(ws, 'broken.pdf', 'not a pdf')
    found = tool(ws, 'search_documents', query='penalty for late delivery')['result']
    assert found['passages'][0]['name'] == 'contract.txt' and found['unreadable_files'] == ['broken.pdf']
    assert 'notice' in tool(ws, 'search_documents', query='quantum physics')['result']
    assert 'damaged' in tool(ws, 'read_document', file_id=broken)['error']


def test_docx_tables_are_readable(ws):
    from docx import Document
    path = ws.allocate('.docx')
    doc = Document()
    doc.add_paragraph('Before')
    table = doc.add_table(1, 2)
    table.cell(0, 0).text, table.cell(0, 1).text = 'Laptop', '450000'
    doc.add_paragraph('After')
    doc.save(str(path))
    ws.store(path, 'list.docx')
    assert tool(ws, 'read_document', file_id='list.docx')['result']['text'] == 'Before\nLaptop | 450000\nAfter'


def test_pdf_merge_and_pages(ws):
    import pymupdf
    for name in 'ab':
        path = ws.allocate('.pdf')
        with pymupdf.open() as doc:
            for i in range(3):
                doc.new_page().insert_text((72, 72), f'{name}{i + 1}')
            doc.save(path)
        ws.store(path, name + '.pdf')
    merged = tool(ws, 'merge_pdfs', file_ids=['b.pdf', 'a.pdf'])['result']
    assert merged['pages'] == 6
    part = tool(ws, 'extract_pdf_pages', file_id=merged['file_id'], pages='3-4')['result']
    with pymupdf.open(ws.get(part['file_id'])) as doc:
        assert [p.get_text().strip() for p in doc] == ['b3', 'a1']
    assert 'only 3 pages' in tool(ws, 'extract_pdf_pages', file_id='a.pdf', pages='2-9')['error']


@pytest.mark.parametrize('expression, value', [('(48500+126000)*0.12', 20940), ('1,000 - 1', 999), ('-2/4', -.5)])
def test_calculate(ws, expression, value):
    assert tool(ws, 'calculate', expression=expression)['result']['result'] == value


@pytest.mark.parametrize('expression', ['__import__("os")', '9**9**9', '1/0', 'x', ''])
def test_calculate_rejects_code(ws, expression):
    assert not tool(ws, 'calculate', expression=expression)['ok']


def test_create_document_uses_safe_name(ws):
    result = tool(ws, 'create_document', text='# Summary\n- one', name='../../summary')['result']
    assert result['name'] == 'summary.docx' and ws.get(result['file_id']).parent == ws.root


# --- storage without PostgreSQL

def test_local_storage_survives_restart(tmp_path):
    first = LocalWorkspace(tmp_path / 'u')
    name = add(first, 'notes.txt')
    first.link_delivery(name, 7)
    second = LocalWorkspace(tmp_path / 'u')
    second.cleanup()
    assert second.recent(7) == [(name, 'notes.txt')] and second.recent(8) == []
    assert second.reset() == 1 and LocalWorkspace(tmp_path / 'u').recent() == []


# --- Telegram dialogs

def test_telegram_error_logs_safe_details(monkeypatch, caplog):
    import fileai.bot as bot
    from telegram.error import Conflict

    monkeypatch.setattr(bot, 'make_llm', lambda settings: None)
    app = bot.build_app(SimpleNamespace(token='123:test', user_id=None, tracing=False, storage='local'))
    handler = next(iter(app.error_handlers))
    error = Conflict('https://api.telegram.org/bot123:secret/getUpdates')
    asyncio.run(handler(None, SimpleNamespace(error=error)))
    assert 'Conflict [polling;' in caplog.text
    assert 'stop other instances' in caplog.text
    assert '123:secret' not in caplog.text
    assert 'getUpdates' not in caplog.text


@pytest.fixture
def chat(tmp_path, monkeypatch):
    """A bot with local storage. send() delivers an update, replies collects the bot's messages."""
    import fileai.bot as bot
    monkeypatch.setattr(bot, 'ROOT', tmp_path)
    monkeypatch.setattr(bot, 'ALBUM_DELAY', .05)
    model = DemoModel(responses=[say('unused')])
    monkeypatch.setattr(bot, 'make_llm', lambda settings: model)
    app = bot.build_app(SimpleNamespace(token='123:test', user_id=None, tracing=False, storage='local'))
    replies, sent = [], []

    async def reply_text(text, reply_markup=None):
        replies.append((text, reply_markup))
        return AsyncMock(message_id=500)

    async def reply_document(stream, filename, **kwargs):
        sent.append(filename)
        return SimpleNamespace(message_id=600)

    def script(*responses):
        model.responses, model.i = list(responses), 0

    async def send(text=None, file=None, caption=None, number=1, album=None, press=None, uid=5, lang='en'):
        async def download(path):
            path.write_text(file[1], encoding='utf-8')
        remote = SimpleNamespace(download_to_drive=download)
        media = file and SimpleNamespace(file_name=file[0], file_size=9, get_file=AsyncMock(return_value=remote))
        message = SimpleNamespace(message_id=number, text=text, caption=caption, document=media, video=None,
                                  audio=None, voice=None, photo=None, media_group_id=album,
                                  reply_text=reply_text, reply_document=reply_document)
        user = SimpleNamespace(id=uid, language_code=lang)
        query = press and SimpleNamespace(data=press, message=message, answer=AsyncMock())
        update = SimpleNamespace(effective_user=user, effective_chat=SimpleNamespace(type='private'),
                                 message=message, callback_query=query)
        await app.handlers[0][-2 if press else -1].callback(update, None)
        return query

    return SimpleNamespace(send=send, script=script, replies=replies, sent=sent)


def buttons(reply):
    return [b.callback_data for row in reply[1].inline_keyboard for b in row]


def test_upload_button_runs_action(chat):
    async def scenario():
        await chat.send(file=('notes.txt', 'Solar panels.'))
        data = buttons(chat.replies[-1])
        assert all(len(b.encode()) <= 64 for b in data)  # Telegram limit
        chat.script(call('summarize_text', file_id='notes.txt'), say('Short.'), say('Saved.'), say('PASS'))
        await chat.send(press=data[0])
    asyncio.run(scenario())
    assert chat.replies[-1][0] == 'Saved.' and chat.sent == ['notes_summary.txt']


def test_delete_buttons_work_once(chat):
    async def scenario():
        await chat.send(file=('old.txt', 'x'))
        chat.script(call('delete_files', file_ids=['old.txt']), say('Deleted.'), say('PASS'))
        await chat.send(text='delete old.txt')
        text, _ = chat.replies[-1]
        yes = buttons(chat.replies[-1])[0]
        assert 'old.txt' in text
        await chat.send(press=yes)
        assert chat.replies[-1][0] == 'Deleted.'
        again = await chat.send(press=yes)
        assert 'expired' in again.answer.await_args.args[0]
        stranger = await chat.send(press=yes, uid=6)
        assert 'expired' in stranger.answer.await_args.args[0]
    asyncio.run(scenario())


def test_album_caption_sees_all_files(chat, monkeypatch):
    seen = []
    original = FileAgent.run
    monkeypatch.setattr(FileAgent, 'run', lambda self, text, *a: seen.append(text) or original(self, text, *a))

    async def scenario():
        chat.script(say('ok'), say('PASS'))
        await asyncio.gather(chat.send(file=('1.txt', 'a'), caption='merge', number=1, album='g'),
                             chat.send(file=('2.txt', 'b'), number=2, album='g'))
    asyncio.run(scenario())
    assert len(seen) == 1 and seen[0].count('Uploaded file ID') == 2


def test_model_failure_is_reported(chat):
    async def scenario():
        chat.script()  # an empty script makes the model raise
        await chat.send(text='hello')
    asyncio.run(scenario())
    assert 'request failed' in chat.replies[-1][0]
    assert 'file format' not in chat.replies[-1][0]


def test_model_connection_error_is_private(chat, monkeypatch, caplog):
    from openai import APIConnectionError
    import httpx

    def fail(*args, **kwargs):
        raise APIConnectionError(request=httpx.Request('POST', 'https://example.org/secret-token'))

    monkeypatch.setattr(FileAgent, 'run', fail)
    asyncio.run(chat.send(text='hello'))
    assert 'Could not reach' in chat.replies[-1][0]
    assert 'secret-token' not in caplog.text
    assert 'APIConnectionError' in caplog.text


def test_missing_database_gives_a_short_hint(monkeypatch):
    import fileai.bot as bot
    monkeypatch.setenv('DATABASE_URL', 'postgresql://someone:secret@127.0.0.1:1/fileai')
    monkeypatch.setattr(bot, 'make_llm', lambda settings: DemoModel(responses=[]))
    app = bot.build_app(SimpleNamespace(token='123:test', user_id=None, tracing=False))
    with pytest.raises(SystemExit, match='STORAGE=local') as error:
        asyncio.run(app.post_init(app))
    assert 'secret' not in str(error.value) and 'someone' not in str(error.value)


# --- English only (the default of the bot)

def test_bot_uses_english_regardless_of_locale(chat, monkeypatch):
    prompts = []

    async def scenario():
        await chat.send(file=('notes.txt', 'Solar panels.'), lang='de')
        chat.script(say('Short.'), say('PASS'))
        original = DemoModel._generate
        monkeypatch.setattr(DemoModel, '_generate', lambda self, messages, *a, **k: (
            prompts.append(messages[0].content), original(self, messages, *a, **k))[1])
        await chat.send(text='Summarize this document', lang='de')
        await chat.send(text='Remove the watermark', lang='de')
        await chat.send(text='Clear my database', lang='de')
        await chat.send(text='Remove the watermark', lang='de')
    asyncio.run(scenario())
    assert 'Always answer in English' in prompts[0]
    assert 'Send a photo or video' in chat.replies[-1][0]
    assert 'Files deleted: 1' in chat.replies[-3][0]


@pytest.mark.parametrize('mode', ['none', 'simple', 'full'])
def test_evaluation_uses_english_in_every_mode(ws, mode, monkeypatch):
    prompts = []
    original = DemoModel._generate

    def capture(self, messages, *args, **kwargs):
        prompts.append(messages[0].content)
        return original(self, messages, *args, **kwargs)

    monkeypatch.setattr(DemoModel, '_generate', capture)
    agent = FileAgent(ws, DemoModel(responses=[say('Hello')]), mode)
    agent.invoke('Hello')
    assert 'Always answer in English' in prompts[0]


def test_stranger_learns_the_reason_once(tmp_path, monkeypatch, capsys):
    import fileai.bot as bot
    monkeypatch.setattr(bot, 'ROOT', tmp_path)
    monkeypatch.setattr(bot, 'make_llm', lambda settings: DemoModel(responses=[]))
    app = bot.build_app(SimpleNamespace(token='123:test', user_id=42, tracing=False, storage='local'))
    message = SimpleNamespace(text='hi', reply_text=AsyncMock())
    update = SimpleNamespace(effective_user=SimpleNamespace(id=77, language_code='en'), message=message,
                             effective_chat=SimpleNamespace(type='private'))
    asyncio.run(app.handlers[0][-1].callback(update, None))
    message.reply_text.assert_not_called()
    asyncio.run(app.handlers[0][0].callback(update, None))
    assert '77' in message.reply_text.await_args.args[0] and '42' not in message.reply_text.await_args.args[0]
    assert 'This bot is private.' in message.reply_text.await_args.args[0]
    message.reply_text.assert_awaited_once()
    assert 'Telegram ID 77' not in capsys.readouterr().out
    assert not (tmp_path / 'storage').exists()


def test_second_copy_of_the_bot_is_explained(monkeypatch, caplog):
    import fileai.bot as bot
    from telegram.error import Conflict
    monkeypatch.setattr(bot, 'make_llm', lambda settings: DemoModel(responses=[]))
    app = bot.build_app(SimpleNamespace(token='123:test', user_id=42, tracing=False, storage='local'))
    handler = next(iter(app.error_handlers))
    asyncio.run(handler(None, SimpleNamespace(error=Conflict('terminated by other getUpdates request'))))
    assert 'Another copy' in caplog.text
