import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from fileai.storage import Workspace, youtube_url
from fileai.tools import build_tools
from fileai.agent import FileAgent, History, Reply
from fileai.bot import is_owner

class ToolModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self

@pytest.fixture
def ws(tmp_path):
    return Workspace(tmp_path / 'private')

@pytest.fixture
def tools(ws):
    llm = ToolModel(responses=[AIMessage(content='A concise summary.')])
    return {t.name: t for t in build_tools(ws, llm)}


def invoke(tools, name, **args):
    return json.loads(tools[name].invoke(args))

@pytest.mark.parametrize('value', ['../.env', '/etc/passwd', '.env', 'a'*32+'.txt/../.env'])
def test_path_traversal(ws, value):
    with pytest.raises(ValueError):
        ws.get(value)


def test_symlink_block(ws, tmp_path):
    target = tmp_path / 'secret.txt'
    target.write_text('private')
    path = ws.root / ('a'*32+'.txt')
    path.symlink_to(target)
    with pytest.raises(ValueError):
        ws.get(path.name)

@pytest.mark.parametrize('url', ['http://youtube.com/watch?v=jNQXAC9IVRw', 'https://youtube.com.evil.com/watch?v=jNQXAC9IVRw', 'https://localhost/a', 'https://user@youtube.com/watch?v=jNQXAC9IVRw', 'https://youtube.com/playlist?list=a'])
def test_urls_rejected(url):
    with pytest.raises(ValueError):
        youtube_url(url)


def test_url_canonicalized():
    assert youtube_url('https://youtu.be/jNQXAC9IVRw?list=abc') == 'https://www.youtube.com/watch?v=jNQXAC9IVRw'


def test_image_pdf_text_summary(ws, tools):
    from PIL import Image
    import pymupdf
    path = ws.allocate('.png')
    Image.new('RGB', (100, 100), 'red').save(path)
    compressed = invoke(tools, 'compress_image', file_id=path.name)
    assert compressed['ok']
    assert ws.get(compressed['result']['file_id']).suffix == '.jpg'
    pdf = invoke(tools, 'images_to_pdf', file_ids=[path.name, path.name])
    with pymupdf.open(ws.get(pdf['result']['file_id'])) as doc:
        assert len(doc) == 2
    textpdf = ws.allocate('.pdf')
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72,72), 'A test document about renewable energy.')
        doc.save(textpdf)
    extracted = invoke(tools, 'extract_pdf_text', file_id=textpdf.name)
    fid = extracted['result']['file_id']
    assert 'renewable' in ws.get(fid).read_text()
    summary = invoke(tools, 'summarize_text', file_id=fid)
    assert summary['ok'] and 'concise' in summary['result']['summary']


def test_validation_and_errors(tools):
    assert not invoke(tools, 'compress_image', file_id='missing', quality=999)['ok']
    assert isinstance(tools['compress_image'].invoke({'file_id':'missing','quality':'bad'}), str)
    assert not invoke(tools, 'get_video_info', url='https://localhost/secret')['ok']
    assert len(tools) == 23
    for t in tools.values():
        assert t.description and t.args_schema.model_json_schema()['properties']


def test_agent_tool_call_and_followup(ws):
    responses = [
        AIMessage(content='', tool_calls=[{'name':'compress_image','args':{'file_id':'missing'},'id':'call1','type':'tool_call'}]),
        AIMessage(content='Please upload the image.'),
        AIMessage(content='PASS'),
        AIMessage(content='You asked to compress an image.')]
    model = ToolModel(responses=responses)
    agent = FileAgent(ws, model)
    assert 'upload' in agent.invoke('Compress my image.')
    assert 'compress' in agent.invoke('What did I ask?')
    assert len(agent.history.messages) == 4
    assert isinstance(agent.history.messages[0], HumanMessage)


def test_owner_only_private_chat():
    update = SimpleNamespace(effective_user=SimpleNamespace(id=42), effective_chat=SimpleNamespace(type='private'))
    assert is_owner(update, 42)
    assert not is_owner(update, 43)
    update.effective_chat.type = 'group'
    assert not is_owner(update, 42)


def test_reset_and_expiry(ws):
    p = ws.allocate('.txt')
    p.write_text('data')
    ws.cleanup(age=-1)
    assert not p.exists()
    ws.reset()
    assert not list(ws.root.iterdir())


def test_oembed_mock(tools, monkeypatch):
    import httpx
    def get(url, **kwargs):
        assert url == 'https://www.youtube.com/oembed'
        return httpx.Response(200, json={'title':'Public demo','html':'untrusted embed'}, request=httpx.Request('GET', url))
    monkeypatch.setattr(httpx, 'get', get)
    result = invoke(tools, 'get_video_info', url='https://youtu.be/jNQXAC9IVRw')
    assert result['result']['title'] == 'Public demo'
    assert 'html' not in result['result']


def test_trace_privacy(monkeypatch):
    import fileai.tracing as tracing
    records = []
    monkeypatch.setattr(tracing, 'Client', lambda **kwargs: SimpleNamespace(create_run=lambda **data: records.append(data)))
    with pytest.raises(RuntimeError):
        with tracing.PrivateTrace(True).request():
            raise RuntimeError('secret source text')
    assert len(records) == 1
    assert 'secret source text' not in str(records)
    assert records[0]['inputs'] == {} and records[0]['outputs'] == {}


def test_invalid_upload_pdf_is_safe(ws, tools):
    p = ws.allocate('.pdf')
    p.write_bytes(b'not a PDF /private/secret')
    result = invoke(tools, 'extract_pdf_text', file_id=p.name)
    assert not result['ok'] and '/private' not in str(result)


def test_empty_scanned_pdf(ws, tools):
    import pymupdf
    p = ws.allocate('.pdf')
    with pymupdf.open() as doc:
        doc.new_page()
        doc.save(p)
    result = invoke(tools, 'extract_pdf_text', file_id=p.name)
    assert result['ok'] and 'OCR' in result['result']['notice']


def test_subprocess_errors_sanitized(monkeypatch):
    import subprocess
    from fileai.storage import run
    def fail(*args, **kwargs):
        assert isinstance(args[0], list)
        assert not kwargs.get('shell')
        raise subprocess.CalledProcessError(1, args[0], stderr='private')
    monkeypatch.setattr(subprocess, 'run', fail)
    with pytest.raises(ValueError, match='Processing failed'):
        run(['ffmpeg', 'input'])


def test_limits(ws, tools, monkeypatch):
    import fileai.storage as storage
    p = ws.allocate('.txt')
    p.write_text('large')
    monkeypatch.setattr(storage, 'MAX_OUTPUT', 2)
    with pytest.raises(ValueError):
        ws.publish(p)
    assert not p.exists()
    assert not invoke(tools, 'summarize_text', text='x'*80001)['ok']


def test_bot_denies_unauthorized_without_network(tmp_path, monkeypatch):
    import asyncio
    import fileai.bot as bot
    from unittest.mock import MagicMock
    database = MagicMock()
    database.allocate.side_effect = Workspace(tmp_path).allocate
    monkeypatch.setattr(bot, 'PostgresWorkspace', lambda dsn, owner: database)
    monkeypatch.setattr(bot, 'make_llm', lambda settings: ToolModel(responses=[AIMessage(content='ok')]))
    app = bot.build_app(SimpleNamespace(token='123:local-test',user_id=42,tracing=False))
    update = SimpleNamespace(effective_user=SimpleNamespace(id=99), effective_chat=SimpleNamespace(type='private'), message=None)
    for handler in app.handlers[0]:
        asyncio.run(handler.callback(update, None))


def test_captionless_upload_enters_memory(tmp_path, monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock
    import fileai.bot as bot
    from unittest.mock import MagicMock
    database = MagicMock()
    database.allocate.side_effect = Workspace(tmp_path).allocate
    monkeypatch.setattr(bot, 'PostgresWorkspace', lambda dsn, owner: database)
    monkeypatch.setattr(bot, 'make_llm', lambda settings: None)
    agent = SimpleNamespace(history=History())
    monkeypatch.setattr(bot, 'FileAgent', lambda ws, llm, **kwargs: agent)
    app=bot.build_app(SimpleNamespace(token='123:local-test', user_id=42, tracing=False))
    async def download(path):
        path.write_text('test')
    remote=SimpleNamespace(download_to_drive=download)
    media=SimpleNamespace(file_name='notes.txt', file_size=4, get_file=AsyncMock(return_value=remote))
    message=SimpleNamespace(message_id=11,text=None,caption=None,document=media,video=None,audio=None,voice=None,photo=None,reply_text=AsyncMock())
    update=SimpleNamespace(effective_user=SimpleNamespace(id=42),effective_chat=SimpleNamespace(type='private'),message=message)
    asyncio.run(app.handlers[0][-1].callback(update,None))
    assert database.store.call_args.args[1:] == ("notes.txt", 11)
    assert len(agent.history.messages)==2
    assert 'Uploaded file ID:' in agent.history.messages[0].content


def test_external_docx_relationship_rejected(ws, tools):
    import zipfile
    p=ws.allocate('.docx')
    with zipfile.ZipFile(p,'w') as archive:
        archive.writestr('word/document.xml','<document/>')
        archive.writestr('word/_rels/document.xml.rels', "<Relationships><Relationship TargetMode = 'External' Target='https://example.org'/></Relationships>")
    assert not invoke(tools,'docx_to_pdf',file_id=p.name)['ok']


def test_followup_passes_replied_file_to_agent(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock, MagicMock
    import fileai.bot as bot

    database = MagicMock()
    database.recent.return_value = [('a' * 32 + '.pdf', 'lecture.pdf')]
    agent = MagicMock()
    agent.run.return_value = Reply('ok')
    monkeypatch.setattr(bot, 'PostgresWorkspace', lambda dsn, owner: database)
    monkeypatch.setattr(bot, 'make_llm', lambda settings: None)
    monkeypatch.setattr(bot, 'FileAgent', lambda ws, llm, **kwargs: agent)
    app = bot.build_app(SimpleNamespace(token='123:test', user_id=42, tracing=False))
    message = SimpleNamespace(text='переделай файл', document=None, video=None, audio=None,
                              voice=None, photo=None, reply_text=AsyncMock(),
                              reply_to_message=SimpleNamespace(message_id=55, document=True))
    update = SimpleNamespace(effective_user=SimpleNamespace(id=42),
                             effective_chat=SimpleNamespace(type='private'), message=message)
    asyncio.run(app.handlers[0][-1].callback(update, None))
    database.recent.assert_called_once_with(55)
    assert json.loads(agent.run.call_args.args[1])[0][1] == 'lecture.pdf'


def test_watermark_direct_request(ws):
    import cv2
    import numpy as np
    frame = np.full((240, 480, 3), 110, dtype=np.uint8)
    cv2.putText(frame, 'WATERMARK', (42,135), cv2.FONT_HERSHEY_SIMPLEX, 2, (170,)*3, 3)
    source = ws.allocate('.png')
    cv2.imwrite(str(source), frame)
    agent = FileAgent(ws, ToolModel(responses=[]))
    context = json.dumps([[source.name, 'photo.png']])
    assert '/authorize' not in agent.invoke('удали водяной знак', context)
    assert len(ws.deliveries) == 1
    edited = cv2.imread(str(ws.get(ws.deliveries[0])))
    assert edited[60:150].max() < 125


@pytest.mark.parametrize('raw, expected', [(None, None), ('', None), ('  ', None), (' 42 ', 42)])
def test_optional_telegram_id(monkeypatch, raw, expected):
    from fileai.config import Settings
    monkeypatch.setattr('fileai.config.load_dotenv', lambda path: None)
    for name in ('TELEGRAM_BOT_TOKEN', 'OPENROUTER_API_KEY', 'MODEL_NAME'):
        monkeypatch.setenv(name, 'test')
    if raw is None:
        monkeypatch.delenv('ALLOWED_TELEGRAM_USER_ID', raising=False)
    else:
        monkeypatch.setenv('ALLOWED_TELEGRAM_USER_ID', raw)
    assert Settings.load().user_id == expected


@pytest.mark.parametrize('raw', ['0', '-2', 'abc', '42,43', str(2**63)])
def test_invalid_telegram_id_never_opens_access(monkeypatch, raw):
    from fileai.config import Settings
    monkeypatch.setenv('ALLOWED_TELEGRAM_USER_ID', raw)
    with pytest.raises(ValueError, match='ALLOWED_TELEGRAM_USER_ID'):
        Settings.load()


def test_public_access_only_in_private_chats():
    update = SimpleNamespace(effective_user=SimpleNamespace(id=123), effective_chat=SimpleNamespace(type='private'))
    assert is_owner(update, None)
    update.effective_chat.type = 'supergroup'
    assert not is_owner(update, None)
    update.effective_chat.type = 'private'
    update.effective_user = None
    assert not is_owner(update, None)


@pytest.mark.parametrize('text', [
    'Очисти БД', 'нужно очистить дб', 'Очистить мою базу данных!',
    'Пожалуйста, удали все мои данные.', 'очисти БД от всех моих данных',
    'Сотри мои данные из базы данных', 'Clear my database', 'delete all my data',
])
def test_clear_direct_request(text):
    from fileai.bot import is_reset_request
    assert is_reset_request(SimpleNamespace(text=text))


@pytest.mark.parametrize('text', [
    'не очищай бд', 'как очистить базу данных?', 'очистить БД?', '«очисти БД»',
    'удали файл', 'удали все данные другого пользователя', 'переведи: очисти БД',
    'очисти БД кроме последнего файла', 'очисти базу если я скажу да', None,
])
def test_clear_only_explicit_instructions(text):
    from fileai.bot import is_reset_request
    assert not is_reset_request(SimpleNamespace(text=text, caption='очисти БД'))
    assert not is_reset_request(SimpleNamespace(text='очисти БД', forward_origin=object()))


def test_failed_cleanup_does_not_report_success(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock, MagicMock
    import fileai.bot as bot

    storage = MagicMock()
    storage.reset.side_effect = [RuntimeError('private failure'), 3]
    agent = MagicMock()
    monkeypatch.setattr(bot, 'PostgresWorkspace', lambda databases, owner: storage)
    monkeypatch.setattr(bot, 'make_llm', lambda settings: None)
    monkeypatch.setattr(bot, 'FileAgent', lambda ws, llm, **kwargs: agent)
    app = bot.build_app(SimpleNamespace(token='123:test', user_id=42, tracing=False))
    message = SimpleNamespace(text='Очисти БД', reply_text=AsyncMock())
    update = SimpleNamespace(effective_user=SimpleNamespace(id=42),
                             effective_chat=SimpleNamespace(type='private'), message=message)
    handle = app.handlers[0][-1].callback
    asyncio.run(handle(update, None))
    reply = message.reply_text.await_args.args[0]
    assert 'Не удалось' in reply and 'private failure' not in reply
    agent.history.clear.assert_not_called()
    asyncio.run(handle(update, None))
    assert 'Удалено файлов: 3' in message.reply_text.await_args.args[0]
    agent.history.clear.assert_called_once()
    agent.run.assert_not_called()


@pytest.mark.parametrize('left, words', [(0, 'EMPTY'), (12, 'MODEL IS BUSY')])
def test_rate_limit_explanation(monkeypatch, left, words):
    import httpx
    from fileai.doctor import explain_rate_limit
    monkeypatch.delenv('LLM_BASE_URL', raising=False)
    monkeypatch.setenv('OPENROUTER_API_KEY', 'secret-key')
    quota = {'used': 50 - left, 'limit': 50, 'remaining': left}
    monkeypatch.setattr(httpx, 'get', lambda url, **kwargs: httpx.Response(
        200, json={'data': {'free_model_daily_requests': quota}}, request=httpx.Request('GET', url)))
    message = explain_rate_limit(RuntimeError())
    assert words in message and 'secret-key' not in message
    monkeypatch.setattr(httpx, 'get', lambda url, **kwargs: 1 / 0)
    assert 'Could not read' in explain_rate_limit(RuntimeError())


def test_find_model_lists_only_models_that_call_tools(monkeypatch, capsys):
    import time
    import httpx
    import fileai.doctor as doctor
    ids = ['a/slow:free', 'b/busy:free', 'c/fast:free', 'd/notools:free', 'e/paid']
    catalog = [{'id': i, 'supported_parameters': [] if 'notools' in i else ['tools']} for i in ids]
    monkeypatch.setattr(httpx, 'get', lambda url, **kwargs: httpx.Response(
        200, json={'data': catalog}, request=httpx.Request('GET', url)))
    busy = RuntimeError()
    busy.status_code = 429
    answers = {'a/slow:free': (9, True, None), 'b/busy:free': (1, False, busy), 'c/fast:free': (2, True, None)}
    monkeypatch.setattr(doctor, 'probe', lambda name, timeout: answers[name])
    monkeypatch.setattr(doctor, 'explain_rate_limit', lambda **kwargs: '')
    monkeypatch.setattr(time, 'sleep', lambda seconds: None)
    doctor.find_model()
    result = capsys.readouterr().out.split('These work now')[1]
    assert result.index('c/fast') < result.index('a/slow') and 'busy' not in result
