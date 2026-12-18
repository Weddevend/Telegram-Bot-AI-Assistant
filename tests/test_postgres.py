"""Set FILEAI_TEST_DATABASE_URL to exercise a disposable Postgres test database."""
import os
import secrets

import pytest

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo
from fileai.postgres import PostgresWorkspace, UserDatabases


@pytest.fixture
def databases():
    dsn = os.getenv('FILEAI_TEST_DATABASE_URL')
    if not dsn:
        pytest.skip('Requires a PostgreSQL test database')
    name = 'fileai_test_' + secrets.token_hex(12)
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))
        catalog = UserDatabases(make_conninfo(dsn, dbname=name))
        try:
            catalog.initialize()
            yield catalog
        finally:
            with psycopg.connect(catalog.dsn) as db:
                children = db.execute("""
                    SELECT db_name FROM fileai_user_databases WHERE db_name <> current_database()
                    UNION SELECT db_name FROM fileai_empty_databases
                """).fetchall()
            for child, in children:
                assert child.startswith('fileai_user_')
                admin.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(child)))
            admin.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(name)))


def test_followup_after_restart(databases):
    owner = 123
    first = PostgresWorkspace(databases, owner)
    try:
        source = first.allocate('.txt')
        source.write_bytes(b'original')
        first.store(source, 'notes.txt', 10)
        result = first.allocate('.txt')
        result.write_bytes(b'edited')
        first.publish(result)
        first.link_delivery(result.name, 11)
        second = PostgresWorkspace(databases, owner)
        assert second.recent()[0][0] == result.name
        assert second.recent(10)[0] == (source.name, 'notes.txt')
        assert second.recent(1234) == []
        assert second.get(result.name).read_bytes() == b'edited'
        second.reset()
        assert first.recent() == []
    finally:
        first.reset()


def test_legacy_and_new_users_have_distinct_databases(databases):
    legacy_id = 'a'*32 + '.txt'
    with psycopg.connect(databases.dsn) as db:
        db.execute('INSERT INTO fileai_files(owner_id,file_id,label,payload,message_id) VALUES (%s,%s,%s,%s,%s)',
                   (41, legacy_id, 'notes.txt', b'original', 10))
    databases.initialize()
    first = PostgresWorkspace(databases, 41)
    second = PostgresWorkspace(databases, 42)
    assert second.recent() == [] and databases.lookup(42) is None
    assert first.get(legacy_id).read_bytes() == b'original'
    assert first.root != second.root
    upload = second.allocate('.txt')
    upload.write_bytes(b'second')
    second.store(upload, 'notes.txt', 10)
    with first.connect() as a, second.connect() as b:
        assert a.info.dbname != b.info.dbname
    assert second.recent(10) == [(upload.name, 'notes.txt')]
    assert first.recent(10) == [(legacy_id, 'notes.txt')]
    with pytest.raises(ValueError, match='File unavailable'):
        second.get(legacy_id)
    with pytest.raises(ValueError, match='File unavailable'):
        first.get(upload.name)
    first.reset()
    assert databases.lookup(41) is None
    databases.initialize()
    assert databases.lookup(41) is None
    assert first.recent() == []
    assert PostgresWorkspace(databases, 42).get(upload.name).read_bytes() == b'second'


def test_concurrent_provisioning_reuses_database(databases):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as pool:
        left, right = pool.map(databases.provision, [333, 333])
    assert left == right == databases.lookup(333)


@pytest.mark.parametrize('request_text', [None, 'нужно очистить дб', 'Удали все мои данные!'])
def test_private_chats_do_not_share_history_files_or_reset(databases, monkeypatch, request_text):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    import fileai.bot as bot
    from fileai.demo import DemoModel

    monkeypatch.setenv('DATABASE_URL', databases.dsn)
    monkeypatch.setattr(bot, 'make_llm', lambda settings: DemoModel(responses=[]))
    agents = {}
    original = bot.FileAgent

    def make_agent(ws, llm, **kwargs):
        agents[ws.owner] = original(ws, llm, **kwargs)
        return agents[ws.owner]

    monkeypatch.setattr(bot, 'FileAgent', make_agent)
    app = bot.build_app(SimpleNamespace(token='123:test', user_id=None, tracing=False))
    commands = {name: h.callback for h in app.handlers[0] for name in getattr(h, 'commands', ())}

    async def send(uid, command=None, text=None):
        async def download(path):
            path.write_text(str(uid))

        remote = SimpleNamespace(download_to_drive=download)
        media = SimpleNamespace(file_name='notes.txt', file_size=3, get_file=AsyncMock(return_value=remote))
        message = SimpleNamespace(message_id=1, text=text, caption=None, document=None if text else media, video=None,
                                  audio=None, voice=None, photo=None, reply_text=AsyncMock())
        update = SimpleNamespace(effective_user=SimpleNamespace(id=uid),
                                 effective_chat=SimpleNamespace(type='private'), message=message)
        callback = commands[command] if command else app.handlers[0][-1].callback
        await callback(update, None)
        return message.reply_text.await_args.args[0]

    async def scenario():
        await app.post_init(app)
        a = (await send(101)).split()[-1]
        b = (await send(202)).split()[-1]
        assert a != b
        listing = await send(101, 'files')
        assert a in listing and b not in listing
        assert a in agents[101].history.messages[0].content
        assert b in agents[202].history.messages[0].content
        if request_text:
            reply = await send(101, text=request_text)
        else:
            reply = await send(101, 'reset')
        assert 'Удалено файлов: 1' in reply
        assert databases.lookup(101) is None
        assert not agents[101].history.messages
        assert b in agents[202].history.messages[0].content
        assert (await send(101, 'files')).startswith('Файлов нет')
        assert b in await send(202, 'files')
        assert 'Удалено файлов: 0' in await send(101, text='очисти бд')
        assert databases.lookup(101) is None
        assert 'Удалено файлов: 1' in await send(202, text='очисти базу данных')

    asyncio.run(scenario())


def test_clear_user_erases_results_and_binding_before_reuse(databases):
    first = PostgresWorkspace(databases, 101)
    src = first.allocate('.txt')
    src.write_bytes(b'original')
    first.store(src, 'source.txt', 1)
    output = first.allocate('.txt')
    output.write_bytes(b'processed')
    first.publish(output)
    first.link_delivery(output.name, 2)
    previous_dsn = first.dsn
    assert first.reset() == 2
    assert not first.deliveries and not list(first.root.iterdir())
    assert databases.lookup(101) is None
    with psycopg.connect(previous_dsn) as db:
        assert db.execute('SELECT count(*) FROM fileai_files').fetchone() == (0,)
    second = PostgresWorkspace(databases, 202)
    path = second.allocate('.txt')
    path.write_bytes(b'another user')
    second.store(path, 'source.txt', 1)
    assert second.dsn == previous_dsn
    assert second.recent() == [(path.name, 'source.txt')]
    with pytest.raises(ValueError, match='File unavailable'):
        second.get(output.name)
    assert first.reset() == 0
    assert PostgresWorkspace(databases, 202).get(path.name).read_bytes() == b'another user'


def test_agent_deletes_one_file_by_name_after_confirmation(databases):
    import json
    from langchain_core.messages import AIMessage
    from fileai.agent import FileAgent
    from fileai.demo import DemoModel

    ws = PostgresWorkspace(databases, 77)
    for number, name in enumerate(('old.txt', 'keep.txt'), 1):
        path = ws.allocate('.txt')
        path.write_bytes(name.encode())
        ws.store(path, name, number)
    ws.clear_cache()
    call = {'name': 'delete_files', 'args': {'file_ids': ['OLD.txt']}, 'id': '1', 'type': 'tool_call'}
    agent = FileAgent(ws, DemoModel(responses=[AIMessage('', tool_calls=[call]), AIMessage('Done'), AIMessage('PASS')]))
    assert agent.run('delete old.txt', json.dumps(ws.recent())).confirm == ['old.txt']
    assert len(ws.recent()) == 2
    assert agent.resume(True).text == 'Done'
    assert [name for _, name in ws.recent()] == ['keep.txt']
    assert ws.get('keep.txt').read_bytes() == b'keep.txt'
