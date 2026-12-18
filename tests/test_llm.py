"""Gemini and Claude run the whole graph against a local server that copies their wire format."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from fileai import llm
from fileai.agent import FileAgent
from fileai.storage import Workspace

QUERY = {'query': 'penalty'}


@pytest.fixture
def server(monkeypatch):
    """Replies are played in order; requests keeps what the client has sent."""
    state = SimpleNamespace(replies=[], requests=[], status=200)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            state.requests.append(json.loads(self.rfile.read(int(self.headers['content-length']))))
            body = json.dumps(state.replies.pop(0)).encode()
            self.send_response(state.status)
            self.send_header('content-type', 'application/json')
            self.send_header('content-length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    state.url = f'http://127.0.0.1:{http.server_port}'
    for name in ('LLM_BASE_URL', 'LLM_RPM', 'HTTP_PROXY', 'http_proxy', 'ALL_PROXY', 'all_proxy'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('NO_PROXY', '127.0.0.1')
    yield state
    http.shutdown()


def gemini(*parts):
    return {'candidates': [{'content': {'role': 'model', 'parts': list(parts)}, 'finishReason': 'STOP'}],
            'usageMetadata': {'promptTokenCount': 1, 'candidatesTokenCount': 1, 'totalTokenCount': 2}}


def claude(*blocks):
    return {'id': 'm', 'type': 'message', 'role': 'assistant', 'model': 'claude-haiku-5-5', 'content': list(blocks),
            'stop_reason': 'end_turn', 'stop_sequence': None, 'usage': {'input_tokens': 1, 'output_tokens': 1}}


def connect(server, model, **options):
    def local(chat):
        field = 'base_url' if model.startswith('gemini') else 'anthropic_api_url'
        return lambda **kwargs: chat(**kwargs, **{field: server.url})
    return llm.make_llm(SimpleNamespace(model=model, api_key='x'), wrap=local, **options)


def agent_with_file(tmp_path, model):
    ws = Workspace(tmp_path / 'files')
    path = ws.allocate('.txt')
    path.write_text('The penalty is 0.1% per day.')
    ws.store(path, 'contract.txt')
    return FileAgent(ws, model), json.dumps(ws.recent())


def test_gemini_full_run(server, tmp_path):
    signature = 'c2lnbmF0dXJl'
    server.replies = [gemini({'functionCall': {'name': 'search_documents', 'args': QUERY}, 'thoughtSignature': signature}),
                      gemini({'text': '0.1% per day.'}), gemini({'text': 'PASS'})]
    agent, files = agent_with_file(tmp_path, connect(server, 'gemini-3.5-flash-lite'))
    assert agent.invoke('What is the penalty?', files) == '0.1% per day.'
    assert agent.stats['llm_calls'] == 3
    first, second, review = server.requests
    assert len(first['tools'][0]['functionDeclarations']) == 23
    assert 'contract.txt' in json.dumps(first['systemInstruction'])
    # Gemini 3 rejects the next request if the signature of the tool call is lost.
    assert signature in json.dumps(second['contents']) and '0.1% per day' in json.dumps(second['contents'])
    assert 'tools' not in review


def test_claude_full_run_with_empty_draft(server, tmp_path):
    thinking = {'type': 'thinking', 'thinking': '', 'signature': 'sig'}
    server.replies = [claude(thinking, {'type': 'tool_use', 'id': 't1', 'name': 'search_documents', 'input': QUERY}),
                      claude(), claude({'type': 'text', 'text': '0.1% per day.'}), claude({'type': 'text', 'text': 'PASS'})]
    agent, files = agent_with_file(tmp_path, connect(server, 'claude-haiku-5-5'))
    assert agent.invoke('What is the penalty?', files) == '0.1% per day.'
    assert agent.stats['rejected_drafts'] == 1 and len(server.requests) == 4
    for request in server.requests:
        assert 'temperature' not in request and 'top_p' not in request
        assert all(message['content'] for message in request['messages'])
    assert 'sig' in json.dumps(server.requests[1]['messages'])


@pytest.mark.parametrize('model, body', [
    ('gemini-3.5-flash-lite', {'error': {'code': 429, 'message': 'quota', 'status': 'RESOURCE_EXHAUSTED'}}),
    ('claude-haiku-5-5', {'type': 'error', 'error': {'type': 'rate_limit_error', 'message': 'limit'}})])
def test_rate_limits_are_recognised_and_not_repeated(server, model, body):
    server.status, server.replies = 429, [body] * 5
    with pytest.raises(llm.RATE_LIMIT):
        connect(server, model, max_retries=0).invoke('Hi')
    assert len(server.requests) == 1


def test_provider_and_key_follow_the_model(monkeypatch):
    for name in ('LLM_BASE_URL', *llm.KEYS.values()):
        monkeypatch.delenv(name, raising=False)
    assert [llm.provider(m) for m in ('gemini-3.5-flash-lite', 'claude-haiku-5-5', 'z-ai/glm-5.3:free', 'google/gemini-x')
            ] == ['gemini', 'anthropic', 'openai', 'openai']
    with pytest.raises(ValueError, match='GEMINI_API_KEY'):
        llm.api_key('gemini-3.5-flash-lite')
