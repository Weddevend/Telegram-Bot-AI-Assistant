r"""LangGraph agent.

    START -> agent --tool calls--> tools ---------> agent
               |        \--delete--> confirm --yes--> tools
               |                        \-----no----> agent
               \--draft answer--> review --PASS--> END
                                     \----FAIL---> agent   (at most MAX_REVISIONS times)

Three modes are used in the evaluation: 'none' (LLM without tools), 'simple' (agent and tools,
no confirm or review nodes) and 'full' (the graph above, used by the Telegram bot).
"""
import json
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, TypedDict
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

from .llm import RATE_LIMIT, make_llm  # noqa: F401  (make_llm is imported from here)
from .prompts import ENGLISH, FEEDBACK, FILES, NO_TOOLS, REVIEW, SYSTEM
from .storage import ToolError
from .tools import NEEDS_CONFIRMATION, build_tools

MODES = ('none', 'simple', 'full')
MAX_TURNS = 12       # LLM turns in the agent node per request
MAX_REVISIONS = 2    # how many times the review may send the draft back
MAX_SECONDS = 1100
LIMIT_TEXT = {'ru': 'Не удалось закончить задачу за отведённое число шагов. Попробуй разбить её на части.',
              'en': 'I could not finish this within the step limit. Try splitting the task into parts.'}

WATERMARK_TEXT = {
    'ru': {'no_file': 'Пришли фото или видео для обработки.',
           'wrong_file': 'Ответь на фото или видео, которое нужно обработать.',
           'done': 'Готово, отправляю обработанный файл.',
           'not_found': 'Не удалось автоматически распознать водяной знак. Исходный файл сохранён.'},
    'en': {'no_file': 'Send a photo or video to process.',
           'wrong_file': 'Reply to the photo or video that should be processed.',
           'done': 'Done, sending the processed file.',
           'not_found': 'The watermark could not be detected automatically. The original file is kept.'}}

# Only short, standalone requests can skip the language model.
WATERMARK_REQUEST = re.compile(
    r'(?:пожалуйста,?\s+)?(?:удали|убери|удалить|убрать|сотри)\s+'
    r'(?:водяно[йи]\s+знак|водяные\s+знаки|в[ао]термарк(?:у)?|watermark)'
    r'(?:\s+(?:с|на)\s+(?:фото|видео|картинке|картинки))?(?:,?\s+пожалуйста)?'
)


class State(TypedDict):
    messages: Annotated[list, add_messages]
    turns: int
    revisions: int
    passed: bool


@dataclass
class Reply:
    text: str
    confirm: list[str] | None = None  # names of files waiting for the user's yes or no


class History:
    """Short chat memory of one user; cleared by /reset and lost on restart."""

    def __init__(self):
        self.messages = []

    def add_user_message(self, text):
        self.messages.append(HumanMessage(text))

    def add_ai_message(self, text):
        self.messages.append(AIMessage(text))

    def clear(self):
        self.messages = []


class LLMCounter(BaseCallbackHandler):
    """Counts every model call, including the ones made inside summarize_text."""

    def __init__(self):
        self.calls = 0

    def on_chat_model_start(self, *args, **kwargs):
        self.calls += 1


def text_of(message) -> str:
    content = message.content
    if isinstance(content, list):  # some providers return typed blocks
        content = ''.join(b.get('text', '') for b in content if isinstance(b, dict))
    return content.strip()


class FileAgent:
    def __init__(self, workspace, llm, mode='full', english_only=False):
        """english_only: answer in English whatever language the user writes in."""
        if mode not in MODES:
            raise ValueError(f'mode must be one of {MODES}')
        self.workspace = workspace
        self.mode = mode
        self.english_only = english_only
        self.history = History()
        self.tools = {tool.name: tool for tool in build_tools(workspace, llm)}
        self.llm = llm
        self.llm_with_tools = llm if mode == 'none' else llm.bind_tools(list(self.tools.values()))
        self.pending = None   # thread id of a request that waits for confirmation
        self.trace = []       # every LLM turn, tool call, confirmation and review of the last request
        self.graph = self._build()

    # ---------------------------------------------------------------- graph

    def _build(self):
        graph = StateGraph(State)
        graph.add_node('agent', self._agent)
        graph.add_edge(START, 'agent')
        if self.mode == 'none':
            graph.add_edge('agent', END)
            return graph.compile()
        graph.add_node('tools', self._tools)
        graph.add_edge('tools', 'agent')
        if self.mode == 'simple':
            graph.add_conditional_edges('agent', lambda s: 'tools' if s['messages'][-1].tool_calls else END,
                                        ['tools', END])
            return graph.compile()
        graph.add_node('confirm', self._confirm)
        graph.add_node('review', self._review)
        graph.add_conditional_edges('agent', self._after_agent, ['tools', 'confirm', 'review', END])
        graph.add_conditional_edges('confirm', self._after_confirm, ['tools', 'agent'])
        graph.add_conditional_edges('review', self._after_review, ['agent', END])
        # The checkpointer lets the graph stop in `confirm` and continue after a button press.
        return graph.compile(checkpointer=InMemorySaver())

    def _agent(self, state):
        if state['turns'] >= MAX_TURNS or time.monotonic() > self.deadline:
            self._log('limit', turns=state['turns'])
            return {'messages': [AIMessage(LIMIT_TEXT[self.language])], 'turns': state['turns'] + 1}
        system = SYSTEM + (NO_TOOLS if self.mode == 'none' else '') + (ENGLISH if self.english_only else '')
        # Some APIs accept one system message only, and Claude rejects an empty assistant message.
        prompt = [SystemMessage(system + '\n' + FILES.format(files=self.files)), *self.past,
                  *[m for m in state['messages'] if not isinstance(m, AIMessage) or m.tool_calls or text_of(m)]]
        answer = self.llm_with_tools.invoke(prompt)
        # add_messages replaces a message with the same id, and some servers repeat ids.
        answer = answer.model_copy(update={'id': None})
        self._log('llm', text=text_of(answer),
                  tool_calls=[{'name': c['name'], 'args': c['args']} for c in answer.tool_calls])
        return {'messages': [answer], 'turns': state['turns'] + 1}

    def _after_agent(self, state):
        message = state['messages'][-1]
        if message.tool_calls:
            return 'confirm' if self._risky(message) else 'tools'
        if state['turns'] > MAX_TURNS or not self.needs_review:
            return END
        return 'review'

    def _risky(self, message):
        """Names of existing files that the calls would delete. Bad IDs go to the tool for an error."""
        names = []
        for call in message.tool_calls:
            if call['name'] in NEEDS_CONFIRMATION:
                for ref in call['args'].get('file_ids') or []:
                    try:
                        names.append(self.workspace.label(self.workspace.get(ref).name))
                    except (ToolError, AttributeError):
                        pass
        return names

    def _confirm(self, state):
        message = state['messages'][-1]
        names = self._risky(message)
        approved = bool(interrupt({'files': names}))  # the graph stops here until resume()
        self._log('confirm', files=names, approved=approved)
        if approved:
            return {}
        return {'messages': [ToolMessage(
            json.dumps({'ok': False, 'error': 'The user declined. Nothing was deleted.'}
                       if call['name'] in NEEDS_CONFIRMATION else
                       {'ok': False, 'error': 'Not run. Call this tool again if it is still needed.'}),
            tool_call_id=call['id'], name=call['name']) for call in message.tool_calls]}

    @staticmethod
    def _after_confirm(state):
        return 'agent' if isinstance(state['messages'][-1], ToolMessage) else 'tools'

    def _tools(self, state):
        results = []
        for call in state['messages'][-1].tool_calls:
            self._emit('tool', call['name'])
            started = time.monotonic()
            key = call['name'] + json.dumps(call['args'], sort_keys=True, ensure_ascii=False)
            if self.failed[key] >= 2:  # one retry is fine: a timeout may be temporary
                output = json.dumps({'ok': False, 'error': 'This exact call already failed twice. Change the '
                                     'arguments, use another tool, or explain the problem to the user.'})
            elif call['name'] not in self.tools:
                output = json.dumps({'ok': False, 'error': f'Unknown tool. Available: {", ".join(self.tools)}.'})
            else:
                try:
                    output = self.tools[call['name']].invoke(call['args'])
                except RATE_LIMIT:
                    raise  # the next LLM call would fail too, so tell the user now
                except Exception:
                    output = json.dumps({'ok': False, 'error': 'The tool failed. Try another way.'})
            ok = output.startswith('{"ok": true')
            if not ok:
                self.failed[key] += 1
            self._log('tool', name=call['name'], args=call['args'], ok=ok, result=output,
                      seconds=round(time.monotonic() - started, 2))
            results.append(ToolMessage(output, tool_call_id=call['id'], name=call['name']))
        return {'messages': results}

    def _review(self, state):
        """Self-check. An empty draft fails without an LLM call; otherwise the LLM compares it with the log."""
        draft = text_of(state['messages'][-1])
        skipped = None
        self._emit('review', '')
        if not draft:
            verdict = 'FAIL: the answer is empty.'
        else:
            log = [f"{e['name']}({json.dumps(e['args'], ensure_ascii=False)}) -> {e['result'][:2500]}"
                   if e['type'] == 'tool' else f"user confirmation to delete {e['files']}: {e['approved']}"
                   for e in self.trace if e['type'] in {'tool', 'confirm'}]
            content = (f'REQUEST:\n{self.request}\n\nFILES:\n{self.files}\n\nTOOL CALLS:\n'
                       + ('\n'.join(log) or 'none') + f'\n\nDRAFT ANSWER:\n{draft}')
            try:
                verdict = text_of(self.llm.invoke([SystemMessage(REVIEW), HumanMessage(content)]))
            except Exception as exc:  # do not lose a finished answer when the API fails here
                verdict, skipped = 'PASS', type(exc).__name__
        # Models sometimes add words around the verdict, so look for an explicit FAIL line.
        failure = re.search(r'^\W*FAIL\b\W*(.*)', verdict, re.M)
        problem = (failure[1].strip() or 'the request is not completed.') if failure else ''
        self._log('review', passed=not failure, problem=problem, draft=draft, skipped=skipped)
        if failure and state['revisions'] < MAX_REVISIONS:
            return {'passed': False, 'revisions': state['revisions'] + 1,
                    'messages': [HumanMessage(FEEDBACK.format(problem=problem))]}
        return {'passed': True}

    @staticmethod
    def _after_review(state):
        return END if state['passed'] else 'agent'

    # ---------------------------------------------------------------- requests

    def run(self, text, file_context='[]', on_event=None) -> Reply:
        """Start a request. If Reply.confirm is set, call resume(True or False) next."""
        self.cancel()
        # Keep at most six complete exchanges of the conversation.
        self.past = [type(m)(m.content[:12000]) for m in self.history.messages[-12:]]
        self.history.messages = self.history.messages[-12:]
        self.request, self.files = text, file_context
        self.language = 'ru' if re.search('[а-яё]', text, re.I) and not self.english_only else 'en'
        self.on_event = on_event
        self.trace, self.failed, self.counter = [], Counter(), LLMCounter()
        self.deadline = time.monotonic() + MAX_SECONDS

        request = text.split('\nUploaded file ID: ')[0].strip().lower().rstrip('.!?')
        if self.mode != 'none' and WATERMARK_REQUEST.fullmatch(request):
            files = json.loads(file_context)
            return self._finish(self._watermark(files[0][0] if files else None))
        thread = uuid4().hex
        return self._advance(thread, {'messages': [HumanMessage(text)], 'turns': 0,
                                      'revisions': 0, 'passed': False})

    def resume(self, approved: bool, on_event=None) -> Reply:
        """Continue a request that stopped in the confirm node."""
        if not self.pending:
            raise RuntimeError('No request is waiting for confirmation.')
        thread, self.pending = self.pending, None
        self.on_event = on_event
        self.deadline = time.monotonic() + MAX_SECONDS
        return self._advance(thread, Command(resume=approved))

    def cancel(self):
        """Forget an unanswered confirmation; nothing is deleted."""
        if self.pending:
            self.graph.checkpointer.delete_thread(self.pending)
            self.pending = None
            self._remember('The operation was not confirmed and nothing was deleted.')

    def invoke(self, text, file_context='[]') -> str:
        reply = self.run(text, file_context)
        return reply.text or 'Confirmation needed: ' + ', '.join(reply.confirm)

    def _advance(self, thread, value) -> Reply:
        config = {'configurable': {'thread_id': thread}, 'callbacks': [self.counter], 'recursion_limit': 100}
        try:
            state = self.graph.invoke(value, config)
        except Exception:
            self._forget(thread)
            raise
        if state.get('__interrupt__'):
            self.pending = thread
            return Reply('', state['__interrupt__'][0].value['files'])
        self._forget(thread)
        return self._finish(text_of(state['messages'][-1]) or LIMIT_TEXT[self.language])

    def _forget(self, thread):
        if self.mode == 'full':
            self.graph.checkpointer.delete_thread(thread)

    def _finish(self, answer) -> Reply:
        self._remember(answer)
        return Reply(answer)

    def _remember(self, answer):
        self.history.add_user_message(self.request)
        self.history.add_ai_message(answer)

    @property
    def needs_review(self):
        """Small talk without files, links or tool calls does not need a second LLM call."""
        return (self.files != '[]' or 'http' in self.request
                or any(e['type'] == 'tool' for e in self.trace))

    @property
    def stats(self):
        """A step is one tool call or one drafted answer, so an LLM without tools makes exactly 1 step."""
        kinds = [e['type'] for e in self.trace]
        drafts = sum(e['type'] == 'llm' and not e['tool_calls'] for e in self.trace)
        return {'steps': kinds.count('tool') + drafts, 'llm_calls': self.counter.calls,
                'tool_calls': kinds.count('tool'),
                'rejected_drafts': sum(e['type'] == 'review' and not e['passed'] for e in self.trace)}

    def _log(self, kind, **data):
        self.trace.append({'type': kind, **data})

    def _emit(self, kind, name):
        if self.on_event:
            self.on_event(kind, name)

    def _watermark(self, file_id):
        texts = WATERMARK_TEXT[self.language]
        if not file_id:
            return texts['no_file']
        extension = Path(file_id).suffix
        if extension in {'.png', '.jpg', '.jpeg', '.webp'}:
            tool = self.tools['remove_image_watermark']
        elif extension in {'.mp4', '.mov', '.mkv', '.webm'}:
            tool = self.tools['remove_video_watermark']
        else:
            return texts['wrong_file']
        self._emit('tool', tool.name)
        result = json.loads(tool.invoke({'file_id': file_id}))
        if result['ok']:
            return texts['done']
        if result['error'].startswith('Watermark'):
            return texts['not_found']
        return result['error']
