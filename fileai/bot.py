import asyncio
import logging
import json
import os
import re
from collections import OrderedDict
from contextlib import suppress
from pathlib import Path
from secrets import token_hex
from psycopg import OperationalError
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.error import Conflict
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, MessageHandler, filters
from .agent import FileAgent, make_llm
from .config import Settings
from .llm import failure_key
from .postgres import PostgresWorkspace, UserDatabases
from .storage import MAX_INPUT, EXTENSIONS, ROOT, LocalWorkspace
from .texts import ACTIONS, BUTTONS, PROCESSING, TOOLS, text as t
from .tracing import PrivateTrace

ALBUM_DELAY = 2.0  # seconds to wait for the other files of a media group
YES = {'yes', 'ok', 'delete'}


# Only an entire direct text message can erase data. Never let an LLM, a
# document caption or a quoted instruction initiate a reset.
RESET_REQUEST = re.compile(
    r'(?:please\s+)?(?:clear|reset|wipe|delete)\s+(?:(?:my\s+)?(?:db|database)|(?:all\s+)?my data)[.!]*'
)


def is_reset_request(message):
    if getattr(message, 'forward_origin', None) or getattr(message, 'via_bot', None):
        return False
    text = (message.text or '').strip().casefold()
    return bool(RESET_REQUEST.fullmatch(text))


def is_owner(update, user_id):
    sender = update.effective_user
    chat = update.effective_chat
    return bool(sender and sender.id > 0 and chat and chat.type == 'private'
                and (user_id is None or sender.id == user_id))


class Session:
    """State of one Telegram user. The lock keeps that user's requests in order."""

    def __init__(self, workspace, agent):
        self.ws, self.agent = workspace, agent
        self.lock = asyncio.Lock()
        self.albums = {}          # media_group_id -> uploaded file IDs
        self.confirm_key = None   # identifies the buttons of the current confirmation
        self.question = None      # the message with those buttons


def build_app(settings):
    local = getattr(settings, 'storage', 'postgres') == 'local'
    databases = None if local else UserDatabases(os.environ.get('DATABASE_URL') or 'dbname=fileai')
    llm = make_llm(settings)
    trace = PrivateTrace(settings.tracing)

    async def initialize(application):
        if databases:
            try:
                await asyncio.to_thread(databases.initialize)
            except OperationalError:
                # The original text can contain the address and user name of the database.
                raise SystemExit(
                    'Cannot connect to PostgreSQL. Either add the line STORAGE=local to .env (no database needed), '
                    'or fix DATABASE_URL: postgresql://USER:PASSWORD@localhost:5432/fileai') from None
        with suppress(Exception):  # the command menu is cosmetic
            await application.bot.set_my_commands([
                ('start', 'What the bot can do'), ('files', 'My files'), ('reset', 'Delete all my data')])

    # Different users are served in parallel; Session.lock keeps one user's requests in order.
    app = (Application.builder().token(settings.token).concurrent_updates(16)
           .post_init(initialize).build())

    sessions = OrderedDict()

    def session(sender_id):
        if sender_id in sessions:
            sessions.move_to_end(sender_id)
        else:
            ws = (LocalWorkspace(ROOT / 'storage' / str(sender_id)) if local
                  else PostgresWorkspace(databases, sender_id))
            sessions[sender_id] = Session(ws, FileAgent(ws, llm))
            idle = [key for key, s in sessions.items() if not s.lock.locked() and key != sender_id]
            if len(sessions) > 64 and idle:
                sessions.pop(idle[0])
        return sessions[sender_id]

    async def start(update, context):
        if not is_owner(update, settings.user_id):
            if update.message and is_owner(update, None):
                await update.message.reply_text(t('private', id=update.effective_user.id))
            return
        await update.message.reply_text(t('start'))

    async def reset(update, context):
        if not is_owner(update, settings.user_id):
            return
        message = update.message
        if getattr(message, 'forward_origin', None) or getattr(message, 'via_bot', None):
            return
        if getattr(context, 'args', None):
            await message.reply_text(t('reset_alone'))
            return
        sender_id = update.effective_user.id
        try:
            current = session(sender_id)
            async with current.lock:
                count = await asyncio.to_thread(current.ws.reset)
                current.agent.cancel()
                current.agent.history.clear()
                current.confirm_key = None
                sessions.pop(sender_id, None)
        except Exception:
            await message.reply_text(t('reset_failed'))
            return
        await message.reply_text(t('reset_done', count=count))

    async def files(update, context):
        if not is_owner(update, settings.user_id):
            return
        current = session(update.effective_user.id)
        async with current.lock:
            current.ws.cleanup()
            rows = current.ws.recent()
        lines = [f'{name[:60]}\n   {file_id}' for file_id, name in rows]
        for offset in range(0, len(lines) or 1, 30):
            await update.message.reply_text('\n'.join(lines[offset:offset+30])
                                            or t('no_files'))

    async def upload(current, message):
        """Store the attachment. Returns its ID, or None after telling the user what went wrong."""
        media = message.document or message.video or message.audio or message.voice
        extension = None
        if message.photo:
            media, extension = message.photo[-1], '.jpg'
        name = getattr(media, 'file_name', None)
        extension = extension or Path(name or '').suffix.lower()
        extension = extension or ('.ogg' if message.voice else '.mp4' if message.video else '')
        if extension not in EXTENSIONS or not media.file_size or media.file_size > MAX_INPUT:
            await message.reply_text(t('unsupported'))
            return None
        path = None
        try:
            path = current.ws.allocate(extension)
            remote = await media.get_file()
            await remote.download_to_drive(path)
            if path.stat().st_size > MAX_INPUT:
                raise ValueError('Oversized upload')
            name = name or f'{"photo" if message.photo else "recording"}_{message.message_id}{extension}'
            current.ws.store(path, name, message.message_id)
        except Exception:
            if path:
                path.unlink(missing_ok=True)
            await message.reply_text(t('upload_failed'))
            return None
        current.ws.clear_cache()
        return path.name, name

    async def handle(update, context):
        if not is_owner(update, settings.user_id):
            return
        message = update.message
        if not message:
            return
        if is_reset_request(message):
            await reset(update, context)
            return
        current = session(update.effective_user.id)
        text = (message.text or message.caption or '')[:12000]
        has_media = bool(message.document or message.video or message.audio or message.voice or message.photo)
        uploaded = []
        if has_media:
            async with current.lock:
                current.ws.cleanup()
                stored = await upload(current, message)
                if not stored:
                    return
                uploaded = [stored[0]]
                album = getattr(message, 'media_group_id', None)
                if album:
                    current.albums.setdefault(album, []).append((message.message_id, stored[0]))
                if not text:
                    history = current.agent.history
                    history.messages = history.messages[-10:]
                    history.add_user_message(f'Uploaded file ID: {stored[0]} ({stored[1]})')
                    history.add_ai_message('File received. Awaiting an operation.')
                    if not album:
                        buttons = [InlineKeyboardButton(ACTIONS[a][0], callback_data=f'do:{a}:{stored[0]}')
                                   for a in BUTTONS.get(Path(stored[0]).suffix, ())]
                        await message.reply_text(t('received', name=stored[1], id=stored[0]),
                                                 reply_markup=InlineKeyboardMarkup([buttons]))
                    return
            if album:
                # Only one item of an album has the caption; let the other files arrive first.
                await asyncio.sleep(ALBUM_DELAY)
                uploaded = [file_id for _, file_id in sorted(current.albums.pop(album, []))] or uploaded
            text += ''.join(f'\nUploaded file ID: {file_id}' for file_id in uploaded)
        if not text:
            return
        async with current.lock:
            current.ws.cleanup()
            if current.confirm_key and not has_media and text.strip().casefold().rstrip('.!') in YES:
                await answer_confirmation(current, message, True)
                return
            reply = getattr(message, 'reply_to_message', None)
            reply_has_file = reply and any(getattr(reply, kind, None) for kind in
                                           ('document', 'audio', 'voice', 'photo', 'video'))
            rows = current.ws.recent(reply.message_id if reply_has_file and not has_media else None)
            if reply_has_file and not has_media and not rows:
                await message.reply_text(t('file_missing'))
                return
            await ask(current, message, text, rows)

    async def ask(current, message, text, rows):
        await close_question(current)
        context = json.dumps(rows[:20], ensure_ascii=False)
        await work(current, message, lambda progress: current.agent.run(text, context, progress))

    async def answer_confirmation(current, message, approved):
        await close_question(current)
        await work(current, message, lambda progress: current.agent.resume(approved, progress))

    async def close_question(current):
        """A confirmation is valid once; a new request cancels it."""
        question, current.question, current.confirm_key = current.question, None, None
        if question:
            with suppress(Exception):
                await question.edit_reply_markup(None)

    async def work(current, message, job):
        """Run the agent in a thread, show progress, then send the answer and the created files."""
        ws, loop = current.ws, asyncio.get_running_loop()
        ws.deliveries.clear()
        status = await message.reply_text(t('working'))

        async def show(line):
            with suppress(Exception):
                await status.edit_text(line)

        def progress(kind, name):
            line = t('checking') if kind == 'review' else TOOLS.get(name, PROCESSING)
            asyncio.run_coroutine_threadsafe(show(line), loop)

        def process():
            with trace.request():
                return job(progress)

        try:
            result = await asyncio.to_thread(process)
            if result.confirm:
                current.confirm_key = token_hex(8)
                current.question = await message.reply_text(
                    t('confirm', files='\n'.join('• ' + name for name in result.confirm[:30])),
                    reply_markup=InlineKeyboardMarkup([[
                        InlineKeyboardButton(t('yes'), callback_data=f'ok:{current.confirm_key}'),
                        InlineKeyboardButton(t('no'), callback_data=f'no:{current.confirm_key}')]]))
            else:
                for offset in range(0, min(len(result.text), 24000), 3500):
                    await message.reply_text(result.text[offset:offset+3500])
            for file_id in dict.fromkeys(ws.deliveries):
                with ws.get(file_id).open('rb') as stream:
                    sent = await message.reply_document(stream, filename=ws.label(file_id),
                                                        read_timeout=120, write_timeout=120)
                ws.link_delivery(file_id, sent.message_id)
        except Exception as exc:
            # Only safe metadata: provider messages can include credentials or user data.
            status_code = getattr(exc, 'status_code', None)
            logging.getLogger('fileai').error('Request failed: %s (HTTP %s)', type(exc).__name__,
                                              status_code if isinstance(status_code, int) else 'n/a')
            await message.reply_text(t(failure_key(exc), lang))
        finally:
            with suppress(Exception):
                await status.delete()
            ws.clear_cache()
            ws.deliveries.clear()

    async def button(update, context):
        if not is_owner(update, settings.user_id):
            return
        query = update.callback_query
        kind, _, value = (query.data or '').partition(':')
        current = session(update.effective_user.id)
        async with current.lock:
            if kind in {'ok', 'no'}:
                valid = bool(current.confirm_key) and value == current.confirm_key
                await query.answer(None if valid else t('expired'))
                if valid:
                    await answer_confirmation(current, query.message, kind == 'ok')
                return
            action, _, file_id = value.partition(':')
            current.ws.cleanup()
            rows = current.ws.recent()
            chosen = [row for row in rows if row[0] == file_id]
            if kind != 'do' or action not in ACTIONS or not chosen:
                await query.answer(t('file_missing'))
                return
            await query.answer()
            text = f'{ACTIONS[action][1]}\nUploaded file ID: {file_id}'
            await ask(current, query.message, text, chosen + [r for r in rows if r not in chosen])

    async def error_handler(update, context):
        # Never log the exception message or Telegram request URLs: they may contain
        # the bot token or user data. The exception type and code location are safe.
        error = context.error
        location = 'outside fileai'
        tb = getattr(error, '__traceback__', None)
        while tb is not None:
            frame = tb.tb_frame
            if frame.f_globals.get('__name__', '').startswith('fileai.'):
                location = f'{frame.f_globals["__name__"]}:{tb.tb_lineno}'
            tb = tb.tb_next
        logger = logging.getLogger('fileai')
        logger.error('Telegram handler failed: %s [%s; %s].', type(error).__name__,
                     'polling' if update is None else 'update', location)
        if isinstance(error, Conflict):
            logger.error('Another copy of this bot or an active webhook may be receiving updates. '
                         'Please stop other instances and check the webhook settings.')

    for name, handler in [('start', start), ('help', start), ('reset', reset), ('files', files)]:
        app.add_handler(CommandHandler(name, handler))
    app.add_handler(CallbackQueryHandler(button))
    app.add_handler(MessageHandler(~filters.COMMAND & (filters.TEXT | filters.ATTACHMENT), handle))
    app.add_error_handler(error_handler)
    return app


def main():
    logging.basicConfig(level=logging.CRITICAL)
    logging.getLogger('fileai').setLevel(logging.ERROR)
    try:
        settings = Settings.load()
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    build_app(settings).run_polling(allowed_updates=[Update.MESSAGE, Update.CALLBACK_QUERY],
                                    drop_pending_updates=True)
