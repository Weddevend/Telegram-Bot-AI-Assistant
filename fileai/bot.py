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
from telegram.error import BadRequest, Conflict, NetworkError
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, MessageHandler, filters
from .agent import FileAgent, make_llm
from .config import Settings
from .llm import RATE_LIMIT
from .postgres import PostgresWorkspace, UserDatabases
from .storage import MAX_INPUT, EXTENSIONS, ROOT, LocalWorkspace
from .texts import ACTIONS, BUTTONS, PROCESSING, TOOLS, bot_language, language, text as t
from .tracing import PrivateTrace

ALBUM_DELAY = 2.0  # seconds to wait for the other files of a media group
YES = {'да', 'удали', 'удаляй', 'подтверждаю', 'yes', 'ok', 'ок', 'delete'}


# Only an entire direct text message can erase data. Never let an LLM, a
# document caption or a quoted instruction initiate a reset.
RESET_REQUEST = re.compile(
    r'(?:пожалуйста,?\s+)?(?:мне\s+)?(?:нужно\s+|надо\s+|хочу\s+)?'
    r'(?:очисти(?:ть)?|почисти(?:ть)?|удали(?:ть)?|сотри)\s+'
    r'(?:(?:всю\s+)?(?:мою\s+)?(?:базу(?:\s+данных)?|бд|дб|db)'
    r'(?:\s+от\s+(?:всех\s+)?(?:моих\s+)?данных)?'
    r'|(?:все\s+мои|мои|все)\s+данные(?:\s+из\s+(?:моей\s+)?(?:базы(?:\s+данных)?|бд|дб|db))?)'
    r'(?:,?\s+пожалуйста)?[.!]*'
    r'|(?:please\s+)?(?:clear|reset|wipe|delete)\s+(?:(?:my\s+)?(?:db|database)|(?:all\s+)?my data)[.!]*'
)


def is_reset_request(message):
    if getattr(message, 'forward_origin', None) or getattr(message, 'via_bot', None):
        return False
    text = (message.text or '').strip().casefold().replace('ё', 'е')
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
        with suppress(Exception):
            access = f'only Telegram ID {settings.user_id}' if settings.user_id else 'EVERYONE'
            print(f'Bot @{application.bot.username} is running. Access: {access}. Stop: Ctrl+C.', flush=True)
        with suppress(Exception):  # the command menu is cosmetic
            await application.bot.set_my_commands([
                ('start', 'What the bot can do'), ('files', 'My files'), ('reset', 'Delete all my data')]
                if bot_language() != 'ru' else
                [('start', 'Что умеет бот'), ('files', 'Мои файлы'), ('reset', 'Удалить все мои данные')])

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
            sessions[sender_id] = Session(ws, FileAgent(ws, llm, english_only=bot_language() == 'en'))
            idle = [key for key, s in sessions.items() if not s.lock.locked() and key != sender_id]
            if len(sessions) > 64 and idle:
                sessions.pop(idle[0])
        return sessions[sender_id]

    async def refuse(update, reply=False):
        """Silence looks like a broken bot, so say why. Only /start gets an answer, to avoid spam."""
        sender, chat = update.effective_user, update.effective_chat
        if not sender or not chat or chat.type != 'private':
            return
        print(f'Ignored a message from Telegram ID {sender.id}: it is not ALLOWED_TELEGRAM_USER_ID in .env.',
              flush=True)
        if reply and update.message:
            await update.message.reply_text(t('private', language(sender), id=sender.id))

    async def start(update, context):
        if not is_owner(update, settings.user_id):
            await refuse(update, reply=True)
            return
        await update.message.reply_text(t('start', language(update.effective_user)))

    async def reset(update, context):
        if not is_owner(update, settings.user_id):
            return
        message, lang = update.message, language(update.effective_user)
        if getattr(message, 'forward_origin', None) or getattr(message, 'via_bot', None):
            return
        if getattr(context, 'args', None):
            await message.reply_text(t('reset_alone', lang))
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
            await message.reply_text(t('reset_failed', lang))
            return
        await message.reply_text(t('reset_done', lang, count=count))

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
                                            or t('no_files', language(update.effective_user)))

    async def upload(current, message, lang):
        """Store the attachment. Returns its ID, or None after telling the user what went wrong."""
        media = message.document or message.video or message.audio or message.voice
        extension = None
        if message.photo:
            media, extension = message.photo[-1], '.jpg'
        name = getattr(media, 'file_name', None)
        extension = extension or Path(name or '').suffix.lower()
        extension = extension or ('.ogg' if message.voice else '.mp4' if message.video else '')
        if extension not in EXTENSIONS or not media.file_size or media.file_size > MAX_INPUT:
            await message.reply_text(t('unsupported', lang))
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
            await message.reply_text(t('upload_failed', lang))
            return None
        current.ws.clear_cache()
        return path.name, name

    async def handle(update, context):
        if not is_owner(update, settings.user_id):
            await refuse(update)
            return
        message = update.message
        if not message:
            return
        if is_reset_request(message):
            await reset(update, context)
            return
        lang = language(update.effective_user)
        current = session(update.effective_user.id)
        text = (message.text or message.caption or '')[:12000]
        has_media = bool(message.document or message.video or message.audio or message.voice or message.photo)
        uploaded = []
        if has_media:
            async with current.lock:
                current.ws.cleanup()
                stored = await upload(current, message, lang)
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
                        buttons = [InlineKeyboardButton(ACTIONS[a][lang], callback_data=f'do:{a}:{stored[0]}')
                                   for a in BUTTONS.get(Path(stored[0]).suffix, ())]
                        await message.reply_text(t('received', lang, name=stored[1], id=stored[0]),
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
                await answer_confirmation(current, message, lang, True)
                return
            reply = getattr(message, 'reply_to_message', None)
            reply_has_file = reply and any(getattr(reply, kind, None) for kind in
                                           ('document', 'audio', 'voice', 'photo', 'video'))
            rows = current.ws.recent(reply.message_id if reply_has_file and not has_media else None)
            if reply_has_file and not has_media and not rows:
                await message.reply_text(t('file_missing', lang))
                return
            await ask(current, message, lang, text, rows)

    async def ask(current, message, lang, text, rows):
        await close_question(current)
        context = json.dumps(rows[:20], ensure_ascii=False)
        await work(current, message, lang, lambda progress: current.agent.run(text, context, progress))

    async def answer_confirmation(current, message, lang, approved):
        await close_question(current)
        await work(current, message, lang, lambda progress: current.agent.resume(approved, progress))

    async def close_question(current):
        """A confirmation is valid once; a new request cancels it."""
        question, current.question, current.confirm_key = current.question, None, None
        if question:
            with suppress(Exception):
                await question.edit_reply_markup(None)

    async def work(current, message, lang, job):
        """Run the agent in a thread, show progress, then send the answer and the created files."""
        ws, loop = current.ws, asyncio.get_running_loop()
        ws.deliveries.clear()
        status = await message.reply_text(t('working', lang))

        async def show(line):
            with suppress(Exception):
                await status.edit_text(line)

        def progress(kind, name):
            line = t('checking', lang) if kind == 'review' else TOOLS.get(name, PROCESSING)[lang]
            asyncio.run_coroutine_threadsafe(show(line), loop)

        def process():
            with trace.request():
                return job(progress)

        try:
            result = await asyncio.to_thread(process)
            if result.confirm:
                current.confirm_key = token_hex(8)
                current.question = await message.reply_text(
                    t('confirm', lang, files='\n'.join('• ' + name for name in result.confirm[:30])),
                    reply_markup=InlineKeyboardMarkup([[
                        InlineKeyboardButton(t('yes', lang), callback_data=f'ok:{current.confirm_key}'),
                        InlineKeyboardButton(t('no', lang), callback_data=f'no:{current.confirm_key}')]]))
            else:
                for offset in range(0, min(len(result.text), 24000), 3500):
                    await message.reply_text(result.text[offset:offset+3500])
            for file_id in dict.fromkeys(ws.deliveries):
                with ws.get(file_id).open('rb') as stream:
                    sent = await message.reply_document(stream, filename=ws.label(file_id),
                                                        read_timeout=120, write_timeout=120)
                ws.link_delivery(file_id, sent.message_id)
        except RATE_LIMIT:
            await message.reply_text(t('rate_limit', lang))
        except Exception as exc:
            # The type is enough to debug; the message may contain user data.
            logging.getLogger('fileai').error('Request failed: %s', type(exc).__name__)
            await message.reply_text(t('failed', lang))
        finally:
            with suppress(Exception):
                await status.delete()
            ws.clear_cache()
            ws.deliveries.clear()

    async def button(update, context):
        if not is_owner(update, settings.user_id):
            return
        query, lang = update.callback_query, language(update.effective_user)
        kind, _, value = (query.data or '').partition(':')
        current = session(update.effective_user.id)
        async with current.lock:
            if kind in {'ok', 'no'}:
                valid = bool(current.confirm_key) and value == current.confirm_key
                await query.answer(None if valid else t('expired', lang))
                if valid:
                    await answer_confirmation(current, query.message, lang, kind == 'ok')
                return
            action, _, file_id = value.partition(':')
            current.ws.cleanup()
            rows = current.ws.recent()
            chosen = [row for row in rows if row[0] == file_id]
            if kind != 'do' or action not in ACTIONS or not chosen:
                await query.answer(t('file_missing', lang))
                return
            await query.answer()
            text = f'{ACTIONS[action][2 + lang]}\nUploaded file ID: {file_id}'
            await ask(current, query.message, lang, text, chosen + [r for r in rows if r not in chosen])

    async def error_handler(update, context):
        # Never log Telegram request URLs: they contain the bot token.
        if isinstance(context.error, Conflict):
            print('Another copy of this bot is running with the same token and takes the messages. Stop it.',
                  flush=True)
        elif isinstance(context.error, NetworkError) and not isinstance(context.error, BadRequest):
            print('No connection to Telegram. Trying again...', flush=True)
        else:
            logging.getLogger('fileai').error('Telegram handler failed: %s', type(context.error).__name__)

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
        bot_language()  # stop now if the value in .env is wrong
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    build_app(settings).run_polling(allowed_updates=[Update.MESSAGE, Update.CALLBACK_QUERY],
                                    drop_pending_updates=True)
