import asyncio
import logging
import json
import os
import re
from collections import OrderedDict
from pathlib import Path
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters
from .agent import FileAgent, make_llm
from .config import Settings
from .postgres import PostgresWorkspace, UserDatabases
from .storage import MAX_INPUT, EXTENSIONS
from .tracing import PrivateTrace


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


def build_app(settings):
    databases = UserDatabases(os.environ.get('DATABASE_URL') or 'dbname=fileai')
    llm = make_llm(settings)
    trace = PrivateTrace(settings.tracing)

    async def initialize(application):
        await asyncio.to_thread(databases.initialize)

    app = (Application.builder().token(settings.token).concurrent_updates(False)
           .post_init(initialize).build())

    sessions = OrderedDict()

    def session(sender_id):
        if sender_id in sessions:
            sessions.move_to_end(sender_id)
        else:
            ws = PostgresWorkspace(databases, sender_id)
            sessions[sender_id] = ws, FileAgent(ws, llm)
            if len(sessions) > 64:
                sessions.popitem(last=False)
        return sessions[sender_id]

    async def start(update, context):
        if not is_owner(update, settings.user_id):
            return
        await update.message.reply_text(
            'FileAI ready. Upload a file, then describe the task. /files lists file IDs; '
            '/reset or «очисти БД» immediately deletes your files and memory. Files expire after 24h (checked on requests/startup). '
            'Chat and requested summaries go to OpenRouter. Media processing is local; '
            'YouTube requires internet.')

    async def reset(update, context):
        if not is_owner(update, settings.user_id):
            return
        message = update.message
        if getattr(message, 'forward_origin', None) or getattr(message, 'via_bot', None):
            return
        if getattr(context, 'args', None):
            await message.reply_text('Для удаления всех своих данных отправь /reset отдельным сообщением.')
            return
        sender_id = update.effective_user.id
        try:
            ws, agent = session(sender_id)
            count = await asyncio.to_thread(ws.reset)
        except Exception:
            await message.reply_text('Не удалось завершить очистку. Повтори /reset.')
            return
        agent.history.clear()
        sessions.pop(sender_id)
        await message.reply_text(
            f'Удалено файлов: {count}. Бот забыл историю диалога и удалил привязку к базе. '
            'Сообщения в Telegram и записи внешних сервисов сохраняются.')

    async def files(update, context):
        if is_owner(update, settings.user_id):
            ws, _ = session(update.effective_user.id)
            ws.cleanup()
            rows = ws.recent()
            lines = [f'{file_id}  {name[:28]}' for file_id, name in rows]
            for offset in range(0, len(lines) or 1, 30):
                await update.message.reply_text('\n'.join(lines[offset:offset+30]) or 'No files.')

    async def handle(update, context):
        if not is_owner(update, settings.user_id):
            return
        message = update.message
        if not message:
            return
        if is_reset_request(message):
            await reset(update, context)
            return
        ws, agent = session(update.effective_user.id)
        ws.cleanup()
        ws.deliveries.clear()
        text = (message.text or message.caption or '')[:12000]
        media = message.document or message.video or message.audio or message.voice
        extension = None
        if message.photo:
            media, extension = message.photo[-1], '.jpg'
        if media:
            extension = extension or Path(getattr(media, 'file_name', '') or '').suffix.lower()
            extension = extension or ('.ogg' if message.voice else '.mp4' if message.video else '')
            if extension not in EXTENSIONS or not media.file_size or media.file_size > MAX_INPUT:
                await message.reply_text('Unsupported file or size above 20 MB. Use a smaller supported document/image/audio/video.')
                return
            path = ws.allocate(extension)
            try:
                remote = await media.get_file()
                await remote.download_to_drive(path)
                if path.stat().st_size > MAX_INPUT:
                    raise ValueError('Oversized upload')
                ws.store(path, getattr(media, 'file_name', None) or path.name, message.message_id)
            except Exception:
                path.unlink(missing_ok=True)
                await message.reply_text('Upload failed. Try a smaller file.')
                return
            path.unlink(missing_ok=True)
            await message.reply_text(f'Uploaded file ID: {path.name}')
            if not text:
                agent.history.messages = agent.history.messages[-10:]
                agent.history.add_user_message(f'Uploaded file ID: {path.name}')
                agent.history.add_ai_message('File received. Awaiting an operation.')
                return
            text += f'\nUploaded file ID: {path.name}'
        if not text:
            return
        try:
            await message.reply_text('Processing…')
            reply = getattr(message, 'reply_to_message', None)
            reply_has_file = reply and any(getattr(reply, kind, None) for kind in
                                           ('document', 'audio', 'voice', 'photo', 'video'))
            rows = ws.recent(reply.message_id if reply_has_file and not media else None)
            if reply_has_file and not media and not rows:
                await message.reply_text('This file is unavailable. Please upload it again.')
                return
            def process():
                with trace.request():
                    return agent.invoke(text, file_context=json.dumps(rows, ensure_ascii=False))
            answer = await asyncio.to_thread(process)
            for offset in range(0, min(len(answer), 24000), 3500):
                await message.reply_text(answer[offset:offset+3500])
            for file_id in dict.fromkeys(ws.deliveries):
                with ws.get(file_id).open('rb') as stream:
                    sent = await message.reply_document(stream, filename=file_id, read_timeout=120, write_timeout=120)
                ws.link_delivery(file_id, sent.message_id)
        except Exception:
            await message.reply_text('Request failed. Check model availability, dependencies and file format. No private error details were logged.')
        finally:
            ws.clear_cache()
            ws.deliveries.clear()

    async def error_handler(update, context):
        # Never log Telegram request URLs: they contain the bot token.
        logging.getLogger('fileai').error('Telegram handler failed; details suppressed.')

    for name, handler in [('start', start), ('help', start), ('reset', reset), ('files', files)]:
        app.add_handler(CommandHandler(name, handler))
    app.add_handler(MessageHandler(~filters.COMMAND & (filters.TEXT | filters.ATTACHMENT), handle))
    app.add_error_handler(error_handler)
    return app


def main():
    logging.basicConfig(level=logging.CRITICAL)
    try:
        settings = Settings.load()
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    build_app(settings).run_polling(allowed_updates=[Update.MESSAGE], drop_pending_updates=True)
