"""Bot messages in Russian and English.

BOT_LANGUAGE in .env: en (default) = everything in English, ru = messages in Russian,
auto = messages follow the language of the Telegram app and answers follow the user.
"""
import os

TEXTS = {
    'start': (
        'Привет! Я FileAI — помощник по документам и медиафайлам.\n\n'
        'Пришли файл и напиши, что сделать. Например:\n'
        '• «Какой штраф за просрочку в договоре?»\n'
        '• «Сложи суммы из трёх счетов и сохрани итог в Word»\n'
        '• «Объедини эти PDF» или «вырежи страницы 2–4»\n'
        '• «Сожми видео», «убери фон», «расшифруй запись»\n\n'
        '/files — мои файлы\n/reset — удалить все файлы и память\n\n'
        'Файлы хранятся 24 часа. Текст запросов и прочитанных документов уходит языковой модели. '
        'Фото и видео обрабатываются локально.',
        'Hi! I am FileAI, an assistant for documents and media files.\n\n'
        'Send a file and say what to do. For example:\n'
        '• “What is the late payment penalty in the contract?”\n'
        '• “Add up the three invoices and save the total to Word”\n'
        '• “Merge these PDFs” or “keep pages 2–4”\n'
        '• “Compress the video”, “remove the background”, “transcribe this”\n\n'
        '/files — my files\n/reset — delete all files and memory\n\n'
        'Files are kept for 24 hours. Requests and the document text I read go to the language model. '
        'Photos and videos are processed locally.'),
    'private': ('Это закрытый бот. Твой Telegram ID: {id}\nЕсли это твой бот, впиши этот номер в '
                'ALLOWED_TELEGRAM_USER_ID в файле .env и перезапусти бота.',
                'This bot is private. Your Telegram ID: {id}\nIf this is your bot, put this number into '
                'ALLOWED_TELEGRAM_USER_ID in the .env file and restart the bot.'),
    'no_files': ('Файлов нет. Пришли документ, фото, видео или аудио.',
                 'No files yet. Send a document, photo, video or audio.'),
    'unsupported': ('Такой формат не поддерживается, или файл больше 20 МБ.',
                    'This format is not supported, or the file is larger than 20 MB.'),
    'upload_failed': ('Не удалось загрузить файл. Попробуй ещё раз или пришли файл меньше.',
                      'Upload failed. Try again or send a smaller file.'),
    'received': ('Файл получен: {name}\nЧто сделать? Выбери или напиши своими словами.\nID: {id}',
                 'Got the file: {name}\nWhat should I do? Pick one or write it in your own words.\nID: {id}'),
    'working': ('⏳ Думаю…', '⏳ Thinking…'),
    'checking': ('🔎 Проверяю результат…', '🔎 Checking the result…'),
    'file_missing': ('Этот файл больше недоступен. Пришли его ещё раз.',
                     'This file is unavailable. Please upload it again.'),
    'confirm': ('Удалить без возможности восстановления?\n{files}', 'Delete permanently?\n{files}'),
    'yes': ('🗑 Удалить', '🗑 Delete'),
    'no': ('Отмена', 'Cancel'),
    'expired': ('Этот запрос уже неактуален.', 'This request has expired.'),
    'rate_limit': ('Лимит запросов к модели исчерпан. Попробуй позже.',
                   'The model request limit is reached. Try again later.'),
    'failed': ('Не получилось выполнить запрос. Проверь формат файла или попробуй ещё раз.',
               'The request failed. Check the file format or try again.'),
    'reset_alone': ('Для удаления всех своих данных отправь /reset отдельным сообщением.',
                    'To delete all your data, send /reset as a separate message.'),
    'reset_failed': ('Не удалось завершить очистку. Повтори /reset.', 'The cleanup did not finish. Repeat /reset.'),
    'reset_done': ('Удалено файлов: {count}. Бот забыл историю диалога и удалил привязку к базе. '
                   'Сообщения в Telegram и записи внешних сервисов сохраняются.',
                   'Files deleted: {count}. The chat memory and the database binding are gone. '
                   'Telegram messages and records of external services remain.'),
}

TOOLS = {
    'list_files': ('📂 Смотрю список файлов…', '📂 Looking at your files…'),
    'search_documents': ('🔍 Ищу в документах…', '🔍 Searching the documents…'),
    'read_document': ('📖 Читаю документ…', '📖 Reading the document…'),
    'summarize_text': ('📝 Делаю краткое содержание…', '📝 Summarizing…'),
    'calculate': ('🧮 Считаю…', '🧮 Calculating…'),
    'transcribe_video': ('🎧 Расшифровываю запись, это может занять несколько минут…',
                         '🎧 Transcribing, this can take a few minutes…'),
    'remove_background': ('✂️ Убираю фон. В первый раз скачивается модель, это может занять несколько минут…',
                          '✂️ Removing the background. The first time a model is downloaded, it can take a few minutes…'),
    'download_youtube': ('⬇️ Скачиваю видео…', '⬇️ Downloading the video…'),
}
PROCESSING = ('⚙️ Обрабатываю файл…', '⚙️ Processing the file…')

# Buttons under an uploaded file: (label ru, label en, request ru, request en).
ACTIONS = {
    'summary': ('📝 Кратко', '📝 Summary', 'Сделай краткое содержание этого файла на русском.',
                'Summarize this file in English.'),
    'word': ('📄 В Word', '📄 To Word', 'Преобразуй этот PDF в DOCX.', 'Convert this PDF to DOCX.'),
    'pdf': ('📕 В PDF', '📕 To PDF', 'Преобразуй этот файл в PDF.', 'Convert this file to PDF.'),
    'compress': ('🗜 Сжать', '🗜 Compress', 'Сожми этот файл.', 'Compress this file.'),
    'background': ('✂️ Убрать фон', '✂️ Remove background', 'Убери фон на этом фото.',
                   'Remove the background of this photo.'),
    'audio': ('🎵 Звук', '🎵 Audio', 'Извлеки звук из этого видео.', 'Extract the audio of this video.'),
    'text': ('🎧 Расшифровать', '🎧 Transcribe', 'Расшифруй эту запись.', 'Transcribe this recording.'),
}
IMAGE, VIDEO, SOUND = ('compress', 'background', 'pdf'), ('compress', 'audio', 'text'), ('text',)
BUTTONS = {
    '.pdf': ('summary', 'word'), '.docx': ('summary', 'pdf'),
    '.txt': ('summary',), '.vtt': ('summary',), '.srt': ('summary',),
    **dict.fromkeys(('.jpg', '.jpeg', '.png', '.webp'), IMAGE),
    **dict.fromkeys(('.mp4', '.mov', '.mkv', '.webm'), VIDEO),
    **dict.fromkeys(('.mp3', '.wav', '.m4a', '.ogg'), SOUND),
}


def bot_language() -> str:
    choice = os.getenv('BOT_LANGUAGE', '').strip().lower() or 'en'
    if choice not in {'en', 'ru', 'auto'}:
        raise ValueError('BOT_LANGUAGE must be en, ru or auto.')
    return choice


def language(user) -> int:
    """Column of the tables above: 0 is Russian, 1 is English."""
    choice = bot_language()
    if choice != 'auto':
        return int(choice == 'en')
    return int(str(getattr(user, 'language_code', None) or 'ru').startswith('en'))


def text(key, column, **values):
    return TEXTS[key][column].format(**values)
