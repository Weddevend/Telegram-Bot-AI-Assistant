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
    'model_access': ('Сервис модели отказал в доступе. Проверь API-ключ и права доступа.',
                     'Model access denied. Check the API key and permissions.'),
    'model_connection': ('Нет ответа от сервиса модели. Проверь подключение и попробуй позже.',
                         'Could not reach the model service. Check the connection and try again later.'),
    'model_missing': ('Модель или нужные инструменты недоступны. Проверь MODEL_NAME.',
                      'Model or required tools unavailable. Check MODEL_NAME.'),
    'model_balance': ('Недостаточно средств для запроса к модели.', 'Insufficient credits for the model request.'),
    'model_failed': ('Ошибка запроса к модели. Попробуй позже.', 'The model request failed. Try again later.'),
    'failed': ('Не удалось выполнить запрос. Попробуй ещё раз.', 'The request failed. Please try again.'),
    'reset_alone': ('Для удаления всех своих данных отправь /reset отдельным сообщением.',
                    'To delete all your data, send /reset as a separate message.'),
    'reset_failed': ('Не удалось завершить очистку. Повтори /reset.', 'The cleanup did not finish. Repeat /reset.'),
    'reset_done': ('Удалено файлов: {count}. Бот забыл историю диалога и удалил привязку к базе. '
                   'Сообщения в Telegram и записи внешних сервисов сохраняются.',
                   'Files deleted: {count}. The chat memory and the database binding are gone. '
                   'Telegram messages and records of external services remain.'),
}

TOOLS = {'list_files': '📂 Looking at your files…',
 'search_documents': '🔍 Searching the documents…',
 'read_document': '📖 Reading the document…',
 'summarize_text': '📝 Summarizing…',
 'calculate': '🧮 Calculating…',
 'transcribe_video': '🎧 Transcribing, this can take a few minutes…',
 'remove_background': '✂️ Removing the background. The first time a model is downloaded, it can take a '
                      'few minutes…',
 'download_youtube': '⬇️ Downloading the video…'}
PROCESSING = '⚙️ Processing the file…'

# Each action pairs a button label with the request sent to the agent.
ACTIONS = {'summary': ('📝 Summary', 'Summarize this file in English.'),
 'word': ('📄 To Word', 'Convert this PDF to DOCX.'),
 'pdf': ('📕 To PDF', 'Convert this file to PDF.'),
 'compress': ('🗜 Compress', 'Compress this file.'),
 'background': ('✂️ Remove background', 'Remove the background of this photo.'),
 'audio': ('🎵 Audio', 'Extract the audio of this video.'),
 'text': ('🎧 Transcribe', 'Transcribe this recording.')}
IMAGE, VIDEO, SOUND = ('compress', 'background', 'pdf'), ('compress', 'audio', 'text'), ('text',)
BUTTONS = {
    '.pdf': ('summary', 'word'), '.docx': ('summary', 'pdf'),
    '.txt': ('summary',), '.vtt': ('summary',), '.srt': ('summary',),
    **dict.fromkeys(('.jpg', '.jpeg', '.png', '.webp'), IMAGE),
    **dict.fromkeys(('.mp4', '.mov', '.mkv', '.webm'), VIDEO),
    **dict.fromkeys(('.mp3', '.wav', '.m4a', '.ogg'), SOUND),
}


def text(key, **values):
    return TEXTS[key].format(**values)
