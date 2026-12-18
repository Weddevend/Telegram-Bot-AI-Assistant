"""English messages, progress labels and buttons for FileAI."""

TEXTS = {'start': 'Hi! I am FileAI, an assistant for documents and media files.\n'
          '\n'
          'Send a file and say what to do. For example:\n'
          '• “What is the late payment penalty in the contract?”\n'
          '• “Add up the three invoices and save the total to Word”\n'
          '• “Merge these PDFs” or “keep pages 2–4”\n'
          '• “Compress the video”, “remove the background”, “transcribe this”\n'
          '\n'
          '/files — my files\n'
          '/reset — delete all files and memory\n'
          '\n'
          'Files are kept for 24 hours. Requests and the document text I read go to the language model. '
          'Photos and videos are processed locally.',
 'private': 'This bot is private. Your Telegram ID: {id}\n'
            'If this is your bot, put this number into ALLOWED_TELEGRAM_USER_ID in the .env file and '
            'restart the bot.',
 'no_files': 'No files yet. Send a document, photo, video or audio.',
 'unsupported': 'This format is not supported, or the file is larger than 20 MB.',
 'upload_failed': 'Upload failed. Try again or send a smaller file.',
 'received': 'Got the file: {name}\nWhat should I do? Pick one or write it in your own words.\nID: {id}',
 'working': '⏳ Thinking…',
 'checking': '🔎 Checking the result…',
 'file_missing': 'This file is unavailable. Please upload it again.',
 'confirm': 'Delete permanently?\n{files}',
 'yes': '🗑 Delete',
 'no': 'Cancel',
 'expired': 'This request has expired.',
 'rate_limit': 'The model request limit is reached. Try again later.',
 'model_access': 'Model access denied. Check the API key and permissions.',
 'model_connection': 'Could not reach the model service. Check the connection and try again later.',
 'model_missing': 'Model or required tools unavailable. Check MODEL_NAME.',
 'model_balance': 'Insufficient credits for the model request.',
 'model_failed': 'The model request failed. Try again later.',
 'failed': 'The request failed. Please try again.',
 'reset_alone': 'To delete all your data, send /reset as a separate message.',
 'reset_failed': 'The cleanup did not finish. Repeat /reset.',
 'reset_done': 'Files deleted: {count}. The chat memory and the database binding are gone. Telegram '
               'messages and records of external services remain.'}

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
