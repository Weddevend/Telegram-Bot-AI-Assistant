"""Opaque file IDs; paths and ownership are never selected by the model."""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse, parse_qs

MAX_INPUT = 20_000_000
MAX_OUTPUT = 49_000_000
MAX_STORAGE = 500_000_000
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.pdf', '.docx', '.mp4', '.mov', '.mkv', '.webm', '.mp3', '.wav', '.m4a', '.ogg', '.txt', '.vtt', '.srt'}

FILE_ID = re.compile(r'[a-f0-9]{32}\.[a-z0-9]+')
ROOT = Path(__file__).resolve().parents[1]
# Whisper and rembg need gigabytes of memory, so only two such jobs run at once.
HEAVY_JOBS = threading.BoundedSemaphore(2)


NO_SUBJECT_CODE = 3  # exit code of fileai.worker when a photo has nothing to cut out


class ToolError(ValueError):
    """An error whose text is written by this app and is safe to show to the model and user."""


class Workspace:
    """Files of one user. The base class keeps the name index in memory."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.deliveries: list[str] = []
        self.index: list[list] = []  # [file_id, label, message_id], oldest first

    def _save(self):
        """Persist the index. Only LocalWorkspace needs this."""

    def store(self, path: Path, label: str, message_id=None):
        self.index.append([path.name, label[:255], message_id])
        self._save()

    def recent(self, message_id=None):
        """Newest first as (file_id, name). A replied-to message puts its file first."""
        rows = [(f, label) for f, label, _ in reversed(self.index) if (self.root / f).is_file()]
        if message_id is None:
            return rows[:60]
        selected = [(f, label) for f, label, m in reversed(self.index)
                    if m == message_id and (self.root / f).is_file()][:1]
        return selected + [r for r in rows[:60] if r not in selected] if selected else []

    def link_delivery(self, file_id, message_id):
        for row in self.index:
            if row[0] == file_id:
                row[2] = message_id
        self._save()

    def clear_cache(self):
        """Nothing to drop: the files on disk are the storage itself."""

    def label(self, file_id: str) -> str:
        return next((name for f, name in self.recent() if f == file_id), file_id)

    def resolve(self, ref: str) -> str:
        """Accept a file ID or an exact file name (the newest file wins)."""
        ref = (ref or '').strip()
        if FILE_ID.fullmatch(ref):
            return ref
        for file_id, name in self.recent():
            if name.casefold() == ref.casefold():
                return file_id
        raise ToolError('Use a file ID or an exact file name from list_files.')

    def delete(self, ref: str) -> str:
        path = self.get(ref)
        name = self.label(path.name)
        path.unlink()
        self.index = [row for row in self.index if row[0] != path.name]
        self._save()
        return name

    def allocate(self, extension: str) -> Path:
        if extension not in EXTENSIONS:
            raise ToolError('Unsupported file extension.')
        self.check_quota()
        return self.root / (uuid.uuid4().hex + extension)

    def get(self, file_id: str, extensions=None) -> Path:
        file_id = self.resolve(file_id)
        path = self.root / file_id
        if path.is_symlink() or not path.is_file() or path.resolve().parent != self.root:
            raise ToolError('File unavailable. Upload it again.')
        if extensions and path.suffix not in extensions:
            raise ToolError('Wrong file type for this operation.')
        if path.stat().st_size > MAX_OUTPUT:
            raise ToolError('File exceeds processing limit.')
        return path

    def check_quota(self):
        size = sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())
        if size >= MAX_STORAGE:
            raise ToolError('Storage limit reached. Use /reset.')

    def publish(self, path: Path, name: str | None = None) -> dict:
        if path.parent != self.root or path.is_symlink() or not path.is_file():
            raise ToolError('No output was produced.')
        if not 0 < path.stat().st_size <= MAX_OUTPUT:
            path.unlink(missing_ok=True)
            raise ToolError('Output exceeds Telegram limit or is empty.')
        self.check_quota()
        name = name or 'result' + path.suffix
        self.store(path, name)
        self.deliveries.append(path.name)
        return {'file_id': path.name, 'name': name, 'bytes': path.stat().st_size}

    def cleanup(self, age=86400):
        for p in self.root.iterdir():
            if p.is_file() and time.time() - p.stat().st_mtime > age:
                p.unlink()
        self.index = [row for row in self.index if (self.root / row[0]).is_file()]
        self._save()

    def reset(self):
        count = sum((self.root / row[0]).is_file() for row in self.index)
        shutil.rmtree(self.root)
        self.root.mkdir(mode=0o700)
        self.deliveries.clear()
        self.index.clear()
        return count


class LocalWorkspace(Workspace):
    """Plain folder storage for running the bot without PostgreSQL (STORAGE=local)."""

    def __init__(self, root: Path):
        super().__init__(root)
        self.index_path = self.root / 'index.json'
        if self.index_path.is_file():
            self.index = json.loads(self.index_path.read_text(encoding='utf-8'))

    def _save(self):
        temp = self.index_path.with_suffix('.tmp')
        temp.write_text(json.dumps(self.index, ensure_ascii=False), encoding='utf-8')
        os.replace(temp, self.index_path)

    def cleanup(self, age=86400):
        self._save()  # keep the index itself from expiring
        super().cleanup(age)


def find_soffice() -> str | None:
    """LibreOffice is not on PATH by default on Windows and macOS."""
    found = shutil.which('soffice')
    if found:
        return found
    candidates = [Path('/Applications/LibreOffice.app/Contents/MacOS/soffice')]
    for variable in ('PROGRAMFILES', 'PROGRAMFILES(X86)'):
        if os.environ.get(variable):
            candidates.append(Path(os.environ[variable]) / 'LibreOffice' / 'program' / 'soffice.exe')
    return next((str(p) for p in candidates if p.exists()), None)


def run_worker(operation: str, source: Path, target: Path, timeout: int):
    """Run a heavy job in its own process so that it can be stopped on timeout."""
    with HEAVY_JOBS:
        run([sys.executable, '-m', 'fileai.worker', operation, str(source), str(target)],
            timeout, cwd=ROOT)


def run(args: list[str], timeout=300, cwd=None):
    try:
        subprocess.run(args, check=True, timeout=timeout, cwd=cwd,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        raise ToolError('Required executable missing. Run python -m fileai.doctor.') from None
    except subprocess.CalledProcessError as exc:
        if exc.returncode == NO_SUBJECT_CODE:
            raise ToolError('No clear person or object was found in this photo.') from None
        raise ToolError('Processing failed or timed out. Check file format and dependencies.') from None
    except subprocess.TimeoutExpired:
        raise ToolError('Processing failed or timed out. Check file format and dependencies.') from None


def youtube_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme != 'https' or parsed.username or parsed.password or parsed.port not in (None, 443):
        raise ToolError('Use an HTTPS YouTube video URL.')
    host = (parsed.hostname or '').lower()
    if host == 'youtu.be':
        video_id = parsed.path.strip('/')
    elif host in {'youtube.com', 'www.youtube.com', 'm.youtube.com'}:
        if parsed.path == '/watch':
            video_id = parse_qs(parsed.query).get('v', [''])[0]
        elif parsed.path.startswith(('/shorts/', '/embed/')):
            video_id = parsed.path.split('/')[2]
        else:
            video_id = ''
    else:
        video_id = ''
    if not re.fullmatch(r'[A-Za-z0-9_-]{11}', video_id):
        raise ToolError('Only individual YouTube videos are accepted.')
    return 'https://www.youtube.com/watch?v=' + video_id
