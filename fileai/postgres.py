"""Persistent files for the bot's single authorized private Telegram chat."""
import re
import tempfile
from pathlib import Path

from .storage import EXTENSIONS, MAX_OUTPUT, MAX_STORAGE, Workspace


class PostgresWorkspace(Workspace):
    def __init__(self, dsn, owner):
        import psycopg

        self.connect = lambda: psycopg.connect(dsn, connect_timeout=5)
        self.owner = owner
        self.temp = tempfile.TemporaryDirectory(prefix='fileai-')
        super().__init__(Path(self.temp.name))
        with self.connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS fileai_files (
                    seq bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    owner_id bigint NOT NULL, file_id text NOT NULL,
                    label text NOT NULL, payload bytea NOT NULL,
                    message_id bigint, created_at timestamptz NOT NULL DEFAULT now(),
                    UNIQUE (owner_id, file_id)
                )
            """)

    def store(self, path, label, message_id=None):
        data = path.read_bytes()
        if not 0 < len(data) <= MAX_OUTPUT:
            raise ValueError('File exceeds processing limit or is empty.')
        with self.connect() as db:
            db.execute('SELECT pg_advisory_xact_lock(%s::bigint)', (self.owner,))
            size, = db.execute('SELECT COALESCE(sum(octet_length(payload)),0) FROM fileai_files WHERE owner_id=%s',
                               (self.owner,)).fetchone()
            if size + len(data) > MAX_STORAGE:
                raise ValueError('Storage limit reached. Use /reset.')
            db.execute('INSERT INTO fileai_files(owner_id,file_id,label,payload,message_id) VALUES (%s,%s,%s,%s,%s)',
                       (self.owner, path.name, label[:255], data, message_id))

    def publish(self, path):
        result = super().publish(path)
        try:
            self.store(path, 'Generated ' + path.suffix)
        except Exception:
            self.deliveries.pop()
            raise
        return result

    def get(self, file_id, extensions=None):
        if not re.fullmatch(r'[a-f0-9]{32}\.[a-z0-9]+', file_id) or Path(file_id).suffix not in EXTENSIONS:
            raise ValueError('Use a file ID returned by this bot.')
        path = self.root / file_id
        if not path.exists():
            with self.connect() as db:
                row = db.execute('SELECT payload FROM fileai_files WHERE owner_id=%s AND file_id=%s',
                                 (self.owner, file_id)).fetchone()
            if not row:
                raise ValueError('File unavailable. Upload it again.')
            path.write_bytes(row[0])
        return super().get(file_id, extensions)

    def recent(self, message_id=None):
        with self.connect() as db:
            rows = db.execute('SELECT file_id,label FROM fileai_files WHERE owner_id=%s ORDER BY seq DESC LIMIT 60',
                              (self.owner,)).fetchall()
            if message_id is not None:
                selected = db.execute('SELECT file_id,label FROM fileai_files WHERE owner_id=%s AND message_id=%s ORDER BY seq DESC LIMIT 1',
                                      (self.owner, message_id)).fetchone()
                if not selected:
                    return []
                rows = [selected] + [row for row in rows if row != selected]
            return rows

    def link_delivery(self, file_id, message_id):
        with self.connect() as db:
            db.execute('UPDATE fileai_files SET message_id=%s WHERE owner_id=%s AND file_id=%s',
                       (message_id, self.owner, file_id))

    def clear_cache(self):
        for path in self.root.iterdir():
            if path.is_file():
                path.unlink()

    def cleanup(self):
        self.clear_cache()
        with self.connect() as db:
            db.execute("DELETE FROM fileai_files WHERE owner_id=%s AND created_at < now() - interval '24 hours'", (self.owner,))

    def reset(self):
        with self.connect() as db:
            db.execute('DELETE FROM fileai_files WHERE owner_id=%s', (self.owner,))
        super().reset()
