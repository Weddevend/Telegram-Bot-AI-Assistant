"""One PostgreSQL database per Telegram sender, plus a private scratch directory."""
import re
import tempfile
from pathlib import Path
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

from .storage import EXTENSIONS, MAX_OUTPUT, MAX_STORAGE, Workspace


FILES_TABLE = """
    CREATE TABLE IF NOT EXISTS fileai_files (
        seq bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        owner_id bigint NOT NULL, file_id text NOT NULL,
        label text NOT NULL, payload bytea NOT NULL,
        message_id bigint, created_at timestamptz NOT NULL DEFAULT now(),
        UNIQUE (owner_id, file_id)
    )
"""
EXPIRE = "DELETE FROM fileai_files WHERE owner_id=%s AND created_at < now() - interval '24 hours'"


class UserDatabases:
    def __init__(self, dsn):
        self.dsn = dsn

    def initialize(self):
        with psycopg.connect(self.dsn, connect_timeout=5) as db:
            db.execute(FILES_TABLE)
            db.execute("""
                CREATE TABLE IF NOT EXISTS fileai_user_databases (
                    owner_id bigint PRIMARY KEY, db_name name UNIQUE NOT NULL,
                    ready boolean NOT NULL DEFAULT true
                )
            """)
            # Pin the legacy single-owner database before expiry or a reset can empty it.
            db.execute("""
                INSERT INTO fileai_user_databases(owner_id, db_name)
                SELECT owner_id, current_database() FROM fileai_files
                ORDER BY seq LIMIT 1 ON CONFLICT DO NOTHING
            """)
            users = db.execute('SELECT owner_id, db_name FROM fileai_user_databases WHERE ready').fetchall()
        for owner, name in users:
            with psycopg.connect(self.dsn, dbname=name, connect_timeout=5) as storage:
                storage.execute(EXPIRE, (owner,))

    def lookup(self, owner):
        with psycopg.connect(self.dsn, connect_timeout=5) as db:
            row = db.execute('SELECT db_name FROM fileai_user_databases WHERE owner_id=%s AND ready',
                             (owner,)).fetchone()
        return make_conninfo(self.dsn, dbname=row[0]) if row else None

    def provision(self, owner):
        # CREATE DATABASE requires autocommit. Hold a session lock across creation,
        # table setup and publication of the mapping, even with two bot processes.
        with psycopg.connect(self.dsn, autocommit=True, connect_timeout=5) as admin:
            admin.execute('SELECT pg_advisory_lock(%s::bigint)', (owner,))
            # Reserve a random name first. After interruption the same owner
            # resumes setup of the same database on the next upload.
            admin.execute("""
                INSERT INTO fileai_user_databases(owner_id, db_name, ready)
                VALUES (%s, %s, false) ON CONFLICT (owner_id) DO NOTHING
            """, (owner, 'fileai_user_' + uuid4().hex))
            name, ready = admin.execute(
                'SELECT db_name, ready FROM fileai_user_databases WHERE owner_id=%s',
                (owner,)).fetchone()
            dsn = make_conninfo(self.dsn, dbname=name)
            if ready:
                return dsn
            identifier = sql.Identifier(name)
            if not admin.execute('SELECT 1 FROM pg_database WHERE datname=%s', (name,)).fetchone():
                admin.execute(sql.SQL('CREATE DATABASE {}').format(identifier))
            admin.execute(sql.SQL('REVOKE CONNECT ON DATABASE {} FROM PUBLIC').format(identifier))
            with psycopg.connect(dsn, connect_timeout=5) as storage:
                storage.execute(FILES_TABLE)
            admin.execute('UPDATE fileai_user_databases SET ready=true WHERE owner_id=%s', (owner,))
            return dsn


class PostgresWorkspace(Workspace):
    def __init__(self, dsn, owner):
        if isinstance(dsn, str):
            databases = UserDatabases(dsn)
            databases.initialize()
        else:
            databases = dsn
        self.owner = owner
        self.databases = databases
        self.dsn = databases.lookup(owner)
        self.temp = tempfile.TemporaryDirectory(prefix='fileai-')
        super().__init__(Path(self.temp.name))

    def connect(self):
        if not self.dsn:
            raise ValueError('File unavailable. Upload it again.')
        return psycopg.connect(self.dsn, connect_timeout=5)

    def store(self, path, label, message_id=None):
        data = path.read_bytes()
        if not 0 < len(data) <= MAX_OUTPUT:
            raise ValueError('File exceeds processing limit or is empty.')
        if not self.dsn:
            self.dsn = self.databases.provision(self.owner)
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
        if not self.dsn:
            return []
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
        if self.dsn:
            with self.connect() as db:
                db.execute(EXPIRE, (self.owner,))

    def reset(self):
        if self.dsn:
            with self.connect() as db:
                db.execute('DELETE FROM fileai_files WHERE owner_id=%s', (self.owner,))
        super().reset()
