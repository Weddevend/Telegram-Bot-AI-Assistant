"""One PostgreSQL database per Telegram sender, plus a private scratch directory."""
from contextlib import contextmanager
import tempfile
from pathlib import Path
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

from .storage import EXTENSIONS, MAX_OUTPUT, MAX_STORAGE, ToolError, Workspace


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
            db.execute("""
                CREATE TABLE IF NOT EXISTS fileai_empty_databases (
                    db_name name PRIMARY KEY
                )
            """)
            # Keep the original owner's files accessible across upgrades.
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

    @contextmanager
    def locked(self, owner):
        # Serialize writes and resets even when separate processes handle the same user.
        # CREATE DATABASE requires autocommit; closing the session releases the lock.
        with psycopg.connect(self.dsn, autocommit=True, connect_timeout=5) as admin:
            admin.execute('SELECT pg_advisory_lock(%s::bigint)', (owner,))
            yield admin

    def provision(self, owner):
        with self.locked(owner) as admin:
            return self._provision(admin, owner)

    def _provision(self, admin, owner):
        row = admin.execute(
            'SELECT db_name, ready FROM fileai_user_databases WHERE owner_id=%s',
            (owner,)).fetchone()
        if row:
            name, ready = row
            if ready:
                return make_conninfo(self.dsn, dbname=name)
        else:
            # Claim a scrubbed database or reserve a fresh name in one transaction.
            with admin.transaction():
                empty = admin.execute("""
                    DELETE FROM fileai_empty_databases WHERE db_name = (
                        SELECT db_name FROM fileai_empty_databases
                        LIMIT 1 FOR UPDATE SKIP LOCKED
                    ) RETURNING db_name
                """).fetchone()
                name = empty[0] if empty else 'fileai_user_' + uuid4().hex
                admin.execute("""
                    INSERT INTO fileai_user_databases(owner_id, db_name, ready)
                    VALUES (%s, %s, false)
                """, (owner, name))
        identifier = sql.Identifier(name)
        if not admin.execute('SELECT 1 FROM pg_database WHERE datname=%s', (name,)).fetchone():
            admin.execute(sql.SQL('CREATE DATABASE {}').format(identifier))
        admin.execute(sql.SQL('REVOKE CONNECT ON DATABASE {} FROM PUBLIC').format(identifier))
        dsn = make_conninfo(self.dsn, dbname=name)
        with psycopg.connect(dsn, connect_timeout=5) as storage:
            storage.execute(FILES_TABLE)
        admin.execute('UPDATE fileai_user_databases SET ready=true WHERE owner_id=%s', (owner,))
        return dsn

    def clear_user(self, owner):
        with self.locked(owner) as admin:
            row = admin.execute(
                'SELECT db_name, ready FROM fileai_user_databases WHERE owner_id=%s',
                (owner,)).fetchone()
            if not row:
                return 0
            name, ready = row
            primary = name == admin.info.dbname
            count = 0
            # Commit file removal before releasing the mapping. On a failure,
            # a retry can safely resume without exposing the database to another user.
            if ready:
                with psycopg.connect(self.dsn, dbname=name, connect_timeout=5) as storage:
                    count = storage.execute('DELETE FROM fileai_files WHERE owner_id=%s', (owner,)).rowcount
                    if not primary and storage.execute('SELECT 1 FROM fileai_files LIMIT 1').fetchone():
                        raise RuntimeError('Unexpected files in private database')
            with admin.transaction():
                admin.execute('DELETE FROM fileai_user_databases WHERE owner_id=%s', (owner,))
                if not primary:
                    admin.execute('INSERT INTO fileai_empty_databases(db_name) VALUES (%s)', (name,))
            return count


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
            raise ToolError('File unavailable. Upload it again.')
        return psycopg.connect(self.dsn, connect_timeout=5)

    def store(self, path, label, message_id=None):
        data = path.read_bytes()
        if not 0 < len(data) <= MAX_OUTPUT:
            raise ToolError('File exceeds processing limit or is empty.')
        with self.databases.locked(self.owner) as admin:
            self.dsn = self.databases._provision(admin, self.owner)
            with self.connect() as db:
                size, = db.execute('SELECT COALESCE(sum(octet_length(payload)),0) FROM fileai_files WHERE owner_id=%s',
                                   (self.owner,)).fetchone()
                if size + len(data) > MAX_STORAGE:
                    raise ToolError('Storage limit reached. Use /reset.')
                db.execute('INSERT INTO fileai_files(owner_id,file_id,label,payload,message_id) VALUES (%s,%s,%s,%s,%s)',
                           (self.owner, path.name, label[:255], data, message_id))

    def delete(self, ref):
        file_id = self.resolve(ref)
        with self.connect() as db:
            row = db.execute('DELETE FROM fileai_files WHERE owner_id=%s AND file_id=%s RETURNING label',
                             (self.owner, file_id)).fetchone()
        if not row:
            raise ToolError('File unavailable. Upload it again.')
        (self.root / file_id).unlink(missing_ok=True)
        return row[0]

    def get(self, file_id, extensions=None):
        file_id = self.resolve(file_id)
        if Path(file_id).suffix not in EXTENSIONS:
            raise ToolError('Use a file ID returned by this bot.')
        path = self.root / file_id
        if not path.exists():
            with self.connect() as db:
                row = db.execute('SELECT payload FROM fileai_files WHERE owner_id=%s AND file_id=%s',
                                 (self.owner, file_id)).fetchone()
            if not row:
                raise ToolError('File unavailable. Upload it again.')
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
        count = self.databases.clear_user(self.owner)
        self.dsn = None
        super().reset()
        return count
