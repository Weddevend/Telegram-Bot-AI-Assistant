"""Set FILEAI_TEST_DATABASE_URL to exercise a disposable Postgres test database."""
import os
import secrets

import pytest

from fileai.postgres import PostgresWorkspace


def test_followup_after_restart():
    dsn = os.getenv('FILEAI_TEST_DATABASE_URL')
    if not dsn:
        pytest.skip('Requires a PostgreSQL test database')
    owner = -secrets.randbits(60)
    first = PostgresWorkspace(dsn, owner)
    try:
        source = first.allocate('.txt')
        source.write_bytes(b'original')
        first.store(source, 'notes.txt', 10)
        result = first.allocate('.txt')
        result.write_bytes(b'edited')
        first.publish(result)
        first.link_delivery(result.name, 11)
        second = PostgresWorkspace(dsn, owner)
        assert second.recent()[0][0] == result.name
        assert second.recent(10)[0] == (source.name, 'notes.txt')
        assert second.recent(1234) == []
        assert second.get(result.name).read_bytes() == b'edited'
        second.reset()
        assert first.recent() == []
    finally:
        first.reset()
