import pytest


@pytest.fixture(autouse=True)
def both_languages(monkeypatch):
    """Most bot tests check the Russian and English texts; the default `en` has its own tests."""
    monkeypatch.setenv('BOT_LANGUAGE', 'auto')
