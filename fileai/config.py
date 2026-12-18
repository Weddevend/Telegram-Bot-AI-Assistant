import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

@dataclass(frozen=True)
class Settings:
    token: str
    api_key: str
    model: str
    user_id: int | None
    tracing: bool
    storage: str = 'postgres'

    @classmethod
    def load(cls):
        load_dotenv(ROOT / '.env')
        # Never automatically trace raw agent inputs, errors, or chat identifiers.
        tracing = os.getenv('LANGSMITH_TRACING', 'false').lower() == 'true'
        os.environ['LANGSMITH_TRACING'] = 'false'
        os.environ['LANGCHAIN_TRACING_V2'] = 'false'
        os.environ['LANGSMITH_HIDE_INPUTS'] = 'true'
        os.environ['LANGSMITH_HIDE_OUTPUTS'] = 'true'
        uid = os.getenv('ALLOWED_TELEGRAM_USER_ID', '').strip()
        if uid and (not uid.isascii() or not uid.isdigit() or not 0 < int(uid) < 2**63):
            raise ValueError('ALLOWED_TELEGRAM_USER_ID must be blank or a positive numeric Telegram ID.')
        values = [os.getenv(k, '').strip() for k in ('TELEGRAM_BOT_TOKEN', 'OPENROUTER_API_KEY', 'MODEL_NAME')]
        if not all(values):
            raise ValueError('Set TELEGRAM_BOT_TOKEN, OPENROUTER_API_KEY and MODEL_NAME in .env.')
        storage = os.getenv('STORAGE', '').strip().lower() or 'postgres'
        if storage not in {'postgres', 'local'}:
            raise ValueError('STORAGE must be postgres or local.')
        return cls(*values, int(uid) if uid else None, tracing, storage)
