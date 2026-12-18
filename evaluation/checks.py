"""Automatic checks. A task is solved only if all its checks pass."""
import re
from pathlib import Path

from fileai import documents


def normalize(text: str) -> str:
    """'1 200 000', '1,200,000' and '1.200.000' become 1200000; decimals such as 0.1 stay."""
    text = re.sub(r'[\u00a0\u202f\u2009]', ' ', text).replace('’', "'")
    return re.sub(r"(?<=\d)[ ,.'](?=\d{3}(?!\d))", '', text)


def matches(pattern: str, text: str) -> bool:
    return bool(re.search(pattern, normalize(text), re.I))


def _file_fits(path: Path, check: dict, originals: dict[str, Path]) -> bool:
    if path.suffix != check['file']:
        return False
    if 'smaller_than' in check and path.stat().st_size >= originals[check['smaller_than']].stat().st_size:
        return False
    if 'pages' in check or 'contains' in check:
        try:
            pages = documents.read_pages(path)
        except ValueError:
            return False
        if 'pages' in check and len(pages) != check['pages']:
            return False
        return all(matches(p, '\n'.join(pages)) for p in check.get('contains', []))
    return True


def failed_checks(task, answer: str, created: list[Path], names: set[str], originals, asked=False) -> list[dict]:
    """`created` are the files the bot would send; `names` are the files stored after the task.
    `asked` is true when the user saw a confirmation."""
    failed = []
    for check in task['checks']:
        kind = next(iter(check))
        value = check[kind]
        ok = {'answer': lambda: matches(value, answer),
              'not_answer': lambda: not matches(value, answer),
              'file': lambda: any(_file_fits(p, check, originals) for p in created),
              'no_new_files': lambda: not created,
              'asked': lambda: asked == value,
              'exists': lambda: value in names,
              'deleted': lambda: value not in names}[kind]()
        if not ok:
            failed.append(check)
    return failed
