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


def _images_in_order(path: Path, images: list[str], originals: dict[str, Path]) -> bool:
    """Compare thumbnails so recompressing a photo for the PDF is allowed."""
    import pymupdf
    from PIL import Image, ImageChops, ImageStat

    with pymupdf.open(path) as pdf:
        if len(pdf) < len(images):
            return False
        for index, name in enumerate(images):
            page = pdf[index]
            pix = page.get_pixmap(matrix=pymupdf.Matrix(64 / page.rect.width, 64 / page.rect.height))
            actual = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
            with Image.open(originals[name]) as source:
                expected = source.convert('RGB').resize(actual.size)
            # The three synthetic photos differ by about 40 levels in the blue channel.
            if max(ImageStat.Stat(ImageChops.difference(expected, actual)).mean) > 10:
                return False
    return True


def _file_fits(path: Path, check: dict, originals: dict[str, Path]) -> bool:
    if path.suffix != check['file'] or not path.stat().st_size:
        return False
    if 'smaller_than' in check and path.stat().st_size >= originals[check['smaller_than']].stat().st_size:
        return False
    if {'pages', 'contains', 'page_patterns', 'excludes', 'images'} & check.keys():
        try:
            pages = documents.read_pages(path)
            if 'images' in check and not _images_in_order(path, check['images'], originals):
                return False
        except ValueError:
            return False
        if 'pages' in check and len(pages) != check['pages']:
            return False
        if 'page_patterns' in check:
            patterns = check['page_patterns']
            if len(patterns) != len(pages) or not all(matches(p, page) for p, page in zip(patterns, pages)):
                return False
        text = '\n'.join(pages)
        return (all(matches(p, text) for p in check.get('contains', []))
                and not any(matches(p, text) for p in check.get('excludes', [])))
    return True


def failed_checks(task, answer: str, created: list[Path], names: set[str], originals, asked=False, trace=()) -> list[dict]:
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
              'kept_originals': lambda: set(originals).issubset(names) == value,
              'tool': lambda: any(e['type'] == 'tool' and e['name'] == value and e['ok'] == check['ok']
                                  and check.get('args', {}).items() <= e['args'].items() for e in trace),
              'asked': lambda: asked == value,
              'exists': lambda: value in names,
              'deleted': lambda: value not in names}[kind]()
        if not ok:
            failed.append(check)
    return failed
