"""Read text from user documents and search it with BM25 (no extra model needed)."""
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .storage import ToolError

READABLE = {'.pdf', '.docx', '.txt', '.vtt', '.srt'}
MAX_CHARS = 2_000_000
STOPWORDS = set('''a an and are as at be by can did do does for from has have how i in is it its of on or
that the their there this to was were what when where which who will with you
и в во не на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было вот от
меня о из ему когда ли если или ни быть был до вас нибудь уж вам ведь там потом себя что это какой
какая какие сколько кто где чем для при об есть'''.split())


def read_pages(path: Path) -> list[str]:
    """Text of each PDF page; other formats have no pages and return one item."""
    if path.suffix == '.pdf':
        import pymupdf
        try:
            doc = pymupdf.open(path)
        except Exception:
            raise ToolError('The PDF is damaged and cannot be opened.') from None
        with doc:
            if doc.is_encrypted or len(doc) > 300:
                raise ToolError('The PDF is encrypted or longer than 300 pages.')
            # Split ligatures: otherwise "office" is stored with one ffi character and is never found.
            flags = pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES
            pages = [page.get_text(flags=flags) for page in doc]
    elif path.suffix == '.docx':
        pages = ['\n'.join(_docx_lines(path))]
    elif path.suffix in READABLE:
        pages = [path.read_text(encoding='utf-8', errors='replace')]
    else:
        raise ToolError('Wrong file type: only PDF, DOCX, TXT, VTT and SRT contain readable text.')
    if sum(map(len, pages)) > MAX_CHARS:
        raise ToolError('The document text is longer than 2,000,000 characters.')
    return pages


def _docx_lines(path):
    from docx import Document
    from docx.table import Table
    try:
        document = Document(str(path))
    except Exception:
        raise ToolError('The DOCX is damaged and cannot be opened.') from None
    # Keep tables in their place: invoices and equipment lists hold the facts there.
    for block in document.iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                yield ' | '.join(cell.text.strip() for cell in row.cells)
        else:
            yield block.text


def tokens(text: str) -> list[str]:
    """Lowercase words cut to 6 letters, a cheap stemmer for Russian, Kazakh and English endings."""
    words = re.findall(r'\w+', text.casefold().replace('ё', 'е'))
    return [w if w.isdigit() else w[:6] for w in words if w not in STOPWORDS]


@dataclass
class Passage:
    file_id: str
    name: str
    page: int
    text: str
    score: float = 0.0


def split(text: str, size=700, overlap=120) -> list[str]:
    """Windows of about `size` characters that end at a line or sentence when possible."""
    text = re.sub(r'[ \t]+', ' ', text).strip()
    parts, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            cut = max(text.rfind('\n', start + size // 2, end), text.rfind('. ', start + size // 2, end))
            end = cut + 1 if cut > 0 else end
        parts.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(start + 1, end - overlap)
    return [p for p in parts if p]


def search(query: str, passages: list[Passage], top=4, k1=1.5, b=0.75) -> list[Passage]:
    """Okapi BM25. A passage with no query word is never returned."""
    terms = set(tokens(query))
    # The file name is part of the searchable text: "invoice 102" should find invoice_102.pdf.
    bags = [Counter(tokens(p.name.replace('_', ' ') + ' ' + p.text)) for p in passages]
    if not terms or not bags:
        return []
    average = sum(sum(bag.values()) for bag in bags) / len(bags) or 1
    found = Counter(t for bag in bags for t in terms & bag.keys())
    for passage, bag in zip(passages, bags):
        length = sum(bag.values())
        passage.score = round(sum(
            math.log(1 + (len(bags) - found[t] + .5) / (found[t] + .5))
            * bag[t] * (k1 + 1) / (bag[t] + k1 * (1 - b + b * length / average))
            for t in terms & bag.keys()), 3)
    ranked = sorted((p for p in passages if p.score > 0), key=lambda p: -p.score)
    return ranked[:top]
