"""Write highlighted PDF regions as PNGs and a local HTML preview."""

from __future__ import annotations

from base64 import b64encode
from contextlib import ExitStack
from dataclasses import dataclass
from html import escape
from io import BytesIO
from pathlib import Path
from tempfile import mkdtemp
import webbrowser

import pdfplumber
from kdb_tools.actions import Context
from kdb_tools.locate import find_quote_lines, inside
from kdb_tools.media import fetch, lookup
from kdb_tools.tools import KdbTools
from pdfplumber.page import Page

from .ask import Answer, cited_entries, format_citation


@dataclass(frozen=True)
class CitationPreview:
    html: Path
    images: tuple[Path, ...]


def _region_png(page: Page, entry: dict) -> bytes:
    x0, y0, x1, y1 = entry["bbox"]
    x_min, y_min, x_max, y_max = page.bbox
    top, bottom = page.height - y1, page.height - y0
    left, right = (x_min, x_max) if "value" in entry else (max(x_min, x0 - 18), min(x_max, x1 + 18))
    crop = (left, max(y_min, top - 13), right, min(y_max, bottom + 13))
    image = page.crop(crop).to_image(resolution=144, antialias=True)

    text = entry.get("quote") or str(entry.get("value", ""))
    matches = [lines for lines in find_quote_lines(page, text)
               if all(inside(line, entry["bbox"]) for line in lines)] if text else []
    highlights = matches[0] if len(matches) == 1 else [entry["bbox"]]
    for left, lower, right, upper in highlights:
        image.draw_rect(
            (left, page.height - upper, right, page.height - lower),
            fill=(255, 215, 0, 92), stroke_width=0,
        )

    buffer = BytesIO()
    image.save(buffer, format="PNG", quantize=False)
    return buffer.getvalue()


def _pdf(ctx: Context, sha256: str, stack: ExitStack) -> pdfplumber.PDF:
    source = lookup(ctx.lake, sha256)
    if source is None:
        raise ValueError("The cited file has no registered media row.")
    if source["media_type"] != "application/pdf":
        raise ValueError("The cited file is not a PDF.")
    data = fetch(ctx.store, source)
    if isinstance(data, str):
        raise ValueError(data)
    return stack.enter_context(pdfplumber.open(BytesIO(data)))


def create(answer: Answer, ctx: Context) -> CitationPreview | None:
    """Write the highlighted regions and a self-contained view of the citations."""
    if not answer.answerable or not answer.claims:
        return None

    tools = KdbTools(ctx.root, ctx=ctx)
    sections = []
    images = []
    folder = Path(mkdtemp(prefix="kdb-ask-show-"))
    with ExitStack() as stack:
        pdfs = {}
        for claim in answer.claims:
            figures = []
            for index, entry in cited_entries(tools, claim):
                if entry is None:
                    figures.append(f"<p>Evidence entry {index} is unavailable.</p>")
                    continue

                caption = escape(format_citation(ctx, entry).strip())
                try:
                    sha256 = entry["sha256"]
                    if sha256 not in pdfs:
                        pdfs[sha256] = _pdf(ctx, sha256, stack)
                    page_no = entry["page"]
                    document = pdfs[sha256]
                    if not 1 <= page_no <= len(document.pages):
                        raise ValueError(f"PDF page {page_no} is outside the document.")
                    png = _region_png(document.pages[page_no - 1], entry)
                except (KeyError, TypeError, ValueError, OSError) as exc:
                    region = f"<p>Region unavailable. {escape(str(exc))}</p>"
                else:
                    image_path = folder / f"evidence-{len(images) + 1:02d}.png"
                    image_path.write_bytes(png)
                    images.append(image_path)
                    encoded = b64encode(png).decode("ascii")
                    region = f'<img src="data:image/png;base64,{encoded}" alt="Highlighted PDF region">'
                figures.append(f"<figure>{region}<figcaption>{caption}</figcaption></figure>")
            sections.append(f"<section><p>{escape(claim.text)}</p>{''.join(figures)}</section>")

    path = folder / "evidence.html"
    path.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>kDB cited evidence</title>'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<style>body{font:16px/1.5 system-ui,sans-serif;color:#17212b;background:#fff;'
        'max-width:70rem;margin:2rem auto;padding:0 1rem}section{padding:.75rem 0;border-top:1px solid #d9dee3}'
        'figure{margin:1rem 0}img{display:block;max-width:100%;height:auto;border:1px solid #d9dee3}'
        'figcaption{margin-top:.5rem;color:#3a4a59;white-space:pre-line}</style>'
        '<h1>Cited evidence</h1>' + "".join(sections) + "</html>",
        encoding="utf-8",
    )
    return CitationPreview(path, tuple(images))


def open_preview(path: Path) -> None:
    try:
        webbrowser.open(path.as_uri())
    except (webbrowser.Error, OSError):
        # The CLI prints the path for readers on hosts without a browser.
        pass
