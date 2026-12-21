"""Recover cells from captioned PDF result tables with horizontal rules."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import groupby
import re

from pdfplumber.page import Page
from pdfplumber.utils import cluster_objects

TABLE_NUMBER = r"(?:[A-Z]?\d+(?:\.\d+)*|[IVXLCDM]+)"
TABLE_CAPTION_SEPARATOR = r"[:.|∣]"
_CAPTION = re.compile(rf"^Table\s+({TABLE_NUMBER})\s*{TABLE_CAPTION_SEPARATOR}(?:\s|$)", re.IGNORECASE)
_CONTINUED = re.compile(rf"^Table\s+({TABLE_NUMBER})\s+\(continued\)", re.I)
_EVALUATION = re.compile(
    r"\b(results?|performance|success rates?|accuracy|scores?|evaluation|compar(?:e|ing|ison))\b",
    re.IGNORECASE,
)
_SCORE = re.compile(r"(?P<point>[−+-]?(?:\d+(?:\.\d+)?|\.\d+))(?:±\d+(?:\.\d+)?)?%?")
_MODEL_HEADERS = {"model", "models", "method", "methods", "policy", "algorithm"}
_NON_SCORE_HEADERS = {"param", "params", "parameters", "trials", "episodes", "samples", "rank", "count"}
_AGGREGATE_HEADERS = {"avg", "average", "overall", "mean"}
_SCORE_SUBHEADERS = {"sr", "success rate", "accuracy", "score"}
_SETUP_HEADERS = {"evaluation setup", "evaluation setting", "setup", "setting", "protocol"}
_DIRECTION = re.compile(r"\(?[↑↓]\)?")
_CITATION = re.compile(
    r"(?:\s*\[\d+(?:\s*,\s*\d+)*\]|\s*\([^()]*,\s*\d{4}[a-z]?\)|\s*\(ours\)"
    r"|\s+[A-Z][\w.'’-]*\s+et\s+al\.?\s+\(\d{4}[a-z]?\))$",
    re.I,
)

Word = dict


@dataclass(frozen=True)
class ResultCell:
    model: str
    column: str
    value: float
    quote: str
    page: int
    bbox: tuple[float, float, float, float]
    aggregate: bool = False
    suite: str | None = None


@dataclass(frozen=True)
class ResultTable:
    label: str
    caption: str
    page: int
    cells: tuple[ResultCell, ...]
    section: str | None = None
    next_model: str | None = None
    comparison_bounds: tuple[float, float, float, float] | None = None


def _lines(words: list[Word], tolerance: float = 2) -> list[list[Word]]:
    return [sorted(line, key=lambda word: word["x0"]) for line in cluster_objects(words, "top", tolerance)]


def _line_y(line: list[Word]) -> float:
    return (line[0]["top"] + line[0]["bottom"]) / 2


def _center(word: Word) -> float:
    return (word["x0"] + word["x1"]) / 2


def _text(words: list[Word]) -> str:
    return " ".join(word["text"] for word in words)


def _caption_reaches_table(
    lines: list[list[Word]], start: Word, table_top: float,
) -> bool:
    """Recognize long captions aligned with the table column."""
    prior = start["top"]
    for line in lines:
        word = next((word for word in line if abs(word["x0"] - start["x0"]) <= 6), None)
        if word is None or word["top"] <= prior:
            continue
        if word["top"] >= table_top or word["top"] - prior > 18:
            break
        if word["text"].casefold() in {"table", "fig.", "figure"}:
            return False
        prior = word["top"]
    return 0 < table_top - prior <= 24


def _caption(
    lines: list[list[Word]], left: float, right: float, top: float, bottom: float, width: float,
) -> tuple[str, str] | None:
    matches = []
    limit = width / 2 if right < width / 2 else width
    start = max(left - 32, width / 2) if left >= width / 2 else left - 48
    for line in lines:
        words = [word for word in line if start <= word["x0"] < limit]
        for index, word in enumerate(words):
            if word["text"].casefold() != "table":
                continue
            left_aligned = abs(word["x0"] - left) <= 32
            centered = (
                word["x0"] >= left - 48 and words[-1]["x1"] <= right + 48
                and abs((word["x0"] + words[-1]["x1"] - left - right) / 2) <= 12
            )
            if not (left_aligned or centered):
                continue
            y = word["top"]
            gap = top - y if y < top else y - bottom
            longer = left_aligned and 65 < top - y <= 130 and _caption_reaches_table(lines, word, top)
            if not (0 <= gap <= 65 or longer):
                continue
            text = _text(words[index:])
            match = _CAPTION.match(text)
            if match and _EVALUATION.search(text[match.end():]):
                matches.append((not left_aligned, gap, f"Table {match[1].upper()}", text))
    if matches:
        _, _, label, caption = min(matches)
        return label, caption
    return None


def _model(row: list[Word], first_score: Word) -> str:
    words = []
    for word in row:
        if word is first_score:
            break
        # A new field such as a parameter count after the model label.
        if words and word["x0"] - words[-1]["x1"] > 11:
            break
        words.append(word)
    return _CITATION.sub("", _text(words)).strip()


def _numbers(row: list[Word]) -> list[tuple[Word, re.Match[str]]]:
    return [
        (word, match)
        for index, word in enumerate(row)
        if (index == 0 or row[index - 1]["text"] != "±")
        and (match := _SCORE.fullmatch(word["text"]))
    ]


def _column_labels(header: list[Word], centers: list[float], left: float) -> list[str]:
    headings = [[] for _ in centers]
    for word in header:
        x = _center(word)
        if x >= left:
            column = min(range(len(centers)), key=lambda i: abs(x - centers[i]))
            headings[column].append(word)
    return [_text(words) for words in headings]


def _grouped_labels(headers: list[list[Word]], centers: list[float], left: float) -> list[str]:
    """Use the parent heading for each score in repeated score/rank pairs."""
    if len(headers) < 2 or len(centers) < 4 or len(centers) % 2:
        return []
    subheaders = _column_labels(headers[-1], centers, left)
    roles = [_DIRECTION.sub("", label).strip().casefold().rstrip(".") for label in subheaders]
    groups = list(zip(centers[::2], centers[1::2]))
    score_slots = []
    for index in range(0, len(roles), 2):
        pair = roles[index:index + 2]
        scores = [slot for slot, role in enumerate(pair, index) if role in _SCORE_SUBHEADERS]
        if "rank" not in pair or len(scores) != 1:
            return []
        score_slots.append(scores[0])

    parents = _column_labels(headers[-2], [(a + b) / 2 for a, b in groups], left)
    if any(not label for label in parents) or len(set(parents)) != len(parents):
        return []
    labels = ["rank"] * len(centers)
    for slot, parent in zip(score_slots, parents):
        labels[slot] = parent
    return labels


def _final_success_labels(
    headers: list[list[Word]], centers: list[float], left: float,
) -> list[str | None]:
    """Keep final outcomes in tables with paired partial and final scores."""
    if len(headers) < 2 or len(centers) < 4 or len(centers) % 2:
        return []
    labels = _column_labels(headers[-1], centers, left)
    roles = [label.casefold() for label in labels]
    if not all(
        partial.startswith(("grasp ", "partial ")) and final in {"success", "final success", "success rate"}
        for partial, final in zip(roles[::2], roles[1::2])
    ):
        return []
    parents = _column_labels(headers[0], [(a + b) / 2 for a, b in zip(centers[::2], centers[1::2])], left)
    if not all(parents) or len(set(parents)) != len(parents):
        return []
    return [label for parent in parents for label in (None, parent)]


def _wrapped_labels(
    headers: list[list[Word]], header: list[Word], centers: list[float], left: float,
) -> list[str]:
    """Join centered header fragments when each belongs to one numeric column."""
    if not 2 <= len(headers) <= 3:
        return []
    labels = [[] for _ in centers]
    for line in headers:
        fragments: list[list[Word]] = []
        for word in line:
            if _center(word) < left:
                continue
            if not fragments or word["x0"] - fragments[-1][-1]["x1"] > word["bottom"] - word["top"]:
                fragments.append([])
            fragments[-1].append(word)
        seen = set()
        for fragment in fragments:
            start, end = fragment[0]["x0"], fragment[-1]["x1"]
            middle = (start + end) / 2
            index = min(range(len(centers)), key=lambda i: abs(middle - centers[i]))
            pitch = min(abs(centers[index] - x) for i, x in enumerate(centers) if i != index)
            if index in seen or abs(centers[index] - middle) > pitch / 3:
                return []
            if any(start <= x <= end for i, x in enumerate(centers) if i != index):
                return []
            label = _text(fragment)
            if line is not header and label.casefold().rstrip(".") in _AGGREGATE_HEADERS:
                return []
            labels[index].append((line is header, label))
            seen.add(index)

    if any(
        len(parts) != (1 if any(main for main, _ in parts) else len(headers) - 1)
        for parts in labels
    ):
        return []
    return [" ".join(label for _, label in parts) for parts in labels]


def _read_cells(
    page: Page, headers: list[list[Word]], header: list[Word] | None, rows: list[list[Word]],
    *, score_left: float = 0, final_success_only: bool = False,
) -> tuple[ResultCell, ...]:
    numeric = [[(word, match) for word, match in _numbers(row) if _center(word) >= score_left] for row in rows]
    if not numeric or len(numeric[0]) < 2:
        return ()
    centers = [_center(word) for word, _ in numeric[0]]
    spacing = min(b - a for a, b in zip(centers, centers[1:]))
    if spacing < 12:
        return ()
    if any(
        len(row) != len(centers)
        or any(abs(_center(word) - x) > spacing / 3 for (word, _), x in zip(row, centers))
        for row in numeric
    ):
        return ()

    left = centers[0] - (centers[1] - centers[0]) / 2
    if final_success_only:
        labels = _final_success_labels(headers, centers, left)
        if not labels:
            return ()
    else:
        labels = _grouped_labels(headers, centers, left)
    if not labels:
        if header is None:
            return ()
        labels = _column_labels(header, centers, left)
        if len(headers) > 1 and not all(labels):
            labels = _wrapped_labels(headers, header, centers, left)
        if not labels or any(not label for label in labels) or len(set(labels)) != len(labels):
            return ()

    cells = []
    for row, numbers in zip(rows, numeric):
        model = _model(row, numbers[0][0])
        if not model:
            return ()
        for label, (word, match) in zip(labels, numbers):
            if label is None:
                continue
            name = label.casefold().rstrip(".")
            if name in _NON_SCORE_HEADERS:
                continue
            quote = match["point"]
            chars = word["chars"][:len(quote)]
            bbox = tuple(round(pos, 2) for pos in (
                min(char["x0"] for char in chars), min(char["y0"] for char in chars),
                max(char["x1"] for char in chars), max(char["y1"] for char in chars),
            ))
            cells.append(ResultCell(
                model, label, float(quote.replace("−", "-")), quote, page.page_number, bbox,
                aggregate=name in _AGGREGATE_HEADERS,
            ))
    return tuple(cells)


def _benchmark_sections(
    page: Page, headers: list[list[Word]], body: list[Word],
    caption: tuple[str, str],
) -> list[ResultTable]:
    """Read grids with a separate column header for each named benchmark."""
    heading = next((line for line in headers if line[0]["text"].casefold() == "benchmark"), [])
    model = next((word for word in heading if word["text"].casefold() in _MODEL_HEADERS), None)
    if model is None:
        return []

    model_left = (heading[0]["x1"] + model["x0"]) / 2
    lines = _lines(body, tolerance=4)
    starts = [i for i, row in enumerate(lines) if _center(row[0]) < model_left]
    tables = []
    for start, end in zip(starts, starts[1:] + [len(lines)]):
        row = lines[start]
        section = _text([word for word in row if _center(word) < model_left])
        header = [word for word in row if _center(word) >= model_left]
        if len(header) < 2 or any(_SCORE.fullmatch(word["text"]) for word in row):
            continue
        score_left = header[0]["x0"] - (_center(header[1]) - _center(header[0])) / 4
        rows = lines[start + 1:end]
        if not rows or any(row[0]["x0"] >= score_left for row in rows):
            continue
        cells = _read_cells(page, [header], header, rows, score_left=score_left)
        if cells:
            tables.append(ResultTable(*caption, page.page_number, cells, section))
    return tables


def _evaluation_sections(
    page: Page, headers: list[list[Word]], header: list[Word], words: list[Word],
    separator: float, bottom: float, right: float, caption: tuple[str, str],
) -> list[ResultTable]:
    """Use the printed setup within each ruled band, even when it spans rows."""
    model = next(word for word in header if word["text"].casefold() in _MODEL_HEADERS)
    model_left = model["x0"] - 1
    if not any(_text([word for word in line if word["x1"] <= model_left]).casefold() in _SETUP_HEADERS
               for line in headers):
        return []

    rules = sorted({separator, bottom} | {
        round(edge["top"], 2) for edge in page.horizontal_edges
        if separator < edge["top"] < bottom
        and edge["x0"] <= model["x0"] and abs(edge["x1"] - right) <= 1
    })
    sections = []
    for top, end in zip(rules, rules[1:]):
        band = [word for word in words if top < (word["top"] + word["bottom"]) / 2 < end]
        setup_lines = _lines([word for word in band if word["x1"] <= model_left])
        title = " ".join(_text(line) for line in setup_lines)
        if not title:
            continue
        rows = _lines([word for word in band if word["x0"] >= model_left])
        cells = _read_cells(page, headers, header, rows, final_success_only=True)
        if not cells:
            return []
        sections.append(ResultTable(*caption, page.page_number, cells, title))
    return sections if len({section.section for section in sections}) == len(sections) else []


def _is_change_row(row: list[Word]) -> bool:
    """Recognize a row made up of arrows, numeric changes and empty-cell marks."""
    text = _text(row)
    tokens = _DIRECTION.sub("", text).split()
    return (
        bool(_DIRECTION.search(text))
        and any(_SCORE.fullmatch(token) for token in tokens)
        and all(_SCORE.fullmatch(token) or token in {"-", "–", "—"} for token in tokens)
    )


def _comparison_scores(
    page: Page, header: list[Word], body: list[list[Word]], left: float,
) -> tuple[ResultCell, ...]:
    """Use the regular score grid for tables with separate change rows."""
    if len(header) < 2 or not any(_is_change_row(row) for row in body):
        return ()
    score_header = header[1:] if header[0]["text"].casefold() in _MODEL_HEADERS else header
    if len(score_header) < 2:
        return ()
    score_left = _center(score_header[0]) - (_center(score_header[1]) - _center(score_header[0])) / 2
    if score_left <= left + 8:
        return ()
    primary = [row for row in body if not _is_change_row(row)]
    if not primary or any(_center(row[0]) >= score_left for row in primary):
        return ()
    return _read_cells(page, [score_header], score_header, primary, score_left=score_left)


def _model_heading(words: list[Word]) -> str:
    # Subscripts can be on a second extracted line. Read the whole heading in x order.
    label = _text(sorted(words, key=lambda word: word["x0"]))
    return _CITATION.sub("", re.sub(r"\s*_\s*", "-", label)).strip()


def _suite_sections(
    page: Page, header: list[Word], rows: list[list[Word]], caption: tuple[str, str],
    *, left: float, right: float, first_model: str | None, continues: bool,
) -> ResultTable | None:
    """Recover repeated suite rows under centered model headings."""
    if len(header) < 3 or any(word["text"].casefold() in _MODEL_HEADERS for word in header):
        return None
    score_left = _center(header[0]) - (_center(header[1]) - _center(header[0])) / 2
    if score_left <= left + 8:
        return None

    groups: list[tuple[str, list[list[Word]]]] = []
    model = first_model
    heading: list[Word] = []
    entries: list[list[Word]] = []
    middle = (left + right) / 2
    for row in rows:
        if _center(row[0]) < score_left:
            if not model or len(_numbers(row)) < 3:
                return None
            entries.append(row)
            heading = []
            continue

        if entries:
            groups.append((model, entries))
            entries = []
        if not heading:
            model = None
        heading.extend(row)
        if abs((_center(heading[0]) + _center(heading[-1])) / 2 - middle) > (right - left) / 5:
            return None

        # Wait until the score row to finish a heading that may include a subscript.
        model = _model_heading(heading)
        if not any(char.isalpha() for char in model):
            return None
        if len(heading) > 8:
            return None

    if entries:
        groups.append((model, entries))
        heading = []
    if len(groups) < 2 or (heading and not continues):
        return None

    cells = []
    expected = None
    for name, entries in groups:
        numeric_cells = _read_cells(page, [header], header, entries, score_left=score_left)
        suites = tuple(dict.fromkeys(cell.model for cell in numeric_cells))
        if len(suites) != len(entries) or len(suites) < 3 or suites[-1].casefold().rstrip(".") not in _AGGREGATE_HEADERS:
            return None
        if expected is not None and suites != expected:
            return None
        expected = suites
        cells.extend(replace(cell, model=name, suite=cell.model,
                             aggregate=cell.model.casefold().rstrip(".") in _AGGREGATE_HEADERS)
                     for cell in numeric_cells)
    return ResultTable(*caption, page.page_number, tuple(cells), next_model=model if heading else None)


def extract_result_tables(page: Page, *, previous: list[ResultTable] | None = None) -> list[ResultTable]:
    """Find ruled tables with aligned numeric columns and a nearby caption."""
    spans = defaultdict(set)
    for edge in page.horizontal_edges:
        left, right = round(edge["x0"]), round(edge["x1"])
        if right - left >= 70:
            spans[left, right].add(round(edge["top"], 2))
    if not any(len(edges) >= 3 for edges in spans.values()):
        return []

    words = page.extract_words(x_tolerance=1, return_chars=True)
    lines = _lines(words)
    if not any(re.search(r"\btable\b", _text(line), re.I) for line in lines):
        return []

    tables = []
    for (left, right), edges in spans.items():
        if len(edges) < 3:
            continue
        rules = sorted(edges)
        span_words = [word for word in words if left - 1 <= word["x0"] and word["x1"] <= right + 1]
        aligned = _lines(span_words)
        for i in range(len(rules) - 2):
            top, separator = rules[i:i + 2]
            headers = [line for line in aligned if top < _line_y(line) < separator]
            header = next(
                (line for line in reversed(headers)
                 if any(word["text"].casefold() in _MODEL_HEADERS for word in line)),
                None,
            )
            if len(headers) == 1 and (header is None or header[0]["text"].casefold() in _MODEL_HEADERS):
                caption = _caption(lines, left, right, top, rules[-1], page.width)
                if caption:
                    # Combine subscripted model labels with their score row before reading columns.
                    body = _lines([
                        word for word in span_words if separator < (word["top"] + word["bottom"]) / 2 < rules[-1]
                    ], tolerance=4)
                    scores = _comparison_scores(page, headers[0], body, left)
                    if scores:
                        bounds = (left, page.height - rules[-1], right, page.height - top)
                        tables.append(ResultTable(*caption, page.page_number, scores, comparison_bounds=bounds))
                        break
            if header is None and len(headers) == 1:
                caption = _caption(lines, left, right, top, rules[-1], page.width)
                continuation = None
                if caption is None and previous:
                    continued = next((match for line in lines if 0 < top - _line_y(line) < 65
                                      and (match := _CONTINUED.match(_text(line)))), None)
                    if continued:
                        continuation = next((table for table in previous
                                             if table.label == f"Table {continued[1].upper()}"
                                             and table.next_model), None)
                    if continuation is not None:
                        caption = continuation.label, continuation.caption
                if caption:
                    body = [line for line in aligned if separator < _line_y(line) < rules[-1]]
                    continues = any(_line_y(line) > rules[-1]
                                    and _text(line).casefold() == "continued on next page" for line in lines)
                    found = _suite_sections(
                        page, headers[0], body, caption, left=left, right=right,
                        first_model=continuation.next_model if continuation else None, continues=continues,
                    )
                    if found is not None:
                        tables.append(found)
                        break
            if header is None and len(headers) < 2:
                continue

            if header:
                caption = _caption(lines, left, right, top, rules[-1], page.width)
                if caption:
                    sections = _evaluation_sections(
                        page, headers, header, span_words, separator, rules[-1], right, caption
                    )
                    if sections:
                        tables.extend(sections)
                        continue

            model_left = None
            if header and header[0]["text"].casefold() not in _MODEL_HEADERS:
                if header[0]["text"].casefold() == "benchmark":
                    caption = _caption(lines, left, right, top, rules[-1], page.width)
                    if caption:
                        body = [word for word in span_words if separator < (word["top"] + word["bottom"]) / 2 < rules[-1]]
                        tables.extend(_benchmark_sections(page, headers, body, caption))
                    continue
                # Only strip a leading setup column when the body has one row group.
                # Multi-group tables need a separate setup for each group.
                if i != len(rules) - 3 or len(headers) < 2:
                    continue
                model_index = next(i for i, word in enumerate(header) if word["text"].casefold() in _MODEL_HEADERS)
                model_word = header[model_index]
                model_left = next((
                    edge["x0"] for edge in page.vertical_edges
                    if header[model_index - 1]["x1"] <= edge["x0"] <= model_word["x0"]
                    and edge["top"] <= model_word["top"] <= edge["bottom"]
                ), None)
                if model_left is None:
                    continue

            rows = []
            cells = ()
            bottom = separator
            for rule in rules[i + 2:]:
                band = [line for line in aligned if bottom < _line_y(line) < rule]
                if model_left is not None:
                    band = [[word for word in line if word["x0"] >= model_left] for line in band]
                    band = [line for line in band if line]
                if not band:
                    break
                candidate = _read_cells(page, headers, header, rows + band)
                if not candidate:
                    break
                rows.extend(band)
                cells = candidate
                bottom = rule
            caption = _caption(lines, left, right, top, bottom, page.width)
            if cells and caption:
                tables.append(ResultTable(*caption, page.page_number, cells))

    return tables


def render_result_tables(tables: list[ResultTable]) -> str:
    """Compact layout for the model, with point estimates and exact PDF boxes."""
    blocks = []
    for table in tables:
        rows = [
            f"Structured {table.caption}" + (f" [section: {table.section}]" if table.section else ""),
            "Each cell is quoted as value @ [x0,y0,x1,y1]. Coordinates use the PDF bottom-left origin.",
        ]
        if table.comparison_bounds is not None:
            models = ", ".join(dict.fromkeys(cell.model for cell in table.cells))
            columns = ", ".join(dict.fromkeys(cell.column for cell in table.cells))
            rows.append(f"Model rows: {models}. Score columns: {columns}.")
            rows.append("Python read the primary score cells and their coordinates. "
                        "Return one setup for the table. The arrow-marked change rows were excluded.")
            blocks.append("\n".join(rows))
            continue
        if table.cells and table.cells[0].suite is not None:
            columns = ", ".join(dict.fromkeys(cell.column for cell in table.cells))
            suites = ", ".join(dict.fromkeys(cell.suite for cell in table.cells if not cell.aggregate))
            models = ", ".join(dict.fromkeys(cell.model for cell in table.cells))
            rows.append(f"Grouped model headings: {models}. Printed suite rows: {suites}. Columns: {columns}.")
            rows.append("Python read the cells. Return one setup for this page and the shared columns; "
                        "Python sets the suite from each printed suite row.")
            blocks.append("\n".join(rows))
            continue
        for model, cells in groupby(table.cells, key=lambda cell: cell.model):
            entries = [
                f"{cell.column}{' (aggregate)' if cell.aggregate else ''}: "
                f"{cell.quote} @ {list(cell.bbox)}"
                for cell in cells
            ]
            rows.append(f"{model} | " + " | ".join(entries))
        blocks.append("\n".join(rows))
    return "\n\n".join(blocks)
