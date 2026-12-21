"""Condition metadata and bounded PDF context for parsed evaluation tables."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pdfplumber
from pdfplumber.page import Page
from pdfplumber.utils import cluster_objects
from kdb_tools.agent import Chunk, Quote, problems_with
from kdb_tools.locate import find_quote
from pydantic import BaseModel, Field, TypeAdapter

from .result_tables import ResultTable


class EvaluationConditions(BaseModel):
    task: str | None = None
    benchmark: str | None = None
    suite: str | None = None
    embodiment: str | None = None
    perturbation: str | None = None
    trials: int | None = Field(default=None, ge=1)
    trials_reported: bool | None = None


class ColumnConditions(EvaluationConditions):
    column: str = Field(description="Exact column header from the structured table")


class SetupQuote(BaseModel):
    page: int = Field(ge=1)
    quote: str = Field(min_length=1, description="Short verbatim PDF quote supporting the evaluation conditions")


class TableSetup(EvaluationConditions):
    table: str = Field(description="Exact table label, such as Table 2")
    page: int = Field(ge=1)
    section: str | None = Field(default=None, description="Exact printed section label if the Structured block names one")
    metric: str | None = None
    benchmark_wide: bool = Field(default=False, description="The score aggregates across task suites in the named benchmark")
    columns: list[ColumnConditions] = Field(default_factory=list)
    evidence: list[SetupQuote] = Field(min_length=1, max_length=4)


def grounded_table_setups(pdf: Path) -> dict[tuple[int, str], TableSetup]:
    """Load source-verified context for comparison tables with an ambiguous evaluation scope."""
    source = Path(__file__).with_name("table_setups.json")
    records = json.loads(source.read_text(encoding="utf-8")).get(pdf.stem, [])
    if not records:
        return {}
    setups = TypeAdapter(list[TableSetup]).validate_python(records)
    with pdfplumber.open(pdf) as doc:
        return {
            (setup.page, setup.table.casefold()): setup
            for setup in setups
            if setup.page <= len(doc.pages) and all(
                ref.page <= len(doc.pages) and find_quote(doc.pages[ref.page - 1], ref.quote)
                for ref in setup.evidence
            )
        }


def caption_metric(caption: str) -> str | None:
    """Use a named metric when the caption explicitly identifies only one."""
    names = {
        name.removesuffix("s") for name in
        re.findall(r"\b(?:success rates?|accuracy|win rates?)\b", caption.casefold())
    }
    return names.pop() if len(names) == 1 else None


_ROBOT = re.compile(r"\b(?:robot(?:ic)?s?|arms?|manipulators?|hardware|platform|embodiment)\b", re.I)
_SETUP = re.compile(
    r"\b(?:we (?:use|used|deploy|deployed|evaluate|evaluated)|the (?:target|real) robot|"
    r"evaluation setup|experimental setup|robot platform|hardware setup)\b", re.I,
)
_TABLE_REFERENCE = re.compile(r"\b(?:reported|shown|summarized|summarised|presented)\s+in\s+table\b", re.I)


def setup_prose(page: Page, text: str) -> str:
    """Keep two-column prose in reading order when a central gutter is visible."""
    middle = page.width / 2
    lines = cluster_objects(page.extract_words(x_tolerance=1), "top", 2)
    across = [
        words for words in lines
        if words[0]["x0"] < middle - 25 and words[-1]["x1"] > middle + 25
    ]
    gutters = sum(
        not any(word["x0"] < middle + 3 and word["x1"] > middle - 3 for word in words)
        for words in across
    )
    if gutters < 4 or gutters < 0.35 * len(across):
        return text
    return "\n\n".join(
        page.crop(box).extract_text(x_tolerance=1) or ""
        for box in ((0, 0, middle, page.height), (middle, 0, page.width, page.height))
    )


def setup_excerpts(texts: list[str], active: list[int], tables: list[ResultTable]) -> list[tuple[int, str]]:
    """Find a few earlier-prose references and hardware descriptions for the active tables."""
    names = {table.label for table in tables}
    matchers = [re.compile(rf"\b{re.escape(name)}\b(?!\.\d)", re.I) for name in sorted(names)]
    references, hardware = [], {}
    seen = set()
    for page, text in enumerate(texts[:active[-1]], 1):
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if not (_SETUP.search(line) or any(pattern.search(line) for pattern in matchers)):
                continue
            snippet = "\n".join(lines[max(0, i - 1):i + 3]).strip()
            key = " ".join(snippet.split())
            if key in seen:
                continue
            seen.add(key)
            if _TABLE_REFERENCE.search(snippet) and any(pattern.search(snippet) for pattern in matchers):
                references.append((page, snippet[:650]))
            elif _SETUP.search(line) and _ROBOT.search(line + " " + " ".join(lines[i+1:i+3])):
                hardware.setdefault(page, snippet[:650])

    # Prefer specific references near the evaluation, then bounded hardware evidence.
    references.sort(key=lambda item: abs(active[0] - item[0]))
    return [*references[:2], *list(hardware.items())[:3]]


class BenchmarkCondition(SetupQuote):
    paper: str
    value: str


class BenchmarkProfile(BaseModel):
    benchmark: str
    suites: list[str]
    conditions: dict[str, BenchmarkCondition]
    for_paper: str | None = None


def grounded_benchmark_conditions(root: Path, *, paper_id: str | None = None) -> dict[tuple[str, str], dict[str, str]]:
    """Verify configured defaults against local source PDFs before using them."""
    data = Path(__file__).with_name("benchmark_profiles.json").read_bytes()
    profiles = TypeAdapter(list[BenchmarkProfile]).validate_json(data)
    defaults = {}
    # Apply general defaults first, then verified overrides for the active paper.
    for profile in sorted(profiles, key=lambda item: item.for_paper is not None):
        if profile.for_paper is not None and profile.for_paper != paper_id:
            continue
        verified = {}
        for field, source in profile.conditions.items():
            if field not in {"task", "embodiment"}:
                continue
            pdf = root / "papers" / f"{source.paper}.pdf"
            if pdf.is_file() and not problems_with(
                Chunk(pdf, [source.page]), [Quote(page=source.page, quote=source.quote)],
            ):
                verified[field] = source.value
        for suite in profile.suites:
            defaults.setdefault((profile.benchmark, suite), {}).update(verified)
    return defaults


_TOTAL_TRIALS = re.compile(
    r"\b(?:on|across)\s+(?:\d+|[a-z]+)\s+(?:\w+\s+){0,3}(?:suites|tasks|conditions)\s+"
    r"(?:over|across|in|for|with)\s+([\d,]+)\s+trials?\b",
    re.IGNORECASE,
)
_PER_RESULT_TRIALS = re.compile(
    r"\b([\d,]+)\s+trials?\s+(?:per|for each)\s+(?:task|suite|column|condition|result)\b",
    re.IGNORECASE,
)


def is_collective_trial_count(setup: TableSetup) -> bool:
    """Recognize totals and repeat counts that do not specify trials per result."""
    if setup.trials is None:
        return False
    quotes = " ".join(" ".join(ref.quote.split()) for ref in setup.evidence)
    totals = {int(n.replace(",", "")) for n in _TOTAL_TRIALS.findall(quotes)}
    per_result = {int(n.replace(",", "")) for n in _PER_RESULT_TRIALS.findall(quotes)}
    repeats = re.search(r"\bseeds?\b.{0,100}\biterations?\b", quotes, re.I)
    if repeats and not re.search(r"\b(?:trials?|rollouts?|episodes?)\b", quotes, re.I):
        return True
    return setup.trials in totals and setup.trials not in per_result
