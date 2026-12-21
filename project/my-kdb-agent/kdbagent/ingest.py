"""ingest <pdf>: read one paper and add what it says to your lake.

What the starter does: it registers the PDF in the lake's media table with the RegisterMedia
action, so every row can cite it by its sha256. Then it reads the paper a few pages at a time with
the extraction agent from kdb-tools, whose output is your typed facts. Every fact is a
kdb_tools.agent.Quote, so the agent sends back any quote that is not on the page it names. Last,
it checks the rows you wrote with okf-validate and okf-ground.

What is yours: better instructions, how pages are chunked, table cells, ontology terms, aliases,
contested claims, and write_rows, which turns the facts into rows of the VLA tables.
"""

from __future__ import annotations

import logging
from collections import Counter
import sys
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Iterator, Literal

import pdfplumber
from kdb_tools import guard
from kdb_tools.actions import Context
from kdb_tools.actions.objects import RegisterMedia
from kdb_tools.agent import Chunk, Quote, extraction_agent, problems_with, toolset
from kdb_tools.bundle import load as load_bundle, read_page, resolve
from kdb_tools.locate import find_quote as find_pdf_boxes
from kdb_tools.locate import inside
from kdb_tools.media import sha256_of
from kdb_tools.tools import Checked, KdbTools, Match
from kdb_tools.validate import ancestors, normalize_name
from physical_ai_kdb.rules import missing_conditions, vla
from pydantic import BaseModel, Field, PrivateAttr, ValidationError
from pydantic_ai import Agent, RunContext
from kdb_tools.annotate import highlight
import re
import json
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects
import hashlib
from pydantic_ai import ModelRetry
from pydantic_ai.capabilities import Hooks
from pydantic_ai.exceptions import AgentRunError, ToolRetryError, UnexpectedModelBehavior
from pydantic_ai.usage import UsageLimits

from .disputes import Dispute, PriorClaim, find_prior_claims as lookup_prior_claims, write_disputes
from .request_guard import request_size_guard
from .result_conditions import (
    EvaluationConditions, TableSetup, caption_metric, grounded_benchmark_conditions,
    grounded_table_setups, is_collective_trial_count, setup_excerpts, setup_prose,
)
from .result_tables import TABLE_CAPTION_SEPARATOR, TABLE_NUMBER, ResultTable, extract_result_tables, render_result_tables

logger = logging.getLogger(__name__)
LOOKUP_REQUEST_LIMIT = 8
PRECEDING_PAGE_CHARS = 4000
RESULT_TERM_KINDS = {
    "task": "tasks",
    "benchmark": "benchmarks",
    "suite": "benchmarks",
    "embodiment": "embodiments",
    "perturbation": "perturbations",
}
RESULT_TABLE_CAPTION = re.compile(
    rf"\bTable[ \t]+{TABLE_NUMBER}[ \t]*{TABLE_CAPTION_SEPARATOR}"
    r"[ \t]*[^\n]*\b(?:results?|performance|success rates?|accuracy)\b",
    re.IGNORECASE,
)


class Fact(Quote):
    entity: str = Field(
        description="the model the sentence is about, named as the paper names it"
    )
    kind: Literal["model"]
    sentence: str = Field(description="one sentence in your own words that the quote supports")


class ModelFact(Quote):
    name: str
    aliases: list[str] = Field(default_factory=list)
    description: str | None = None
    model_class: str | None = None


class ModelAliasProfile(BaseModel):
    name: str
    alias: str
    evidence: list[Quote] = Field(min_length=1)


class DatasetFact(Quote):
    name: str
    aliases: list[str] = Field(default_factory=list)
    description: str | None = None
    collection: list[str] = Field(default_factory=list)
    embodiments: list[str] = Field(default_factory=list)
    tasks: list[str] = Field(default_factory=list)
    modalities: list[str] = Field(default_factory=list)
    evaluation_only: bool = False


class TrainingFact(Quote):
    model: str
    dataset: str
    role: str | None = None
    starting_checkpoint: str | None = None


class PostTrainingProfile(BaseModel):
    starting_checkpoint: str
    resulting_model: str
    training_dataset: str
    dataset_labels: list[str]
    model_group_labels: list[str] = Field(default_factory=list)
    training_evidence: list[Quote] = Field(min_length=1)
    context_evidence: list[Quote] = Field(min_length=1)


class ResultFact(Quote, EvaluationConditions):
    _structured_comparison_cell: bool = PrivateAttr(default=False)
    _benchmark_wide: bool = PrivateAttr(default=False)

    model: str
    value: float
    metric: str
    cell_bbox: list[float] | None = Field(
        default=None,
        min_length=4,
        max_length=4,
        description="For a PDF table result, the value's [x0, y0, x1, y1] box from find_value",
    )


class ChunkFacts(BaseModel):
    # Preserve compatibility with our existing tests.
    facts: list[Fact] = Field(default_factory=list)

    # New structured extraction outputs.
    models: list[ModelFact] = Field(default_factory=list)
    datasets: list[DatasetFact] = Field(default_factory=list)
    training: list[TrainingFact] = Field(default_factory=list)
    results: list[ResultFact] = Field(default_factory=list)
    table_setups: list[TableSetup] = Field(default_factory=list)
    disputes: list[Dispute] = Field(default_factory=list)
    paper_title: str | None = Field(
        default=None,
        description="Exact paper title as printed in the PDF, if visible on these pages",
    )


INSTRUCTIONS = """
You are extracting evidence-grounded information from research papers
about vision-language-action (VLA) robot models.

Use the active PDF pages as the source of all new evidence. A preceding page
excerpt may clarify evaluation conditions for an active-page result when the
text links both to the same experiment. Only cite active pages. Keep conditions
for different experiments separate, including simulated and real-robot setups.

Extract information into these categories:

1. models:
   Models described in the paper, including their names,
   aliases, descriptions, and model classes. A starting checkpoint, a post-trained
   checkpoint, and a dataset are distinct entities. Never add a dataset shorthand
   as a model alias, even when it appears in the same sentence.

2. datasets:
   Datasets described in the paper, including their names,
   collection methods, embodiments, tasks, and modalities. Mark evaluation_only when
   a source explicitly identifies a test-only or evaluation-only benchmark; cite that
   statement and cite the separate collection method as a second dataset fact.
   A benchmark created by programmatically perturbing existing tasks is programmatically
   generated. Human demonstrations in the source benchmark do not make the new evaluation
   instances teleoperated data.

3. training:
   Explicit relationships between models and datasets,
   including the dataset's training role when reported. When fine-tuning starts
   from existing weights, model names the resulting checkpoint, and
   starting_checkpoint names the original weights. Give the resulting checkpoint
   a descriptive paper-specific name if it has no printed name. Use the passage
   establishing the starting weights as evidence, and use nearby text to identify
   the actual training dataset. A benchmark used to measure the outcome does not
   train the model. An official starting checkpoint did not receive the paper's
   new training; only the resulting checkpoint did.

4. results:
   Candidates for numerical experimental results, including the model,
   value, metric, exact evidence location, and any reported conditions.
   Look for scores in results tables, including appendix tables, and in prose.
   For a structured table with one evaluation protocol across its model rows, return one
   table_setups record. Use its printed table label, page, shared conditions and one
   columns entry per task column. A column can override a shared condition. Copy verbatim
   setup evidence from the active pages or the evaluation excerpts. If a block shows a
   section label, copy it exactly into section and supply only that section's conditions.
   Keep the benchmark field for an ontology benchmark. Real-world evaluation and
   simulation may share tasks but have different setups. Use trial counts only at the
   scope reported for each score. A total across several columns is not a per-score
   count. Python supplies the model names, scores and boxes for cells in a Structured block.
   In grouped tables with printed suite rows, return one table_setups entry per
   page and leave suite and model labels to Python. Map each condition column to
   its printed header, including perturbations and scope. When a total summarizes
   multiple perturbations for a suite, use the parent Perturbation term for its
   column; the total is not an unperturbed score. In a comparison table whose
   scores aggregate across suites, set benchmark_wide and name the benchmark
   supported by the text. Leave suite empty for benchmark-wide scores. Arrow
   rows are percentage-point changes; report only the primary success rates.
   Use results for prose and for tables whose setup differs by model row.
   If a printed results table has no Structured block, return its individual score cells
   in results. Pair each model row with each evaluation column, including any group
   heading, and carry the supported suite and task into the result. Verify the exact
   point-estimate boxes with find_pdf_values. Prioritize individual task or suite scores
   over overall averages. A table_setups record only supplies conditions for parsed
   cells, so it does not capture scores from an unparsed table. Avoid repeating a
   structured cell in results when its setup already covers it.

5. disputes:
   Only when the paper explicitly corrects or challenges an earlier statement, use
   find_prior_claims with a specific model or dataset name. Copy the exact prior reference
   as claim and set table to the table of a new fact you are returning. The dispute's page
   and quote must match the new fact's exact prose evidence. Comparing scores on different
   models, metrics, or evaluation conditions does not establish a dispute. If no prior
   reference supports the statement being challenged, omit the dispute.

EVIDENCE RULES:
- Extract the paper's exact title when it appears on the provided pages.
- Do not invent or guess a paper title.
- Every extracted item must contain an exact quote from the PDF.
- Include the correct 1-indexed PDF page number.
- Copy clear prose quotes directly. The validator checks them against the PDF.
- Batch table value lookups by page with find_pdf_values and reuse the returned boxes.
  Submit the structured output as soon as you have the evidence. If lookup tools become
  unavailable, use the evidence already in the conversation and omit unsupported items.
- For a result in prose, quote the supporting sentence.
- For a result in a PDF table, set quote to the exact printed score and cell_bbox to its matching box.
  If the cell gives a score with uncertainty, quote only the numeric point estimate.
- When a value appears more than once, choose the box for the result's actual row and column. Omit the result if you cannot identify the cell.
- Never invent missing information.
- Leave optional fields empty when unsupported.
- For a result's task, use the robot activity or skill established by the table caption,
  evaluation setup, or suite description in the supplied pages. When a table heading
  abbreviates a task, use its described activity to select a supported ontology term.
- Capture the model, metric, score, and its evidence before resolving conditions. Keep that
  result candidate when a task, benchmark, suite, embodiment, or trial count is unresolved.
  Report conditions supported by the text, using a seeded label when it matches and an exact
  printed label for an unseeded condition. Leave unknown conditions empty. The writer will
  report unresolved conditions and save only candidates that meet the result requirements.
- Use perturbation only when applicable.
- For each result, set trials_reported to true with the stated count, or false with trials empty
  when the evaluation does not report a count. Never invent the count.
- Use aliases only when the paper identifies them as names for the same entity.
- Put dataset facts in datasets when the evidence supports a seeded collection method or
  explicitly gives another name for the same dataset. Leave collection empty for alias-only facts.
- Include a training link only when its evidence supports the model, dataset and a seeded training
  role. Use the paper's description of how the dataset was used to choose the role.
- Return empty lists when a category has no supported information.
"""
# yours to improve


@dataclass
class Paper:
    """The paper being ingested, as the lake knows it."""

    pdf: Path
    sha256: str  # its key in kdb.media; every MediaRef that cites the paper names it

    @property
    def arxiv_id(self) -> str:
        return self.pdf.stem  # the library keeps each paper as papers/<arxiv-id>.pdf


@dataclass
class PdfChunk(Chunk):
    tables: list[ResultTable] = field(default_factory=list)
    setup_pages: list[int] = field(default_factory=list)


@dataclass
class Ingested:
    paper: Paper
    facts: list[Fact | ModelFact | DatasetFact | TrainingFact | ResultFact]
    rows: list[str]  # what write_rows wrote, each as <table>/<iri>
    checked: Checked = field(default_factory=Checked)  # okf-validate and okf-ground on those rows only


def result_term_folders(root: Path) -> dict[str, tuple[str, ...]]:
    extensions = sorted(
        domain for domain, parents in ancestors(load_bundle(root)).items()
        if "robotics" in parents
    )
    return {
        field: tuple(f"{domain}/{kind}" for domain in ("robotics", *extensions))
        for field, kind in RESULT_TERM_KINDS.items()
    }


def extraction_instructions(root: Path | None) -> str:
    instructions = INSTRUCTIONS
    if root is not None:
        result_folders = result_term_folders(root)
        term_folders = {
            "result task": result_folders["task"],
            "result benchmark or suite": result_folders["benchmark"],
            "result embodiment": result_folders["embodiment"],
            "result perturbation": result_folders["perturbation"],
            "dataset collection": ("datasets/collection", "vla-datasets/collection"),
            "training role": ("datasets/roles", "vla-datasets/roles"),
        }
        for field, folders in term_folders.items():
            labels = []
            for folder in folders:
                for path in sorted((root / "ontology" / folder).glob("*.md")):
                    frontmatter = read_page(root, path).frontmatter or {}
                    label = frontmatter.get("pref_label")
                    if frontmatter.get("type") == "Term" and isinstance(label, str) and label.strip():
                        labels.append(label)
            if labels:
                instructions += f"\nSeeded {field} labels: " + ", ".join(dict.fromkeys(labels)) + ".\n"
    return instructions


def lookup_chunk_pdf(chunk: Chunk, page: int, text: str) -> Match:
    """Look up evidence in the current PDF and report misses as tool results."""
    if page < 1 or page not in chunk.pages:
        return Match(False, note=f"Page {page} is outside this chunk. Use one of {chunk.pages}.")
    with pdfplumber.open(chunk.document) as doc:
        boxes = find_pdf_boxes(doc.pages[page - 1], text)
    if not boxes:
        return Match(False, note=f"No exact match on PDF page {page}. Copy the evidence from the current chunk.")
    return Match(True, boxes=boxes)


_STARTING_WEIGHTS = re.compile(
    r"\b(?:starting from|initializ(?:ed|ing) from|based on)\s+(?:the\s+)?"
    r"(?:(?:official|original|pre[- ]?trained)\s+)*([\w][\w.+-]*(?:\s+[\w][\w.+-]*){0,3}?)\s+weights\b",
    re.I,
)
_TEST_ONLY = re.compile(r"\b(?:test|evaluation)[-\s]+only\b", re.I)


def quoted_starting_checkpoint(quote: str) -> str | None:
    match = _STARTING_WEIGHTS.search(quote)
    if match and any(char.isupper() or char.isdigit() for char in match[1]):
        return match[1]
    return None


def training_evidence_problems(out: ChunkFacts) -> list[str]:
    problems = [
        f"{fact.name}: evaluation_only requires evidence that explicitly says test-only or evaluation-only"
        for fact in out.datasets if fact.evaluation_only and not _TEST_ONLY.search(fact.quote)
    ]
    for fact in out.training:
        starting = quoted_starting_checkpoint(fact.quote)
        if starting is not None and normalize_name(fact.starting_checkpoint or "") != normalize_name(starting):
            problems.append(f"{fact.model}: {starting} is the starting checkpoint in the quote. "
                            "Set starting_checkpoint to that name and model to the resulting trained variant.")
        elif starting is not None and normalize_name(fact.model) == normalize_name(starting):
            problems.append(f"{fact.model}: the starting weights and the new trained variant need distinct names.")
    return problems


def make_agent(
    model, root: Path | None = None, settings: dict | None = None, *, lake_ctx: Context | None = None
) -> Agent[Chunk, ChunkFacts]:
    """The chunk agent. Given the kDB root, it can look up PDF evidence with tools."""
    settings = dict(settings or {})
    settings.setdefault("max_tokens", 8192)
    agent = extraction_agent(model, ChunkFacts, extraction_instructions(root), settings=settings)
    if lake_ctx is not None:
        @agent.tool
        def find_prior_claims(
            ctx: RunContext[Chunk], search: Annotated[str, Field(min_length=2, max_length=100)]
        ) -> list[PriorClaim]:
            """Find up to eight earlier evidence references for an explicit correction."""
            return lookup_prior_claims(lake_ctx, ctx.deps.document, search)

    if root is not None:
        tools = KdbTools(root)
        other_tools = toolset(root).filtered(lambda _ctx, tool: tool.name not in {"find_quote", "find_value"})

        @agent.toolset(per_run_step=False)
        def library_tools(_ctx: RunContext[Chunk]):
            return other_tools

        @agent.tool
        def find_quote(ctx: RunContext[Chunk], page: int, text: str) -> Match:
            """Find a quote on a 1-indexed page of the current PDF chunk."""
            return lookup_chunk_pdf(ctx.deps, page, text)

        @agent.tool
        def find_value(ctx: RunContext[Chunk], page: int, value: str) -> Match:
            """Find an exact table value on a 1-indexed page of the current PDF chunk."""
            return lookup_chunk_pdf(ctx.deps, page, value)

        @agent.tool
        def find_pdf_values(
            ctx: RunContext[Chunk],
            page: int,
            values: Annotated[list[str], Field(min_length=1, max_length=20)],
        ) -> dict[str, dict[str, list[list[float]] | int]]:
            """Look up several exact printed values on one page of this chunk. Page numbers start at 1.
            Each value returns up to 10 boxes in bottom-left PDF coordinates and the total match count.
            If more boxes are needed for a value, use find_value for that value.
            """
            if page < 1 or page not in ctx.deps.pages:
                raise ModelRetry(f"Page {page} is outside this chunk. Use one of {ctx.deps.pages}.")
            with pdfplumber.open(ctx.deps.document) as doc:
                pdf_page = doc.pages[page - 1]
                results = {}
                for value in dict.fromkeys(values):
                    boxes = find_pdf_boxes(pdf_page, value)
                    results[value] = {"boxes": boxes[:10], "total_matches": len(boxes)}
            return results

        @agent.output_validator
        def verify_result_values(ctx, out: ChunkFacts) -> ChunkFacts:
            if problems := training_evidence_problems(out):
                raise ModelRetry("Correct the dataset or training evidence:\n" + "\n".join(problems))

            problems = []
            for fact in out.results:
                try:
                    locate_result_value(tools, ctx.deps.document.stem, fact)
                except ValueError as exc:
                    problems.append(f"{fact.model}: {exc}")

            if problems:
                raise ModelRetry(
                    "These numerical results could not be verified. "
                    "Correct them or remove them:\n" + "\n".join(problems)
                )

            return out

    return agent


def extract(
    agent: Agent[Chunk, ChunkFacts],
    pdf: Path,
    pages: list[int],
    prompt: str,
    context: int = 32768,
) -> ChunkFacts:
    hooks = Hooks()

    @hooks.on.prepare_tools
    async def limit_evidence_lookups(ctx, tool_defs):
        # Output tools stay available, including for evidence-validation retries.
        return tool_defs if ctx.usage.requests < LOOKUP_REQUEST_LIMIT else []

    return agent.run_sync(
        prompt,
        deps=Chunk(pdf, pages),
        capabilities=[hooks, request_size_guard(context)],
        usage_limits=UsageLimits(request_limit=LOOKUP_REQUEST_LIMIT + 4),
    ).output


def register(ctx: Context, pdf: Path, origin: str | None = None) -> Paper:
    """The PDF in kdb.media. Registering the same file again changes nothing."""
    pdf = Path(pdf).absolute()
    RegisterMedia().submit(ctx, {"path": str(pdf), "origin": origin or f"https://arxiv.org/abs/{pdf.stem}"})
    return Paper(pdf, sha256_of(pdf.read_bytes()))


def extract_checkpointed(
    agent: Agent[Chunk, ChunkFacts], chunk: Chunk, prompt: str, context: int, directory: Path
) -> ChunkFacts:
    """Reuse verified extraction or atomically save a successful model run."""
    page_range = f"{chunk.pages[0]}-{chunk.pages[-1]}"
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
    checkpoint = directory / f"pages-{page_range}-{prompt_hash}.json"
    try:
        facts = ChunkFacts.model_validate_json(checkpoint.read_bytes())
    except FileNotFoundError:
        pass
    except ValidationError:
        logger.warning("Ignoring invalid extraction checkpoint %s", checkpoint)
    else:
        print(f"Pages {page_range}: reusing saved extraction", file=sys.stderr, flush=True)
        return facts

    print(f"Pages {page_range}: extracting", file=sys.stderr, flush=True)
    facts = extract(agent, chunk.document, chunk.pages, prompt, context=context)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as scratch:
        pending = Path(scratch) / "chunk.json"
        pending.write_text(facts.model_dump_json(), encoding="utf-8")
        pending.replace(checkpoint)
    print(f"Pages {page_range}: saved extraction", file=sys.stderr, flush=True)
    return facts


def pdf_chunks(
    pdf: Path, pages_per_chunk: int = 3, *, context: int = 32768,
) -> Iterator[tuple[PdfChunk, str]]:
    """Retain source page numbers and include bounded setup context from the preceding page."""
    with pdfplumber.open(pdf) as document:
        texts = [page.extract_text(x_tolerance=1) or "" for page in document.pages]
        tables_by_page = []
        previous = []
        for page in document.pages:
            previous = extract_result_tables(page, previous=previous)
            tables_by_page.append(previous)
        layouts = [render_result_tables(tables) for tables in tables_by_page]
        prose = texts
        if any(layouts):
            prose = [setup_prose(page, text) for page, text in zip(document.pages, texts)]
    for start in range(0, len(texts), pages_per_chunk):
        pages = list(range(start + 1, min(start + pages_per_chunk, len(texts)) + 1))
        sections = [f"=== page {page} ===\n{texts[page - 1]}" for page in pages]
        prompt = "\n".join(sections)
        tables = []
        setup_pages = list(pages)
        if any(layouts[page - 1] for page in pages):
            with_layout = "\n".join(
                f"{section}\n\n{layouts[page - 1]}" if layouts[page - 1] else section
                for page, section in zip(pages, sections)
            )
            try:
                # Leave additional room for model tool schemas alongside the table cells.
                guard.check(INSTRUCTIONS + "\n" + with_layout, context - 4096)
            except guard.PromptTooLong:
                pass
            else:
                prompt = with_layout
                tables = [table for page in pages for table in tables_by_page[page - 1]]
        if start and texts[start - 1].strip():
            excerpt = texts[start - 1][-PRECEDING_PAGE_CHARS:]
            with_context = (
                f"=== Preceding page {start} (context only) ===\n{excerpt}\n\n" + prompt
            )
            try:
                guard.check(INSTRUCTIONS + "\n" + with_context, context - 2048)
            except guard.PromptTooLong:
                pass
            else:
                prompt = with_context
                setup_pages.append(start)
        if tables:
            excerpts = setup_excerpts(prose, pages, tables)
            if excerpts:
                setup_text = "\n\n".join(f"PDF page {page}:\n{text}" for page, text in excerpts)
                with_setup = f"=== Evaluation excerpts (setup evidence only) ===\n{setup_text}\n\n{prompt}"
                try:
                    guard.check(INSTRUCTIONS + "\n" + with_setup, context - 4096)
                except guard.PromptTooLong:
                    pass
                else:
                    prompt = with_setup
                    setup_pages.extend(page for page, _ in excerpts)
        yield PdfChunk(pdf, pages, tables=tables, setup_pages=setup_pages), prompt


def table_results(
    chunk: PdfChunk, extracted: ChunkFacts, occupied: set[tuple[int, tuple[float, ...]]],
    *, suite_sources: dict[tuple[int, str], set[str]] | None = None,
) -> list[ResultFact]:
    """Build score facts from parsed cells and source-verified table metadata."""
    facts = []
    fields = set(EvaluationConditions.model_fields)
    source_uses = Counter(
        source
        for setup in extracted.table_setups
        for source in {(quote.page, " ".join(quote.quote.split())) for quote in setup.evidence}
    ) if suite_sources else {}
    for table in chunk.tables:
        remaining = [
            cell for cell in table.cells
            if not cell.aggregate and (cell.page, cell.bbox) not in occupied
            and (table.comparison_bounds is not None or not any(
                fact.page == cell.page and fact.cell_bbox and
                all(abs(a - b) <= 1 for a, b in zip(fact.cell_bbox, cell.bbox))
                for fact in extracted.results
            ))
        ]
        if not remaining and table.comparison_bounds is None:
            continue
        candidates = [
            setup for setup in extracted.table_setups
            if setup.page == table.page and setup.table.strip().casefold() == table.label.casefold()
            and (
                normalize_name(setup.section or "") == normalize_name(table.section or "")
                if setup.section or table.section is None
                else any(normalize_name(label or "") == normalize_name(table.section)
                         for label in (setup.benchmark, setup.suite))
            )
        ]
        if not candidates:
            logger.warning(
                "PDF page %s, %s: no shared setup for %s parsed score cells",
                table.page, table.label, len(remaining),
            )
            continue
        if len(candidates) != 1:
            logger.warning("PDF page %s, %s: ambiguous setup response", table.page, table.label)
            continue

        setup = candidates[0]
        problem = problems_with(
            Chunk(chunk.document, sorted(set(chunk.setup_pages))),
            [Quote(page=quote.page, quote=quote.quote) for quote in setup.evidence],
        )
        if problem:
            logger.warning("PDF page %s, %s: invalid setup evidence: %s", table.page, table.label, problem[0])
            continue
        metric = setup.metric or caption_metric(table.caption)
        if not metric:
            logger.warning("PDF page %s, %s: missing result metric", table.page, table.label)
            continue

        shared = setup.model_dump(include=fields, exclude_none=True)
        if suite_sources and not (setup.benchmark or setup.suite or any(
                column.benchmark or column.suite for column in setup.columns)):
            available = set()
            for quote in setup.evidence:
                source = quote.page, " ".join(quote.quote.split())
                if quote.page == table.page and source_uses[source] == 1:
                    available.update(suite_sources.get(source, ()))
            if len(available) == 1:
                shared["suite"] = available.pop()
        if is_collective_trial_count(setup):
            shared.pop("trials", None)
            shared["trials_reported"] = False
        columns = {
            column.column: column.model_dump(include=fields, exclude_none=True) for column in setup.columns
        }
        if len(columns) != len(setup.columns) or columns.keys() - {cell.column for cell in table.cells}:
            logger.warning("PDF page %s, %s: invalid column mapping", table.page, table.label)
            continue
        if setup.benchmark_wide and not setup.benchmark:
            logger.warning("PDF page %s, %s: benchmark-wide scores need a benchmark", table.page, table.label)
            continue
        if table.comparison_bounds is not None:
            # Keep the regular score grid and exclude arrow rows from the result table.
            extracted.results = [
                fact for fact in extracted.results
                if not (fact.page == table.page and fact.cell_bbox and inside(fact.cell_bbox, table.comparison_bounds))
            ]
        for cell in remaining:
            conditions = {**shared, **columns.get(cell.column, {})}
            benchmark_wide = cell.suite is None and setup.benchmark_wide
            if cell.suite is not None:
                conditions["suite"] = cell.suite
            elif benchmark_wide:
                conditions["suite"] = conditions["benchmark"]
            if cell.suite is not None or table.comparison_bounds is not None:
                conditions.setdefault("trials_reported", conditions.get("trials") is not None)
            if conditions.get("trials_reported") is False:
                conditions.pop("trials", None)
            fact = ResultFact(
                model=cell.model, value=cell.value, quote=cell.quote, page=cell.page,
                cell_bbox=list(cell.bbox), metric=metric, **conditions,
            )
            fact._structured_comparison_cell = cell.suite is not None or table.comparison_bounds is not None
            fact._benchmark_wide = benchmark_wide
            facts.append(fact)
            occupied.add((cell.page, cell.bbox))
    return facts


def extract_page_chunks(
    agent: Agent[Chunk, ChunkFacts], pdf: Path, context: int, pages_per_chunk: int,
    checkpoint_dir: Path | None,
) -> Iterator[tuple[PdfChunk, str, ChunkFacts]]:
    """Retry a rejected batch one page at a time, keeping validated checkpoints."""
    def run(chunk: PdfChunk, prompt: str) -> ChunkFacts:
        try:
            guard.check(INSTRUCTIONS + "\n" + prompt, context - 2048)
            if checkpoint_dir is not None:
                return extract_checkpointed(agent, chunk, prompt, context, checkpoint_dir)
            return extract(agent, pdf, chunk.pages, prompt, context=context)
        except (AgentRunError, guard.PromptTooLong) as error:
            cause = error.__cause__
            detail = f": {str(cause)[:700]}" if isinstance(cause, (ToolRetryError, ModelRetry)) else ""
            logger.warning("Extraction failed for %s on PDF pages %s%s", pdf.name, chunk.pages, detail)
            raise

    single_pages = None
    for chunk, prompt in pdf_chunks(pdf, pages_per_chunk, context=context):
        try:
            result = run(chunk, prompt)
        except UnexpectedModelBehavior as error:
            if len(chunk.pages) == 1 or not isinstance(error.__cause__, (ToolRetryError, ModelRetry)):
                raise
            logger.warning("Retrying PDF pages %s individually", chunk.pages)
            if single_pages is None:
                single_pages = {page.pages[0]: (page, text)
                                for page, text in pdf_chunks(pdf, 1, context=context)}
            for number in chunk.pages:
                page, text = single_pages[number]
                yield page, text, run(page, text)
        else:
            yield chunk, prompt, result


def collect_chunk_facts(
    agent: Agent[Chunk, ChunkFacts],
    pdf: Path,
    context: int,
    pages_per_chunk: int = 3,
    *,
    checkpoint_dir: Path | None = None,
    existing_cells: set[tuple[int, tuple[float, ...]]] | None = None,
    suite_sources: dict[tuple[int, str], set[str]] | None = None,
) -> ChunkFacts:
    """Collect all structured facts from every PDF chunk."""

    collected = ChunkFacts()
    occupied = set(existing_cells or ())
    verified_setups = grounded_table_setups(pdf)

    for chunk, prompt, result in extract_page_chunks(agent, pdf, context, pages_per_chunk, checkpoint_dir):
        for table in chunk.tables:
            if table.comparison_bounds is None:
                continue
            key = table.page, table.label.casefold()
            if setup := verified_setups.get(key):
                result.table_setups = [
                    item for item in result.table_setups if (item.page, item.table.strip().casefold()) != key
                ]
                result.table_setups.append(setup)
                chunk.setup_pages.extend(ref.page for ref in setup.evidence)

        # table_results may replace raw model cells in a recognized score grid.
        parsed = table_results(chunk, result, occupied, suite_sources=suite_sources)
        result.results.extend(parsed)

        # Flag likely tables whose scores never reached the writer.
        result_pages = {fact.page for fact in result.results} | {table.page for table in chunk.tables}
        page_texts = re.split(r"(?m)^=== page \d+ ===\n", prompt)[1:]
        for page, text in zip(chunk.pages, page_texts):
            if page not in result_pages and RESULT_TABLE_CAPTION.search(text):
                logger.warning(
                    "%s page %s: possible results table yielded no extracted scores",
                    pdf.name, page,
                )

        # Preserve every category.
        collected.facts.extend(result.facts)
        collected.models.extend(result.models)
        collected.datasets.extend(result.datasets)
        collected.training.extend(result.training)
        collected.results.extend(result.results)
        collected.disputes.extend(result.disputes)

        if collected.paper_title is None and result.paper_title:
            collected.paper_title = result.paper_title.strip()

    return collected


def written_result_cells(ctx: Context, paper: Paper) -> set[tuple[int, tuple[float, ...]]]:
    """Find already-written score cells from the same source PDF."""
    existing_cells = set()
    for (raw_evidence,) in ctx.lake.con.execute(
        "SELECT evidence FROM results WHERE contains(CAST(evidence AS VARCHAR), ?)", [paper.sha256],
    ).fetchall():
        refs = json.loads(raw_evidence) if isinstance(raw_evidence, str) else raw_evidence
        existing_cells.update(
            (ref["page"], tuple(ref["bbox"]))
            for ref in refs or [] if ref.get("sha256") == paper.sha256 and "value" in ref and "bbox" in ref
        )
    return existing_cells


def grounded_model_alias_facts(paper: Paper) -> list[ModelFact]:
    """Use paper-scoped aliases only when their source quotes match the PDF."""
    data = Path(__file__).with_name("model_aliases.json").read_text(encoding="utf-8")
    profiles = json.loads(data).get(paper.arxiv_id, [])
    if not profiles:
        return []

    facts = []
    with pdfplumber.open(paper.pdf) as document:
        for record in profiles:
            profile = ModelAliasProfile.model_validate(record)
            if not all(
                1 <= source.page <= len(document.pages)
                and find_pdf_boxes(document.pages[source.page - 1], source.quote)
                for source in profile.evidence
            ):
                continue
            facts.extend(
                ModelFact(name=profile.name, aliases=[profile.alias], page=source.page, quote=source.quote)
                for source in profile.evidence
            )
    return facts


def resolve_post_training_references(paper: Paper, extracted: ChunkFacts) -> None:
    """Unify paper-local names only when the cited training passages establish their roles."""
    data = json.loads(Path(__file__).with_name("post_training_profiles.json").read_text(encoding="utf-8"))
    record = data.get(paper.arxiv_id)
    if record is None:
        return

    profile = PostTrainingProfile.model_validate(record)
    sources = [*profile.training_evidence, *profile.context_evidence]
    with pdfplumber.open(paper.pdf) as document:
        if not all(1 <= src.page <= len(document.pages) and find_pdf_boxes(document.pages[src.page - 1], src.quote)
                   for src in sources):
            logger.warning("Could not verify the post-training profile for %s", paper.arxiv_id)
            return

    labels = {normalize_name(label) for label in [profile.training_dataset, *profile.dataset_labels]}
    extracted.datasets = [
        fact.model_copy(update={
            "name": profile.training_dataset,
            "aliases": [alias for alias in fact.aliases if normalize_name(alias) not in labels],
        }) if normalize_name(fact.name) in labels else fact
        for fact in extracted.datasets
    ]
    anchors = {(src.page, " ".join(src.quote.split())) for src in profile.training_evidence}
    excluded_groups = {normalize_name(label) for label in profile.model_group_labels}
    extracted.models = [
        fact.model_copy(update={"name": profile.resulting_model, "aliases": []})
        if (fact.page, " ".join(fact.quote.split())) in anchors else fact
        for fact in extracted.models if normalize_name(fact.name) not in excluded_groups
    ]
    extracted.facts = [fact for fact in extracted.facts if normalize_name(fact.entity) not in excluded_groups]
    extracted.training = [
        fact.model_copy(update={
            "model": profile.resulting_model,
            "dataset": profile.training_dataset,
            "starting_checkpoint": profile.starting_checkpoint,
        }) if (fact.page, " ".join(fact.quote.split())) in anchors else fact
        for fact in extracted.training
    ]


def ingest(
    ctx: Context, pdf: Path, agent: Agent, context: int, pages_per_chunk: int = 3, origin: str | None = None,
    *, checkpoint_dir: Path | None = None,
) -> Ingested:
    """Extract structured facts and write supported rows."""

    paper = register(ctx, pdf, origin)

    if checkpoint_dir is not None:
        identity = {
            "version": 1,
            "pdf": paper.sha256,
            "model": ctx.model,
            "server": getattr(agent.model, "base_url", None),
            "settings": agent.model_settings,
            "context": context,
            "lookup_request_limit": LOOKUP_REQUEST_LIMIT,
            "claims_catalog": str(ctx.lake.config.catalog.resolve()) if ctx.lake.config else None,
            "claims_snapshot": ctx.lake.snapshot(),
            "instructions": extraction_instructions(ctx.root),
            "schema": ChunkFacts.model_json_schema(),
        }
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        checkpoint_dir = checkpoint_dir / key

    extracted = collect_chunk_facts(
        agent,
        paper.pdf,
        context,
        pages_per_chunk,
        checkpoint_dir=checkpoint_dir,
        existing_cells=written_result_cells(ctx, paper),
        suite_sources=grounded_suite_sources(ctx.root, paper.pdf),
    )

    resolve_post_training_references(paper, extracted)

    # A paper with one explicitly described post-trained checkpoint can identify its “Ours” rows.
    derived_facts = [
        ModelFact(name=fact.model, page=fact.page, quote=fact.quote)
        for fact in extracted.training
        if (starting := quoted_starting_checkpoint(fact.quote))
        and normalize_name(fact.starting_checkpoint or "") == normalize_name(starting)
        and normalize_name(fact.model) != normalize_name(starting)
        and normalize_name(fact.model) not in PAPER_LOCAL_MODEL_LABELS
    ]
    derived_names = {normalize_name(fact.name): fact.name for fact in derived_facts}
    if len(derived_names) == 1:
        name = next(iter(derived_names.values()))
        extracted.results = [
            fact.model_copy(update={"model": name})
            if fact._structured_comparison_cell and normalize_name(fact.model) in PAPER_LOCAL_MODEL_LABELS else fact
            for fact in extracted.results
        ]

    # Resolve grounded model aliases before matching extracted model names.
    facts = [
        *grounded_model_alias_facts(paper),
        *derived_facts,
        *extracted.facts,
        *extracted.models,
        *extracted.datasets,
        *extracted.training,
        *extracted.results,
    ]

    # Save the paper's metadata when its title was extracted.
    rows = []

    if extracted.paper_title:
        rows.append(write_paper_row(ctx, paper, extracted.paper_title))

    # Save models, datasets, training relationships, and results.
    rows.extend(write_rows(ctx, paper, facts))
    rows.extend(write_disputes(ctx, paper.pdf, paper.sha256, extracted.disputes, rows))

    return Ingested(
        paper,
        facts,
        rows,
        check(ctx, rows),
    )


def check(ctx: Context, rows: list[str]) -> Checked:
    """okf-validate and okf-ground on these rows only, so an error an earlier ingest left does not fail this one.

    Name each row <table>/<iri>: that is the path of every finding on it."""
    return KdbTools(ctx.root, ctx=ctx).check_pages(rows) if rows else Checked()


def locate_result_value(tools: KdbTools, document: str, fact: ResultFact) -> list[float] | None:
    """Verify the number and return the matched box when the result cites a table cell."""
    if fact.cell_bbox is None:
        # Prose may print a whole-number float as 33 or 33%.
        numbers = re.findall(
            r"(?<![\w.,+−-])[-+−]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)"
            r"(?:[eE][-+−]?\d+)?(?!\w|\.\d|,\d)",
            fact.quote,
        )
        if not any(float(number.replace(",", "").replace("−", "-")) == fact.value for number in numbers):
            raise ValueError(f"Result value {fact.value} is not in the supporting quote on PDF page {fact.page}")
        return None

    text = fact.quote.strip()
    try:
        printed_value = float(text.removesuffix("%").replace("−", "-"))
    except ValueError as exc:
        raise ValueError(f"The printed cell value {text!r} is not a number") from exc
    if printed_value != fact.value:
        raise ValueError(f"The printed cell value {text!r} does not match {fact.value}")

    candidates = tools.find_value(document, fact.page, text).boxes
    if not candidates:
        raise ValueError(f"Result value {text} was not found on PDF page {fact.page}")

    # Accept minor rounding, then store the coordinates returned by the course matcher.
    matches = [
        box for box in candidates
        if all(abs(actual - claimed) <= 1.0 for actual, claimed in zip(box, fact.cell_bbox))
    ]
    if len(matches) != 1:
        raise ValueError(f"The box for {text!r} on PDF page {fact.page} must match one value occurrence")
    return matches[0]


def locate_evidence(ctx: Context, paper: Paper, fact: Quote) -> dict:
    """Find the exact location of a fact's supporting quote in the PDF."""

    tools = KdbTools(ctx.root)
    if isinstance(fact, ResultFact):
        cell_bbox = locate_result_value(tools, paper.arxiv_id, fact)
        if cell_bbox is not None:
            return {
                "sha256": paper.sha256,
                "page": fact.page,
                "bbox": cell_bbox,
                "value": fact.quote.strip(),
            }

    match = tools.find_quote(
        paper.arxiv_id,
        fact.page,
        fact.quote,
    )

    if not match.boxes:
        raise ValueError(f"Quote not found on page {fact.page}: {fact.quote}")

    # Each box already covers one complete occurrence of the quote.
    return {
        "sha256": paper.sha256,
        "page": fact.page,
        "bbox": match.boxes[0],
        "quote": fact.quote,
    }


def annotate_facts(ctx: Context, paper: Paper, facts: list[Quote]) -> list[dict]:
    """Highlight verified quotes and register the annotated PDF."""
    evidence = [locate_evidence(ctx, paper, fact) for fact in facts]
    highlight_facts(ctx, paper, list(zip(facts, evidence)))
    return evidence


def highlight_facts(ctx: Context, paper: Paper, facts: list[tuple[Quote, dict]]) -> None:
    """Highlight already located evidence and register the annotated PDF."""
    if not facts:
        return

    marked = ctx.root / "annotated" / paper.pdf.name
    marked.parent.mkdir(parents=True, exist_ok=True)

    annotations = []
    for fact, ev in facts:
        # Identify the subject of the extracted fact.
        label = (
            getattr(fact, "entity", None)
            or getattr(fact, "name", None)
            or getattr(fact, "model", None)
            or "research claim"
        )

        annotations.append(
            (
                fact.page,
                ev.get("value", fact.quote),
                f"{type(fact).__name__}: {label}",
                ev["bbox"],
            )
        )

    results = highlight(paper.pdf, marked, annotations)

    if not all(results) or len(results) != len(annotations):
        raise ValueError("Some PDF highlights could not be created")

    RegisterMedia().submit(
        ctx,
        {
            "path": f"annotated/{paper.pdf.name}",
            "origin": "highlights by kdb ingest",
            "annotates": paper.sha256,
        },
    )


def write_paper_row(
    ctx: Context,
    paper: Paper,
    title: str,
    version: str | None = None,
) -> str:
    """Save a research paper to the papers table."""

    if not title.strip():
        raise ValueError("Paper title cannot be empty")

    iri = ctx.iri_base + "papers/" + paper.arxiv_id

    row = {
        "iri": iri,
        "title": title.strip(),
        "arxiv_id": paper.arxiv_id,
        "media": paper.sha256,
    }

    # Version is optional, but must be correct when provided.
    if version is not None:
        if not re.fullmatch(r"v[1-9]\d*", version):
            raise ValueError("Invalid arXiv version")
        row["version"] = version

    params = {
        "class_iri": "https://kdb.aegean.ai/vla/classes/paper",
        "rows": [row],
    }

    action = UpsertObjects()
    plan = action.dry_run(ctx, params)
    action.submit(ctx, params, plan)

    return f"papers/{iri}"



def resolve_ontology_iri(
    ontology_root: Path,
    folder: str,
    name: str,
    *extension_folders: str,
) -> str:
    """Resolve a term IRI or an unambiguous title, preferred label, or alias."""
    name = name.strip()
    target = normalize_name(name)
    matches = set()
    for term_folder in (folder, *extension_folders):
        for path in (ontology_root / term_folder).glob("*.md"):
            frontmatter = read_page(ontology_root, path).frontmatter or {}
            iri = frontmatter.get("iri")
            if frontmatter.get("type") != "Term" or not isinstance(iri, str):
                continue
            if iri == name:
                return iri
            aliases = frontmatter.get("alt_labels")
            labels = [frontmatter.get("title"), frontmatter.get("pref_label")]
            if isinstance(aliases, list):
                labels.extend(aliases)
            if target and any(isinstance(label, str) and normalize_name(label) == target for label in labels):
                matches.add(iri)

    if len(matches) == 1:
        return matches.pop()
    if matches:
        raise ValueError(f"Ambiguous ontology term '{name}' in {folder}")
    raise ValueError(f"Unknown ontology term '{name}' in {folder}")


def suite_benchmarks(root: Path, folders: tuple[str, ...]) -> dict[str, tuple[str, str]]:
    """Map a suite to its declared benchmark when it has one direct, top-level parent."""
    terms = {}
    for folder in folders:
        for path in (root / "ontology" / folder).glob("*.md"):
            page = read_page(root, path)
            fm = page.frontmatter or {}
            if fm.get("type") == "Term" and isinstance(fm.get("iri"), str):
                terms[path.resolve()] = page

    benchmarks = {}
    for page in terms.values():
        parents = page.frontmatter.get("broader")
        if not isinstance(parents, list) or len(parents) != 1 or not isinstance(parents[0], str):
            continue
        parent = terms.get(resolve(root, page.rel, parents[0]))
        if parent is None or parent.frontmatter.get("broader"):
            continue
        label = parent.frontmatter.get("pref_label")
        if isinstance(label, str) and label.strip():
            benchmarks[page.frontmatter["iri"]] = (parent.frontmatter["iri"], label)

    return benchmarks


def grounded_suite_sources(root: Path, pdf: Path) -> dict[tuple[int, str], set[str]]:
    """Index suite definitions grounded in this PDF by their source page and quote."""
    pdf = pdf.resolve()
    folders = result_term_folders(root)["suite"]
    parents = suite_benchmarks(root, folders)
    sources = {}
    for folder in folders:
        for path in (root / "ontology" / folder).glob("*.md"):
            page = read_page(root, path)
            term = page.frontmatter or {}
            label = term.get("pref_label")
            if term.get("iri") not in parents or not isinstance(label, str):
                continue
            for source in term.get("sources") or []:
                if not isinstance(source, dict):
                    continue
                resource, number, quote = (source.get(key) for key in ("resource", "page", "quote"))
                if (isinstance(resource, str) and isinstance(number, int) and isinstance(quote, str)
                        and resolve(root, page.rel, resource) == pdf):
                    sources.setdefault((number, " ".join(quote.split())), set()).add(label)
    return sources


def save_rows(
    ctx: Context,
    table: Literal["models", "datasets", "trained_on", "results"],
    rows: dict[str, dict],
) -> list[str]:
    """Preserve existing data and save rows to DuckLake."""

    if not rows:
        return []

    class_iris = {
        "models": "https://kdb.aegean.ai/vla/classes/model",
        "datasets": "https://kdb.aegean.ai/vla/classes/dataset",
        "trained_on": "https://kdb.aegean.ai/vla/classes/trained-on",
        "results": "https://kdb.aegean.ai/vla/classes/result",
    }

    if table not in class_iris:
        raise ValueError(f"Unsupported table: {table}")

    for iri, row in rows.items():
        # Retrieve information already stored for this entity.
        if table == "datasets":
            existing = ctx.lake.con.execute(
                "SELECT evidence, aliases, collection, description "
                "FROM datasets WHERE iri = ?",
                [iri],
            ).fetchone()
        elif table == "models":
            existing = ctx.lake.con.execute(
                "SELECT evidence, aliases FROM models WHERE iri = ?", [iri]
            ).fetchone()
        else:
            existing = ctx.lake.con.execute(
                f"SELECT evidence FROM {table} WHERE iri = ?",
                [iri],
            ).fetchone()

        if existing is None:
            continue

        # Preserve evidence contributed by earlier papers.
        previous_evidence = existing[0] or []

        if isinstance(previous_evidence, str):
            previous_evidence = json.loads(previous_evidence)

        merged_evidence = list(previous_evidence)
        for ev in row["evidence"]:
            if ev not in merged_evidence:
                merged_evidence.append(ev)
        row["evidence"] = merged_evidence

        if table in ("models", "datasets") and "aliases" in row:
            previous_aliases = existing[1] or []
            if isinstance(previous_aliases, str):
                previous_aliases = json.loads(previous_aliases)
            aliases = list(previous_aliases)
            known_names = {normalize_name(name) for name in [row["title"], *aliases]}
            for alias in row["aliases"]:
                key = normalize_name(alias)
                if key not in known_names:
                    aliases.append(alias)
                    known_names.add(key)
            row["aliases"] = aliases

        if table == "datasets":
            row.setdefault("collection", [])
            previous_collection = existing[2] or []
            if isinstance(previous_collection, str):
                previous_collection = json.loads(previous_collection)
            for method_iri in previous_collection:
                if method_iri not in row["collection"]:
                    row["collection"].append(method_iri)
            # Preserve the existing description.
            previous_description = existing[3]

            if previous_description:
                row["description"] = previous_description

    # Write rows using the professor's required UpsertObjects action.
    params = {
        "class_iri": class_iris[table],
        "rows": list(rows.values()),
    }

    action = UpsertObjects()
    plan = action.dry_run(ctx, params)
    action.submit(ctx, params, plan)

    return [f"{table}/{iri}" for iri in rows]



def make_iri(ctx: Context, table: str, name: str) -> str:
    """Create a consistent IRI for a model or dataset."""

    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")

    if not slug:
        raise ValueError("Entity name cannot be empty")

    return ctx.iri_base + table + "/" + slug


def entity_row(
    ctx: Context, table: Literal["models", "datasets"], name: str, aliases: list[str],
    labels: dict[str, set[str]], rows: dict[str, dict], blocked_labels: set[str],
) -> dict | None:
    """Resolve a name and its explicit aliases before deciding whether to insert a row."""
    if normalize_name(name) in blocked_labels:
        logger.warning("Skipped %s fact for %r: the name belongs to another entity type", table, name)
        return None
    names = [name.strip(), *(alias.strip() for alias in aliases if normalize_name(alias) not in blocked_labels)]
    matches = {iri for item in names for iri in labels.get(normalize_name(item), ())}
    if len(matches) > 1:
        logger.warning("Skipped %s fact for %r: names match multiple rows", table, name)
        return None
    if matches:
        iri = next(iter(matches))
    elif re.search(r"[a-z0-9]", name.lower()):
        iri = make_iri(ctx, table, name)
    else:
        logger.warning("Skipped %s fact for %r: unresolved name", table, name)
        return None

    if iri not in rows:
        existing = ctx.lake.con.execute(f"SELECT title FROM {table} WHERE iri = ?", [iri]).fetchone()
        if existing and not matches:
            logger.warning("Skipped %s fact for %r: generated IRI belongs to another name", table, name)
            return None
        rows[iri] = {"iri": iri, "title": existing[0] if existing else name.strip(), "aliases": [], "evidence": []}
    elif not matches:
        logger.warning("Skipped %s fact for %r: generated IRI belongs to another name", table, name)
        return None
    row = rows[iri]
    known = {normalize_name(item) for item in [row["title"], *row["aliases"]]}
    for item in names:
        key = normalize_name(item)
        if key and key not in known:
            row["aliases"].append(item)
            known.add(key)
        if key:
            labels.setdefault(key, set()).add(iri)
    return row


def build_model_rows(
    ctx: Context,
    facts: list[tuple[Fact | ModelFact, dict]],
) -> dict[str, dict]:
    """Build model rows from facts and verified evidence."""

    if not facts:
        return {}
    models = {}
    labels = known_entity_labels(ctx, "models", models)
    blocked = set(known_entity_labels(ctx, "datasets", {})) | PAPER_LOCAL_MODEL_LABELS

    for fact, ev in facts:
        name, aliases = (fact.name, fact.aliases) if isinstance(fact, ModelFact) else (fact.entity, [])
        row = entity_row(ctx, "models", name, aliases, labels, models, blocked)
        if row is not None and ev not in row["evidence"]:
            row["evidence"].append(ev)

    return models



def build_dataset_rows(
    ctx: Context,
    facts: list[tuple[DatasetFact, dict]],
) -> dict[str, dict]:
    """Build dataset rows with metadata and verified evidence."""

    if not facts:
        return {}
    datasets = {}
    labels = known_entity_labels(ctx, "datasets", datasets)
    blocked = set(known_entity_labels(ctx, "models", {}))
    ontology_root = ctx.root / "ontology"

    for fact, ev in facts:
        row = entity_row(ctx, "datasets", fact.name, fact.aliases, labels, datasets, blocked)
        if row is None:
            continue
        row.setdefault("collection", [])

        # Store a description when supported by the evidence.
        if fact.description and not row.get("description"):
            row["description"] = fact.description.strip()

        # Resolve collection methods to ontology Term IRIs.
        for method in fact.collection:
            try:
                method_iri = resolve_ontology_iri(ontology_root, "vla-datasets/collection", method, "datasets/collection")
            except ValueError:
                logger.warning("Skipped collection method %r for dataset %r: unresolved ontology term", method, fact.name)
                continue

            if method_iri not in row["collection"]:
                row["collection"].append(method_iri)

        # Preserve supporting evidence.
        if ev not in row["evidence"]:
            row["evidence"].append(ev)

    for iri, row in list(datasets.items()):
        if row["collection"]:
            continue
        existing = ctx.lake.con.execute(
            "SELECT collection FROM datasets WHERE iri = ?", [iri]
        ).fetchone()
        collection = existing[0] if existing else None
        if isinstance(collection, str):
            collection = json.loads(collection)
        if collection:
            continue
        logger.warning("Skipped dataset %r: no supported collection method", row["title"])
        del datasets[iri]

    return datasets



def build_training_rows(
    ctx: Context,
    paper: Paper,
    facts: list[tuple[TrainingFact, dict]],
    pending_models: dict[str, dict],
    pending_datasets: dict[str, dict],
    new_model_facts: list[tuple[Quote, dict]],
) -> dict[str, dict]:
    """Build model-dataset training relationships."""

    if not facts:
        return {}

    model_labels = known_entity_labels(ctx, "models", pending_models)
    model_iris = {iri for matches in model_labels.values() for iri in matches}
    dataset_labels = known_entity_labels(ctx, "datasets", pending_datasets)
    rows = {}

    for fact, evidence in facts:
        models = model_labels.get(normalize_name(fact.model), set())
        datasets = dataset_labels.get(normalize_name(fact.dataset), set())
        roles = training_roles(ctx.root, fact.role)
        if normalize_name(fact.model) in PAPER_LOCAL_MODEL_LABELS:
            problem = "paper-local model label has no resolved identity"
        elif len(datasets) != 1:
            problem = "dataset is ambiguous" if datasets else "dataset row is missing"
        elif len(models) > 1:
            problem = "model is ambiguous"
        elif len(roles) != 1:
            problem = f"training role {fact.role!r} could not be resolved"
        else:
            problem = None
        if problem:
            logger.warning("Skipped training link on page %s (%s → %s): %s", fact.page, fact.model, fact.dataset, problem)
            continue

        model = next(iter(models), None)
        dataset = next(iter(datasets))
        role = next(iter(roles))
        if model is None and re.search(r"[a-z0-9]", fact.model.lower()):
            candidate = make_iri(ctx, "models", fact.model)
            if candidate not in model_iris and add_model_from_evidence(
                paper, fact.model, candidate, evidence, pending_models, new_model_facts
            ):
                model = candidate
                model_iris.add(model)
                model_labels.setdefault(normalize_name(fact.model), set()).add(model)
        if model is None:
            logger.warning(
                "Skipped training link on page %s (%s → %s): model name could not be verified",
                fact.page, fact.model, fact.dataset,
            )
            continue

        # Give each relationship a consistent identifier.
        model_id = model.rsplit("/", 1)[-1]
        dataset_id = dataset.rsplit("/", 1)[-1]
        role_id = role.rsplit("/", 1)[-1]

        iri = ctx.iri_base + f"trained_on/{model_id}--{dataset_id}--{role_id}"

        if iri not in rows:
            rows[iri] = {
                "iri": iri,
                "model": model,
                "dataset": dataset,
                "role": role,
                "evidence": [],
            }

        if evidence not in rows[iri]["evidence"]:
            rows[iri]["evidence"].append(evidence)

    return rows


def training_roles(root: Path, label: str | None) -> set[str]:
    if not label:
        return set()
    roles = set()
    for folder in ("datasets/roles", "vla-datasets/roles"):
        try:
            roles.add(resolve_ontology_iri(root / "ontology", folder, label))
        except ValueError:
            continue
    return roles


def known_entity_labels(
    ctx: Context, table: Literal["models", "datasets"], pending_rows: dict[str, dict]
) -> dict[str, set[str]]:
    records = ctx.lake.con.execute(f"SELECT iri, title, aliases FROM {table}").fetchall()
    records.extend((iri, row["title"], row.get("aliases")) for iri, row in pending_rows.items())

    labels: dict[str, set[str]] = {}
    for iri, title, aliases in records:
        if isinstance(aliases, str):
            aliases = json.loads(aliases)
        for name in (title, *(aliases or [])):
            key = normalize_name(name)
            if key:
                labels.setdefault(key, set()).add(iri)
    return labels


PAPER_LOCAL_MODEL_LABELS = {"ours", "ourmodel", "ourmethod", "ourbestmodel", "thiswork", "proposedmodel"}


def resolve_result_model_iri(ctx: Context, name: str, labels: dict[str, set[str]]) -> str | None:
    if normalize_name(name) in PAPER_LOCAL_MODEL_LABELS:
        return None
    key = " ".join(name.casefold().split())
    candidates = [key]
    if key.endswith("(ours)"):
        label = key.removesuffix("(ours)").rstrip()
        candidates.append(label)
        # Try the longest known name before a parenthesized table configuration.
        candidates.extend(
            label[:index].rstrip()
            for index in range(len(label) - 1, -1, -1)
            if label[index] == "("
        )

    for candidate in candidates:
        matches = labels.get(normalize_name(candidate))
        if matches:
            return next(iter(matches)) if len(matches) == 1 else None
    return make_iri(ctx, "models", name) if re.search(r"[a-z0-9]", key) else None


def locate_result_model(paper: Paper, name: str, result_evidence: dict) -> dict | None:
    """Find a model name in a result's quote or to the left of its value on the same row."""
    page_number = result_evidence["page"]
    result_box = result_evidence["bbox"]
    with pdfplumber.open(paper.pdf) as doc:
        page = doc.pages[page_number - 1]
        boxes = find_pdf_boxes(page, name)
        if "value" in result_evidence:
            left, bottom, _, top = result_box
            middle = (bottom + top) / 2
            row_matches = [
                box for box in boxes if box[2] <= left and box[1] - 1 <= middle <= box[3] + 1
            ]
            matches = []
            for box in row_matches:
                if left - box[2] > 0.2:
                    between = page.crop((box[2] + 0.1, page.height - top, left - 0.1, page.height - bottom))
                    text = re.sub(
                        r"\[[\d,\s–-]+\]|\([^()]*,\s*\d{4}[a-z]?\)|\(ours\)",
                        "", between.extract_text() or "", flags=re.I,
                    )
                    text = re.sub(r"^\s*(?:yes|no)\b", "", text, count=1, flags=re.I)
                    # Reject a partial name if more text appears before the numeric columns.
                    if not re.fullmatch(r"[\d\s.,%±+–—−*†‡()/-]*", text):
                        continue
                matches.append(box)
            # The parser identifies the score's row even when parameter columns
            # contain text between the verified model name and the score.
            if not matches and len(row_matches) == 1 and any(
                cell.model == name and list(cell.bbox) == list(result_box)
                for table in extract_result_tables(page) for cell in table.cells
            ):
                matches = row_matches
        else:
            matches = [box for box in boxes if inside(box, result_box)]

    if len(matches) != 1:
        return None
    return {"sha256": paper.sha256, "page": page_number, "bbox": matches[0], "quote": name}


def resolve_grouped_result_model(
    paper: Paper, name: str, evidence: dict, labels: dict[str, set[str]],
) -> str | None:
    """Resolve a model qualified by a separately printed, ruled row-group heading."""
    match = re.fullmatch(r"(.+?)\s+\(([^()]+)\)", name)
    if match is None or "value" not in evidence:
        return None
    base, qualifier = match.groups()
    iris = labels.get(normalize_name(base), set())
    if len(iris) != 1:
        return None
    model_ref = locate_result_model(paper, base, evidence)
    if model_ref is None:
        return None
    with pdfplumber.open(paper.pdf) as doc:
        page = doc.pages[evidence["page"] - 1]
        score_top = page.height - evidence["bbox"][3]
        rules = {
            round(edge["top"], 2): edge for edge in page.horizontal_edges
            if edge["x0"] <= model_ref["bbox"][0] and edge["x1"] >= evidence["bbox"][2]
            and edge["top"] <= score_top + 1
        }
        if len(rules) < 2:
            return None
        top, bottom = sorted(rules)[-2:]
        left = max(rules[y]["x0"] for y in (top, bottom))
        right = min(rules[y]["x1"] for y in (top, bottom))
        heading = page.crop((left, top, right, bottom)).extract_text(x_tolerance=1)
    return next(iter(iris)) if normalize_name(heading or "") == normalize_name(qualifier) else None


def add_model_from_evidence(
    paper: Paper, name: str, iri: str, source: dict, models: dict[str, dict], highlights: list[tuple[Quote, dict]],
) -> bool:
    name = name.strip()
    if normalize_name(name) in PAPER_LOCAL_MODEL_LABELS:
        return False
    evidence = locate_result_model(paper, name, source)
    if evidence is None:
        return False
    models[iri] = {"iri": iri, "title": name, "evidence": [evidence]}
    highlights.append((ModelFact(name=name, quote=name, page=source["page"]), evidence))
    return True


def build_result_rows(
    ctx: Context,
    paper: Paper,
    facts: list[tuple[ResultFact, dict]],
    pending_models: dict[str, dict],
    new_model_facts: list[tuple[Quote, dict]],
) -> dict[str, dict]:
    """Build experimental result rows with verified evidence."""

    if not facts:
        return {}

    labels = known_entity_labels(ctx, "models", pending_models)
    model_iris = {iri for matches in labels.values() for iri in matches}
    rows = {}

    folders = result_term_folders(ctx.root)
    benchmarks = suite_benchmarks(ctx.root, folders["benchmark"])
    defaults = grounded_benchmark_conditions(ctx.root, paper_id=paper.arxiv_id)

    for fact, evidence in facts:
        issues = []
        conditions = {}
        for field, (folder, *extensions) in folders.items():
            label = getattr(fact, field)
            if label:
                try:
                    conditions[field] = resolve_ontology_iri(ctx.root / "ontology", folder, label, *extensions)
                except ValueError:
                    issues.append(f"unmapped {field} {label!r}")

        suite = conditions.get("suite")
        parent = benchmarks.get(suite)
        # Extraction can put the suite in both fields. Its declared parent
        # is the benchmark in that case, just as when the benchmark is absent.
        if parent is not None and (
            not fact.benchmark or (conditions.get("benchmark") == suite and not fact._benchmark_wide)
        ):
            conditions["benchmark"], label = parent
            fact = fact.model_copy(update={"benchmark": label})

        # A marked comparison may use another source's protocol. Require explicit
        # conditions for those rows before applying any benchmark defaults.
        if not re.search(r"[∗*†‡]\s*$", fact.model):
            profile = defaults.get((conditions.get("benchmark"), conditions.get("suite")), {})
            updates = {}
            for field, value in profile.items():
                if getattr(fact, field):
                    continue
                folder, *extensions = folders[field]
                try:
                    conditions[field] = resolve_ontology_iri(ctx.root / "ontology", folder, value, *extensions)
                except ValueError:
                    continue
                updates[field] = value
            if updates:
                fact = fact.model_copy(update=updates)

        fields = {vla(key): value for key, value in fact.model_dump().items()}
        issues[:0] = [f"missing {key}" for key in missing_conditions(fields)]
        if issues:
            logger.warning(
                "Skipped result on page %s (%s, %s): %s",
                fact.page, fact.model, fact.value, ", ".join(issues),
            )
            continue

        name = fact.model.strip()
        model_iri = resolve_result_model_iri(ctx, name, labels)
        if model_iri is None:
            logger.warning("Skipped result on page %s (%s, %s): unresolved model", fact.page, fact.model, fact.value)
            continue
        if model_iri not in model_iris:
            grouped = resolve_grouped_result_model(paper, name, evidence, labels)
            if grouped is not None:
                model_iri = grouped
            elif not add_model_from_evidence(paper, name, model_iri, evidence, pending_models, new_model_facts):
                logger.warning(
                    "Skipped result on page %s (%s, %s): model label could not be verified",
                    fact.page, fact.model, fact.value,
                )
                continue
            else:
                model_iris.add(model_iri)
                labels[normalize_name(name)] = {model_iri}

        # Distinguish results even when the same model
        # reports several measurements on one benchmark.
        identity = json.dumps(
            {"fact": fact.model_dump(), "sha256": evidence["sha256"]},
            sort_keys=True,
        )
        result_id = hashlib.sha256(identity.encode()).hexdigest()[:16]

        iri = make_iri(
            ctx,
            "results",
            f"{fact.model}-{fact.metric}-{result_id}",
        )

        title = f"{fact.model} - {fact.metric}"
        if fact.suite or fact.benchmark or fact.task:
            title += f" on {fact.suite or fact.benchmark or fact.task}"

        row = {
            "iri": iri,
            "title": title,
            "model": model_iri,
            "value": fact.value,
            "metric": fact.metric,
            "evidence": [evidence],
            **conditions,
        }

        if fact.trials is not None:
            row["trials"] = fact.trials

        if fact.trials_reported is not None:
            row["trials_reported"] = fact.trials_reported

        if iri not in rows:
            rows[iri] = row
        elif evidence not in rows[iri]["evidence"]:
            rows[iri]["evidence"].append(evidence)

    return rows


def write_rows(
    ctx: Context,
    paper: Paper,
    facts: list[Fact | ModelFact | DatasetFact | TrainingFact | ResultFact],
) -> list[str]:
    """Convert extracted facts into verified database rows."""

    if not facts:
        return []

    # Reject unsupported fact types.
    for fact in facts:
        if isinstance(fact, (ModelFact, DatasetFact, TrainingFact, ResultFact)):
            continue

        if isinstance(fact, Fact) and fact.kind == "model":
            continue

        raise NotImplementedError(f"Unsupported fact type: {type(fact).__name__}")

    grounded_facts = [(fact, locate_evidence(ctx, paper, fact)) for fact in facts]

    # Organize facts by type.
    model_facts = []
    dataset_facts = []
    training_facts = []
    result_facts = []

    for fact, ev in grounded_facts:
        if isinstance(fact, ResultFact):
            result_facts.append((fact, ev))
        elif isinstance(fact, TrainingFact):
            training_facts.append((fact, ev))
        elif isinstance(fact, DatasetFact):
            dataset_facts.append((fact, ev))
        else:
            model_facts.append((fact, ev))

    # Build rows for each table.
    models = build_model_rows(ctx, model_facts)
    datasets = build_dataset_rows(ctx, dataset_facts)
    new_model_facts = []
    results = build_result_rows(ctx, paper, result_facts, models, new_model_facts)
    test_only_datasets = {
        normalize_name(label)
        for fact, _ in dataset_facts if _TEST_ONLY.search(fact.quote)
        for label in (fact.name, *fact.aliases)
    }
    training_facts = [
        (fact, ev) for fact, ev in training_facts
        if normalize_name(fact.dataset) not in test_only_datasets
    ]
    training = build_training_rows(ctx, paper, training_facts, models, datasets, new_model_facts)
    saved_result_evidence = [evidence for row in results.values() for evidence in row["evidence"]]
    highlights = [
        (fact, evidence)
        for fact, evidence in grounded_facts
        if not isinstance(fact, ResultFact) or evidence in saved_result_evidence
    ]
    highlight_facts(ctx, paper, [*highlights, *new_model_facts])

    # Save all rows using the shared helper.
    written = []
    written.extend(save_rows(ctx, "models", models))
    written.extend(save_rows(ctx, "datasets", datasets))
    written.extend(save_rows(ctx, "trained_on", training))
    written.extend(save_rows(ctx, "results", results))

    return written
