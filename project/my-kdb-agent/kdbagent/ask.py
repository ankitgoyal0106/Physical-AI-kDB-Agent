"""ask "<question>": answer from your lake alone, citing evidence for every sentence.

The agent searches rows in the lake, and every answer claim names the row and evidence
entries that support it. The validator sends back a claim
whose row or evidence entry does not exist. The agent cannot write: it has no action tools.

The CLI can save the validated answer as an Analysis after the agent finishes.
"""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
import functools
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Annotated

from kdb_tools import ground
from kdb_tools.actions import Context, Failed
from kdb_tools.actions.objects import UpsertObjects
from kdb_tools.bundle import read_page, resolve
from kdb_tools.media import lookup
from kdb_tools.report import Report
from kdb_tools.tools import KdbTools, ToolInputError
from kdb_tools.validate import normalize_name
from pydantic import BaseModel, Field
from pydantic_ai import Agent, AgentRunResult, ModelRetry, RunContext

from .ingest import known_entity_labels, resolve_ontology_iri, result_term_folders
from .request_guard import request_size_guard

INSTRUCTIONS = """\
Answer using only lake rows and evidence from the tools.

For scores, start with search_results. Filter by model, robot, task, benchmark, suite, or paper
as the question requires. Use ontology labels or aliases for robots and tasks. Combine filters
for one evaluation; search separate conditions or papers in parallel tool calls. Paper accepts
a title, distinctive title fragment, or arXiv ID. Cite search excerpts directly when they support
the claim. Use get_object only for missing evidence and next_evidence_offset for later entries.
For other questions use narrow query_objects filters; use list_classes to find a class IRI.

Keep papers, variants, metrics, suites, and evaluation conditions distinct. For a specified source,
use its evidence. Report units and setup. If stored conditions do not distinguish scores, say so.
Cite each claim's row and zero-based evidence indexes. Use one claim per score with its units
and the evidence for that value. Cite direct wording for definitions. Reuse results and check
known aliases if a search is empty. A ranking needs coverage of the relevant scores.
If evidence is insufficient, set answerable to false, return no claims, and explain the gap.
"""


RESULT_CLASS = "https://kdb.aegean.ai/vla/classes/result"
ANALYSIS_CLASS = "https://kdb.aegean.ai/vla/classes/analysis"
ROW_LIMIT = 8
EVIDENCE_LIMIT = 6
SCORE_EVIDENCE_LIMIT = 2
TEXT_LIMIT = 400
RowLimit = Annotated[int, Field(ge=1, le=ROW_LIMIT)]
EvidenceOffset = Annotated[int, Field(ge=0)]
_SCORE_MENTION = re.compile(
    r"(?<![\w.+\-−])(?P<number>[-+−]?(?:[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|\.[0-9]+)"
    r"(?:[eE][-+]?[0-9]+)?)(?![\w-]|\.[0-9])(?:\s*(?P<percent>%|per\s*cent\b))?",
    re.IGNORECASE,
)
_CONTEXT_NUMBER = re.compile(
    r"\b(?:arxiv\s*:?\s*|(?:table|figure|page|section|row|column)\s+|n\s*=\s*)"
    r"[0-9]+(?:\.[0-9]+)*(?:v[0-9]+)?\b"
    r"|\b[0-9]+(?:,[0-9]{3})*[- ]+(?:trials?|episodes?|skills?|tasks?|runs?)\b",
    re.IGNORECASE,
)
_PERCENT_RATE_METRICS = {"successrate", "multitasksuccessrate", "sr"}


def _score_mentions(text: str) -> list[tuple[Decimal, bool]]:
    """Recognize printed scores without treating identifiers and evaluation counts as scores."""
    return [
        (Decimal(match["number"].replace(",", "").replace("−", "-")), bool(match["percent"]))
        for match in _SCORE_MENTION.finditer(_CONTEXT_NUMBER.sub(" ", text))
    ]


def _score_evidence_mentions(entries: list[dict], value: Decimal) -> list[tuple[Decimal, bool]]:
    return [mention for entry in entries
            for mention in _score_mentions(str(entry.get("value", entry.get("quote", ""))))
            if mention[0] == value]


def _is_percent_score(row: dict, value: Decimal) -> bool:
    metric = row.get("metric") or ""
    mentions = _score_evidence_mentions(row.get("evidence") or [], value)
    if "%" in metric or any(percent for _, percent in mentions):
        return True
    # A success proportion greater than one on the 0–100 scale is a percentage.
    return normalize_name(metric) in _PERCENT_RATE_METRICS and 1 < value <= 100


def _score_claim_problem(text: str, row: dict, cited: list[dict]) -> str | None:
    value = Decimal(str(row["value"]))
    # Stored model and condition names can contain numbers, such as WidowX 250.
    for field in ("model", "task", "benchmark", "suite", "embodiment", "perturbation"):
        name = (row.get(field) or "").rsplit("/", 1)[-1]
        if re.search(r"[0-9]", name):
            words = re.findall(r"[a-zA-Z0-9]+", name)
            pattern = r"(?<!\w)" + r"[\s_-]+".join(map(re.escape, words)) + r"(?!\w)"
            text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    scores = _score_mentions(text)
    if not scores:
        return None
    use_percent = _is_percent_score(row, value)
    formatted = f"{value.normalize():f}" + ("%" if use_percent else "")
    if len(scores) != 1 or scores[0][0] != value:
        return f"Report only the cited row's score, {formatted}. Put other scores in separate claims with their own rows."
    if not _score_evidence_mentions(cited, value):
        return f"Select the evidence entry for the reported value {formatted}."
    if use_percent and not scores[0][1]:
        return f"Report the success rate as {formatted}, with its percent unit."
    return None



def _short_text(value):
    return value[:TEXT_LIMIT] + "…" if isinstance(value, str) and len(value) > TEXT_LIMIT else value


def _row_summary(row: dict) -> dict:
    fields = ("iri", "title", "type", "aliases", "description", "arxiv_id", "media", "model",
              "dataset", "task", "benchmark", "suite", "embodiment", "perturbation",
              "metric", "value", "trials", "trials_reported", "role", "collection", "embodiments",
              "tasks", "modalities", "model_class", "version", "claim", "disputed_by", "question", "answer")
    summary = {field: _short_text(row[field]) for field in fields if row.get(field) is not None}
    for field, value in summary.items():
        if isinstance(value, list):
            summary[field] = [_short_text(item) for item in value[:ROW_LIMIT]]
    summary["evidence_count"] = len(row.get("evidence") or [])
    if row.get("type") == RESULT_CLASS and row.get("value") is not None:
        if _is_percent_score(row, Decimal(str(row["value"]))):
            summary["score_unit"] = "%"
    return summary


def _summaries(tools: KdbTools, class_iri: str, where: dict[str, str], limit: int) -> dict:
    rows = tools.query_objects(class_iri, where, limit + 1)
    return {"rows": [_row_summary(row) for row in rows[:limit]], "more": len(rows) > limit}


def _terms_at_or_below(root: Path, folders: tuple[str, ...], iri: str) -> list[str]:
    """Follow broader links within the requested condition family."""
    pages = {}
    for folder in folders:
        for path in (root / "ontology" / folder).glob("*.md"):
            page = read_page(root, path)
            fields = page.frontmatter or {}
            if fields.get("type") == "Term" and isinstance(fields.get("iri"), str):
                pages[path.resolve()] = page

    iris_by_path = {path: page.frontmatter["iri"] for path, page in pages.items()}
    known_iris = set(iris_by_path.values())
    children = defaultdict(set)
    for page in pages.values():
        parents = page.frontmatter.get("broader")
        if not isinstance(parents, list):
            continue
        for link in parents:
            if not isinstance(link, str):
                continue
            parent = link if link in known_iris else iris_by_path.get(resolve(root, page.rel, link))
            if parent:
                children[parent].add(page.frontmatter["iri"])

    found = {iri}
    pending = [iri]
    while pending:
        narrower = children.get(pending.pop(), set()) - found
        found.update(narrower)
        pending.extend(narrower)
    return sorted(found)


def _result_filters(
    ctx: Context, model: str | None, benchmark: str | None, suite: str | None,
    *, robot: str | None = None, task: str | None = None,
) -> dict[str, list[str]]:
    filters = {}
    if model:
        labels = known_entity_labels(ctx, "models", {})
        matches = labels.get(normalize_name(model), set())
        if any(model in iris for iris in labels.values()):
            matches = {model}
        if len(matches) != 1:
            raise ToolInputError(f"Model {model!r} did not identify exactly one stored row. Use its title, alias, or IRI.")
        filters["model"] = list(matches)

    terms = {"benchmark": benchmark, "suite": suite, "embodiment": robot, "task": task}
    if not any(terms.values()):
        return filters
    folders = result_term_folders(ctx.root)
    for field, label in terms.items():
        if not label:
            continue
        folder, *extensions = folders[field]
        try:
            iri = resolve_ontology_iri(ctx.root / "ontology", folder, label, *extensions)
        except ValueError as exc:
            raise ToolInputError(str(exc)) from exc
        if field in {"embodiment", "task"}:
            filters[field] = _terms_at_or_below(ctx.root, folders[field], iri)
        else:
            filters[field] = [iri]
    return filters


def _paper_source(ctx: Context, paper: str) -> tuple[str, str] | None:
    connection = ctx.lake.con
    paper_id = paper.strip().lower().removeprefix("arxiv:").strip()
    if re.fullmatch(r"[0-9]{4}\.[0-9]{5}", paper_id):
        return connection.execute(
            "SELECT arxiv_id, media FROM papers WHERE arxiv_id = ?", [paper_id],
        ).fetchone()

    key = normalize_name(paper)
    if not key:
        raise ToolInputError("Supply a paper title, a distinctive part of its title, or an arXiv ID.")
    records = connection.execute("SELECT arxiv_id, title, media FROM papers ORDER BY arxiv_id").fetchall()
    candidates = [(paper_id, title, sha256) for paper_id, title, sha256 in records
                  if key in normalize_name(title)]
    exact = [row for row in candidates if normalize_name(row[1]) == key]
    matches = exact or candidates
    if not matches:
        return None
    if len(matches) > 1:
        titles = "; ".join(f"{_short_text(' '.join(title.split()))} ({pid})" for pid, title, _ in matches[:3])
        raise ToolInputError(f"Paper {paper!r} matches multiple records. Use a more specific title: {titles}.")
    paper_id, _, sha256 = matches[0]
    return paper_id, sha256


def _result_summaries(
    ctx: Context, filters: dict[str, list[str]], paper: str | None, limit: int,
) -> dict:
    predicates = [f'list_contains(?, "{field}")' for field in filters]
    params: list[str | list[str]] = list(filters.values())
    scope = {}
    paper_sha = None
    if paper is not None:
        source = _paper_source(ctx, paper)
        if source is None:
            return {"rows": [], "more": False, "paper": paper, "note": "No paper in the lake matches that title or ID."}
        paper_id, paper_sha = source
        scope["paper"] = paper_id
        # The evidence list ties the result to its PDF. Filter before applying the row limit.
        predicates.append("list_contains(json_extract_string(evidence, '$[*].sha256'), ?)")
        params.append(paper_sha)

    connection = ctx.lake.con
    cursor = connection.execute(
        f"SELECT * FROM results WHERE {' AND '.join(predicates)} ORDER BY iri LIMIT ?",
        [*params, limit + 1],
    )
    columns = [description[0] for description in cursor.description]
    rows = cursor.fetchall()
    papers = dict(connection.execute("SELECT media, arxiv_id FROM papers").fetchall())
    summaries = []
    for record in rows[:limit]:
        row = dict(zip(columns, record))
        if isinstance(row["evidence"], str):
            row["evidence"] = json.loads(row["evidence"])
        matches = [(index, ref) for index, ref in enumerate(row["evidence"] or [])
                   if paper_sha is None or ref.get("sha256") == paper_sha]
        # Put exact score-cell citations before broader setup quotes.
        matches.sort(key=lambda item: "value" not in item[1])
        summary = _row_summary(row)
        summary["evidence"] = [
            {"index": index, "arxiv_id": papers.get(ref.get("sha256")),
             **{key: _short_text(ref[key]) for key in ("page", "quote", "value") if key in ref}}
            for index, ref in matches[:SCORE_EVIDENCE_LIMIT]
        ]
        if len(matches) > SCORE_EVIDENCE_LIMIT:
            summary["more_evidence"] = True
        summaries.append(summary)
    return {"rows": summaries, "more": len(rows) > limit, **scope}


class Claim(BaseModel):
    text: str = Field(description="one sentence of the answer, in your own words")
    object: str = Field(description="the iri of the row the evidence is on")
    evidence: list[int] = Field(min_length=1, description="indexes into that row's evidence list, counted from 0")


class Answer(BaseModel):
    answerable: bool = Field(description="false when the rows do not contain the answer")
    claims: list[Claim] = Field(default_factory=list)
    note: str = Field(default="", description="when not answerable, what is missing")


def _retry(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ToolInputError as e:  # a call the model should correct: it gets the message
            raise ModelRetry(str(e)) from e
    return wrapped


def make_agent(model, settings: dict | None = None, retries: int = 2) -> Agent[KdbTools, Answer]:
    """Build the read-only ask agent with bounded row and evidence lookups."""
    agent = Agent(model, deps_type=KdbTools, output_type=Answer, instructions=INSTRUCTIONS, retries=retries,
                  model_settings=settings or None)

    @agent.tool
    @_retry
    def list_classes(ctx: RunContext[KdbTools]) -> list[dict]:
        """Every class with its status and the table that holds its rows."""
        return ctx.deps.list_classes()

    # These tools share the run's DuckDB connection, so their reads cannot overlap.
    @agent.tool(sequential=True)
    @_retry
    def query_objects(ctx: RunContext[KdbTools], class_iri: str, where: dict[str, str] | None = None,
                      limit: RowLimit = 5) -> dict:
        """Summarize rows whose fields equal where, with a flag if there are more matches."""
        return _summaries(ctx.deps, class_iri, where or {}, limit)

    @agent.tool(sequential=True)
    @_retry
    def search_results(
        ctx: RunContext[KdbTools], model: str | None = None, benchmark: str | None = None,
        suite: str | None = None, limit: RowLimit = 8, paper: str | None = None,
        robot: str | None = None, task: str | None = None,
    ) -> dict:
        """Find scores and citation excerpts for the supplied evaluation filters.

        Robot and task accept ontology labels or aliases and include narrower terms.
        Paper accepts a title, distinctive title fragment, or unversioned arXiv ID.
        Cite each excerpt by its row IRI and original evidence index.
        """
        if ctx.deps.ctx is None:
            raise ToolInputError("Result search requires a lake.")
        filters = _result_filters(ctx.deps.ctx, model, benchmark, suite, robot=robot, task=task)
        if not filters and paper is None:
            raise ToolInputError("Supply a model, robot, task, benchmark, suite, or paper to search for results.")
        return _result_summaries(ctx.deps.ctx, filters, paper, limit)

    @agent.tool(sequential=True)
    @_retry
    def get_object(ctx: RunContext[KdbTools], iri: str, evidence_offset: EvidenceOffset = 0) -> dict | None:
        """Read a row summary and up to six evidence entries, with their original indexes."""
        row = ctx.deps.get_object(iri)
        if row is None:
            return None
        references = row.get("evidence") or []
        end = evidence_offset + EVIDENCE_LIMIT
        evidence = [
            {"index": index,
             **{key: _short_text(ref[key]) for key in ("sha256", "page", "quote", "value") if key in ref}}
            for index, ref in enumerate(references[evidence_offset:end], evidence_offset)
        ]
        return {
            **_row_summary(row),
            "evidence": evidence,
            "next_evidence_offset": end if end < len(references) else None,
        }

    @agent.output_validator
    def claims_cite_real_evidence(ctx: RunContext[KdbTools], answer: Answer) -> Answer:
        score_problems = []
        for c in answer.claims:
            row = ctx.deps.get_object(c.object)
            if row is None:
                raise ModelRetry(f"claim cites the row {c.object}, which does not exist")
            entries = row.get("evidence") or []
            unknown = [f"evidence[{i}]" for i in c.evidence if not 0 <= i < len(entries)]
            if unknown:
                raise ModelRetry(f"{c.object} has no {', '.join(unknown)}; it has {len(entries)} evidence entries")
            if row.get("type") == RESULT_CLASS and row.get("value") is not None:
                problem = _score_claim_problem(c.text, row, [entries[i] for i in c.evidence])
                if problem:
                    score_problems.append(f"{c.object}: {problem}")
        if score_problems:
            raise ModelRetry("\n".join(score_problems))
        return answer

    return agent


def run_answer(
    agent: Agent[KdbTools, Answer], ctx: Context, question: str, *, context: int = 32768,
) -> AgentRunResult[Answer]:
    return agent.run_sync(
        question,
        deps=KdbTools(ctx.root, ctx=ctx),
        capabilities=[request_size_guard(context, compact_lookups=("query_objects", "search_results"))],
    )


def answer(agent: Agent[KdbTools, Answer], ctx: Context, question: str, *, context: int = 32768) -> Answer:
    return run_answer(agent, ctx, question, context=context).output


def render_answer(answer: Answer, ctx: Context) -> tuple[str, list[dict]]:
    """Render the answer and capture the exact evidence locations it cited."""
    if not answer.answerable or not answer.claims:
        return answer.note or "The lake has no evidence to answer this question.", []

    tools = KdbTools(ctx.root, ctx=ctx)
    sections = []
    citations = []
    for claim in answer.claims:
        lines = [claim.text]
        for index, entry in cited_entries(tools, claim):
            if entry is None:
                lines.append(f"  Evidence entry {index} is unavailable for {claim.object}.")
                continue
            source, arxiv_id = _citation_source(ctx, entry["sha256"])
            lines.append(_format_citation(source, entry))
            citations.append({
                "row_iri": claim.object,
                "evidence_index": index,
                "arxiv_id": arxiv_id,
                "source": source,
                "evidence": entry,
            })
        sections.append("\n".join(lines))
    return "\n\n".join(sections), citations


def format_answer(answer: Answer, ctx: Context) -> str:
    return render_answer(answer, ctx)[0]


def cited_entries(tools: KdbTools, claim: Claim):
    row = tools.get_object(claim.object) or {}
    entries = row.get("evidence") or []
    for index in dict.fromkeys(claim.evidence):
        yield index, entries[index] if 0 <= index < len(entries) else None


def save_answer(answer: Answer, ctx: Context, question: str) -> str | None:
    """Store an answer and the source evidence selected by its claims."""
    if not answer.answerable or not answer.claims:
        return None

    tools = KdbTools(ctx.root, ctx=ctx)
    evidence = {}
    for claim in answer.claims:
        for index, entry in cited_entries(tools, claim):
            if entry is None:
                raise Failed([f"Evidence entry {index} is unavailable for {claim.object}."])
            evidence[json.dumps(entry, sort_keys=True)] = entry

    row = {
        "title": question,
        "question": question,
        "answer": "\n".join(claim.text for claim in answer.claims),
        "drew_on": list(dict.fromkeys(claim.object for claim in answer.claims)),
        "evidence": list(evidence.values()),
    }
    digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode("utf-8")).hexdigest()
    iri = row["iri"] = f"{ctx.iri_base}analyses/{digest}"
    params = {"class_iri": ANALYSIS_CLASS, "rows": [row]}
    action = UpsertObjects()
    plan = action.dry_run(ctx, params)

    report = Report("okf-ground")
    with TemporaryDirectory(prefix="kdb-analysis-") as folder:
        media = ground.Media(ctx.lake, ctx.store, Path(folder))
        library = ground.Library()
        try:
            checked = ground.check_value(media, library, "evidence", row["evidence"], f"analyses/{iri}", report)
        finally:
            library.close()
    if report.errors:
        raise Failed([f"{finding.rule}: {finding.message}" for finding in report.findings if finding.level == "error"])
    if checked != len(evidence):
        raise Failed(["Some cited evidence could not be grounded."])

    action.submit(ctx, params, plan)
    return iri


def _citation_source(ctx: Context, sha256: str) -> tuple[str, str | None]:
    paper = ctx.lake.con.execute(
        "SELECT title, arxiv_id FROM papers WHERE media = ? ORDER BY iri LIMIT 1",
        [sha256],
    ).fetchone()
    if paper is not None:
        title, arxiv_id = paper
        return (f"{title} (arXiv:{arxiv_id})" if arxiv_id else title), arxiv_id
    media = lookup(ctx.lake, sha256) or {}
    name = media.get("name") or sha256
    arxiv_id = Path(name).stem
    return name, arxiv_id if re.fullmatch(r"[0-9]{4}\.[0-9]{5}", arxiv_id) else None


def _format_citation(source: str, entry: dict) -> str:
    citation = f"  {source}, PDF page {entry['page']}"
    if "quote" in entry:
        return f'{citation}\n    "{entry["quote"]}"'
    return f"{citation}\n    Printed value: {entry['value']}"


def format_citation(ctx: Context, entry: dict) -> str:
    source, _ = _citation_source(ctx, entry["sha256"])
    return _format_citation(source, entry)
