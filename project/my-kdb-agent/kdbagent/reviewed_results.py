"""Replay source-reviewed table setups or training links for ingested papers."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import duckdb
import pdfplumber
from pydantic import BaseModel, Field, TypeAdapter
import yaml

from kdb_tools.actions import Context, Failed
from kdb_tools.locate import inside
from kdb_tools.report import Report
from kdb_tools.seed import seed_action, term_path

from . import ingest, lake
from .result_conditions import SetupQuote, TableSetup
from .result_tables import ResultCell, ResultTable, _SCORE


class ReviewedVariant(BaseModel):
    name: str = Field(min_length=1)
    configuration: str = Field(min_length=1)


class ReviewedLayout(BaseModel):
    bbox: tuple[float, float, float, float]
    rows: dict[str, str | ReviewedVariant] = Field(min_length=1)
    row_labels_bbox: tuple[float, float, float, float] | None = None


class Review(BaseModel):
    paper: str = Field(pattern=r"^\d{4}\.\d{5}$")
    models: set[str] = Field(min_length=1)
    model_names: dict[str, str] = Field(default_factory=dict)
    model_evidence: dict[str, SetupQuote] = Field(default_factory=dict)
    setup: TableSetup
    layout: ReviewedLayout | None = None


class Manifest(BaseModel):
    seeds: list[Path] = Field(default_factory=list)
    reviews: list[Review] = Field(min_length=1)


class TrainingManifest(BaseModel):
    paper: str = Field(pattern=r"^\d{4}\.\d{5}$")
    training: list[ingest.TrainingFact] = Field(min_length=1)


def _registered_paper(ctx: Context, paper_id: str) -> ingest.Paper:
    pdf = ctx.root / "papers" / f"{paper_id}.pdf"
    paper = ingest.Paper(pdf, ingest.sha256_of(pdf.read_bytes()))
    registered = ctx.lake.con.execute("SELECT media FROM papers WHERE arxiv_id = ?", [paper_id]).fetchall()
    if registered != [(paper.sha256,)]:
        raise ValueError(f"Ingest the registered version of {paper_id} first.")
    return paper


def _seed_missing(ctx: Context, source: Path, apply: bool) -> None:
    spec = yaml.safe_load(source.read_text())
    missing = [term for term in spec["terms"]
               if not (ctx.root / term_path(spec["domain"], term["kind"], term["slug"])).is_file()]
    if not missing:
        return
    if not apply:
        raise ValueError(f"{source.name} has {len(missing)} terms to seed. Use --apply to seed and replay.")
    report = Report("okf-seed", extra={"written": [], "terms": 0, "types": 0})
    # Keep the full spec so a term can refer to another term from the same spec.
    seed_action(ctx, str(source), spec, report)
    report.print(False)
    if report.errors or report.warnings:
        raise ValueError(f"Seeding {source.name} produced findings.")


def _table_facts(
    pdf: Path, table: ResultTable, review: Review, occupied: set[tuple[int, tuple[float, ...]]],
) -> list[ingest.ResultFact]:
    setup = review.setup
    columns = {column.column for column in setup.columns}
    candidates = [cell for cell in table.cells if not cell.aggregate]
    if not review.models <= {cell.model for cell in candidates} or not review.model_names.keys() <= review.models:
        raise ValueError("Reviewed model labels do not match the table.")
    if not columns or not columns <= {cell.column for cell in candidates}:
        raise ValueError("Reviewed columns do not match the table.")

    matching = [
        cell for cell in candidates if cell.model in review.models and cell.column in columns
        and not any(cell.page == page and all(abs(a - b) <= 1 for a, b in zip(cell.bbox, box))
                    for page, box in occupied)
    ]
    if not matching:
        return []
    narrowed = replace(table, cells=tuple(cell for cell in candidates if cell.column in columns))
    pages = sorted({table.page, *(ref.page for ref in setup.evidence)})
    chunk = ingest.PdfChunk(pdf, [table.page], tables=[narrowed], setup_pages=pages)
    selected_boxes = {cell.bbox for cell in matching}
    facts = [fact for fact in ingest.table_results(chunk, ingest.ChunkFacts(table_setups=[setup]), set())
             if tuple(fact.cell_bbox) in selected_boxes]
    if len(facts) != len(matching):
        raise ValueError("A reviewed score cell did not produce a grounded result candidate.")
    occupied.update((cell.page, cell.bbox) for cell in matching)
    return [fact.model_copy(update={"model": review.model_names.get(fact.model, fact.model)}) for fact in facts]


def _unique_box(page, text: str, bounds: list[float], *, allow_gaps: bool = False) -> list[float]:
    boxes = [
        box for box in ingest.find_pdf_boxes(page, text, allow_gaps=allow_gaps)
        if inside(box, bounds)
    ]
    if len(boxes) != 1:
        raise ValueError(f"PDF page {page.page_number}: expected one occurrence of {text!r} in the reviewed region.")
    return boxes[0]


def _reviewed_table(page, setup: TableSetup, layout: ReviewedLayout) -> ResultTable:
    """Read scores where verified row labels meet verified column headings."""
    left, top, right, bottom = layout.bbox
    bounds = [left, page.height - bottom, right, page.height - top]
    columns = {col.column: _unique_box(page, col.column, bounds) for col in setup.columns}
    row_labels = {}
    if layout.row_labels_bbox is not None:
        for line in page.crop(layout.row_labels_bbox).extract_text_lines(x_tolerance=1, return_chars=False):
            label = line["text"]
            if label not in layout.rows:
                continue
            if label in row_labels:
                raise ValueError(f"PDF page {page.page_number}: repeated reviewed row label {label!r}.")
            row_labels[label] = _unique_box(
                page, label, [line["x0"], page.height - line["bottom"],
                              line["x1"], page.height - line["top"]],
            )

    cells = []
    for printed_row, model in layout.rows.items():
        if layout.row_labels_bbox is None:
            row_box = _unique_box(page, printed_row, bounds)
        else:
            row_box = row_labels.get(printed_row)
            if row_box is None or not inside(row_box, bounds):
                raise ValueError(f"PDF page {page.page_number}: missing reviewed row {printed_row!r}.")
        _, row_bottom, row_right, row_top = row_box
        if isinstance(model, ReviewedVariant):
            config_box = _unique_box(
                page, f"{printed_row} {model.configuration}", bounds, allow_gaps=True,
            )
            if config_box[:2] != row_box[:2] or config_box[3] != row_top:
                raise ValueError(f"PDF page {page.page_number}: configuration must match {printed_row!r}.")
            row_right = config_box[2]
            model = model.name
        for column, (col_left, col_bottom, col_right, _) in columns.items():
            if row_right > col_left or col_bottom < row_top:
                raise ValueError(f"PDF page {page.page_number}: the reviewed row and column overlap.")
            region = page.crop((col_left, page.height - row_top - 0.25,
                                col_right, page.height - row_bottom + 0.25))
            words = region.extract_words(x_tolerance=1)
            if len(words) == 1 and words[0]["text"] == "-":
                continue
            if len(words) != 1 or not (number := _SCORE.fullmatch(words[0]["text"])):
                raise ValueError(f"PDF page {page.page_number}: expected one score for {printed_row!r}, {column!r}.")
            word = words[0]
            quote = number["point"]
            word_box = [word["x0"], page.height - word["bottom"], word["x1"], page.height - word["top"]]
            bbox = tuple(_unique_box(page, quote, word_box))
            cells.append(ResultCell(model, column, float(quote.replace("−", "-")), quote, page.page_number, bbox))
    return ResultTable(setup.table, "", page.page_number, tuple(cells), setup.section)


def _prepare(
    ctx: Context, manifest: Manifest,
) -> list[tuple[ingest.Paper, list[ingest.ModelFact], list[ingest.ResultFact]]]:
    reviews_by_paper = {}
    seen = set()
    for review in manifest.reviews:
        setup = review.setup
        key = (review.paper, setup.page, setup.table.casefold(), setup.section)
        if key in seen:
            raise ValueError(f"Duplicate reviewed table {key}.")
        seen.add(key)
        reviews_by_paper.setdefault(review.paper, []).append(review)

    batch = []
    for paper_id, reviews in reviews_by_paper.items():
        paper = _registered_paper(ctx, paper_id)
        pdf = paper.pdf
        occupied = ingest.written_result_cells(ctx, paper)
        facts = []
        model_facts = []
        model_evidence = {}
        with pdfplumber.open(pdf) as doc:
            for review in reviews:
                setup = review.setup
                if not 1 <= setup.page <= len(doc.pages):
                    raise ValueError(f"{paper_id}: PDF page {setup.page} is outside the document.")
                page = doc.pages[setup.page - 1]
                if review.layout is not None:
                    table = _reviewed_table(page, setup, review.layout)
                else:
                    matches = [
                        table for table in ingest.extract_result_tables(page)
                        if table.label.casefold() == setup.table.casefold() and table.section == setup.section
                    ]
                    if len(matches) != 1:
                        raise ValueError(f"{paper_id} page {setup.page}: could not identify {setup.table}.")
                    table = matches[0]
                selected = _table_facts(pdf, table, review, occupied)
                facts.extend(selected)
                model_evidence.update(review.model_evidence)
                if review.layout is not None:
                    selected_models = {fact.model for fact in selected}
                    model_facts.extend(
                        ingest.ModelFact(name=row.name, page=setup.page, quote=quote)
                        for quote, row in review.layout.rows.items()
                        if isinstance(row, ReviewedVariant) and row.name in selected_models
                    )
                print(f"{paper_id} page {setup.page} {setup.table}: {len(selected)} new cells.")
        if facts:
            grounded = [(fact, ingest.locate_evidence(ctx, paper, fact)) for fact in facts]
            if model_evidence:
                known_labels = ingest.known_entity_labels(ctx, "models", {})
                pending_labels = {ingest.normalize_name(fact.name) for fact in model_facts}
                selected_models = {fact.model for fact in facts}
                model_facts.extend(
                    ingest.ModelFact(name=name, page=source.page, quote=source.quote)
                    for name, source in model_evidence.items()
                    if name in selected_models
                    and ingest.normalize_name(name) not in known_labels
                    and ingest.normalize_name(name) not in pending_labels
                )
            grounded_models = [(fact, ingest.locate_evidence(ctx, paper, fact)) for fact in model_facts]
            models = ingest.build_model_rows(ctx, grounded_models)
            if len(ingest.build_result_rows(ctx, paper, grounded, models, [])) != len(facts):
                raise ValueError(f"{paper_id}: some reviewed cells are missing required result fields.")
            batch.append((paper, model_facts, facts))
    return batch


def _check(ctx: Context, rows: list[str]) -> None:
    checked = ingest.check(ctx, rows)
    if checked.errors or checked.warnings:
        findings = checked.errors + checked.warnings
        raise Failed([f"{finding.rule} {finding.path}: {finding.message}" for finding in findings])


def _replay_training(ctx: Context, manifest: TrainingManifest, *, apply: bool) -> None:
    paper = _registered_paper(ctx, manifest.paper)
    grounded = [(fact, ingest.locate_evidence(ctx, paper, fact)) for fact in manifest.training]
    new_models = []
    rows = ingest.build_training_rows(ctx, paper, grounded, {}, {}, new_models)
    if new_models or len(rows) != len(grounded):
        raise ValueError("Each reviewed training fact must identify a distinct link between existing entities.")

    pending = {}
    evidence_to_highlight = []
    for iri, row in rows.items():
        stored = ctx.lake.con.execute("SELECT evidence FROM trained_on WHERE iri = ?", [iri]).fetchone()
        existing = json.loads(stored[0]) if stored and stored[0] else []
        new_evidence = [source for source in row["evidence"] if source not in existing]
        if new_evidence:
            pending[iri] = {**row, "evidence": new_evidence}
            evidence_to_highlight.extend(new_evidence)

    print(f"{len(pending)} reviewed training links ready to write.")
    if apply and pending:
        ingest.highlight_facts(ctx, paper, [(fact, ref) for fact, ref in grounded if ref in evidence_to_highlight])
        written = ingest.save_rows(ctx, "trained_on", pending)
        _check(ctx, written)
        print(f"Wrote {len(written)} reviewed training links. Validation and grounding passed.")


def replay(ctx: Context, source: Path, *, apply: bool) -> None:
    manifest = TypeAdapter(Manifest | TrainingManifest).validate_json(source.read_text())
    if isinstance(manifest, TrainingManifest):
        _replay_training(ctx, manifest, apply=apply)
        return
    for spec in manifest.seeds:
        _seed_missing(ctx, source.parent / spec, apply)
    batch = _prepare(ctx, manifest)
    count = sum(len(facts) for _, _, facts in batch)
    if not apply or not count:
        print(f"{count} reviewed results ready to add.")
        return
    for paper, model_facts, facts in batch:
        rows = ingest.write_rows(ctx, paper, [*model_facts, *facts])
        if sum(path.startswith("results/") for path in rows) != len(facts):
            raise ValueError(f"{paper.arxiv_id}: unexpected number of written results.")
        _check(ctx, rows)
    print(f"Added {count} reviewed results.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--kdb", type=Path)
    parser.add_argument("--apply", action="store_true", help="seed missing terms and write reviewed rows")
    args = parser.parse_args()
    config = args.config or lake.find_config()
    root = args.kdb or config.resolve().parent / "kdb"
    try:
        ctx = lake.open_context(config, root)
        try:
            replay(ctx, args.manifest, apply=args.apply)
        finally:
            ctx.lake.close()
    except (ValueError, OSError, Failed, lake.LakeError, duckdb.Error) as exc:
        print(f"reviewed results: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
