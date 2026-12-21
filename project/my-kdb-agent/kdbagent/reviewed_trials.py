"""Attach reviewed trial-count quotes to existing results by their PDF score evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import duckdb
from pydantic import BaseModel, Field, model_validator

from kdb_tools.actions import Context, Failed
from kdb_tools.agent import Quote
from kdb_tools.tools import KdbTools

from . import ingest, lake
from .result_conditions import SetupQuote


class ScoreLocation(BaseModel):
    page: int = Field(ge=1)
    value: str | None = Field(default=None, min_length=1)
    quote: str | None = Field(default=None, min_length=1)
    bbox: tuple[float, float, float, float]

    @model_validator(mode="after")
    def check_selector(self) -> ScoreLocation:
        if (self.value is None) == (self.quote is None):
            raise ValueError("Specify one score value or quote.")
        return self


class TrialEvidence(SetupQuote):
    paper: str | None = Field(default=None, pattern=r"^\d{4}\.\d{5}$")


class TrialReview(BaseModel):
    trials: int = Field(ge=1)
    # Optional guard for correcting a count already stored on these exact cells.
    previous_trials: int | None = Field(default=None, ge=1)
    evidence: TrialEvidence
    cells: list[ScoreLocation] = Field(min_length=1)


class TrialManifest(BaseModel):
    paper: str = Field(pattern=r"^\d{4}\.\d{5}$")
    reviews: list[TrialReview] = Field(min_length=1)


def _registered_paper(ctx: Context, paper_id: str) -> ingest.Paper:
    pdf = ctx.root / "papers" / f"{paper_id}.pdf"
    paper = ingest.Paper(pdf, ingest.sha256_of(pdf.read_bytes()))
    registered = ctx.lake.con.execute(
        "SELECT media FROM papers WHERE arxiv_id = ?", [paper_id],
    ).fetchall()
    if registered != [(paper.sha256,)]:
        raise ValueError(f"Ingest the registered version of {paper_id} first.")
    return paper


def replay(ctx: Context, source: Path, *, apply: bool = False) -> list[str]:
    manifest = TrialManifest.model_validate_json(source.read_text())
    paper = _registered_paper(ctx, manifest.paper)
    results = ctx.lake.con.execute(
        """SELECT iri, trials, trials_reported, evidence FROM results
           WHERE EXISTS (
               SELECT 1 FROM json_each(results.evidence) AS ref
               WHERE json_extract_string(ref.value, '$.sha256') = ?
           )""",
        [paper.sha256],
    ).fetchall()
    cells = {}
    for iri, count, reported, stored in results:
        evidence = json.loads(stored)
        for ref in evidence:
            if ref["sha256"] == paper.sha256 and "page" in ref and "bbox" in ref:
                key = (ref["page"], ref.get("value"), ref.get("quote"), tuple(ref["bbox"]))
                cells.setdefault(key, {})[iri] = (count, reported, evidence)

    rows = {}
    reviewed_counts = {}
    papers = {manifest.paper: paper}
    highlights = {}
    tools = KdbTools(ctx.root)
    for review in manifest.reviews:
        evidence_id = review.evidence.paper or manifest.paper
        if evidence_id not in papers:
            papers[evidence_id] = _registered_paper(ctx, evidence_id)
        evidence_paper = papers[evidence_id]
        quote = Quote(page=review.evidence.page, quote=review.evidence.quote)
        match = tools.find_quote(evidence_id, quote.page, quote.quote)
        if len(match.boxes) != 1:
            raise ValueError(f"Expected one occurrence of the trial quote in {evidence_id} on PDF page {quote.page}.")
        ref = {"sha256": evidence_paper.sha256, "page": quote.page,
               "quote": quote.quote, "bbox": match.boxes[0]}
        allowed_counts = {review.trials}
        if review.previous_trials is not None:
            allowed_counts.add(review.previous_trials)
        for cell in review.cells:
            matches = cells.get((cell.page, cell.value, cell.quote, cell.bbox), {})
            if len(matches) != 1:
                raise ValueError(f"Expected one stored result for PDF page {cell.page} at {cell.bbox}.")
            iri, (count, reported, existing) = next(iter(matches.items()))
            if not reported or count not in allowed_counts:
                raise ValueError(f"{iri} has trials={count}, expected one of {sorted(allowed_counts)}.")
            if reviewed_counts.setdefault(iri, review.trials) != review.trials:
                raise ValueError(f"{iri} has conflicting trial reviews.")
            if ref in existing and count == review.trials:
                continue
            row = rows.setdefault(iri, {"iri": iri, "evidence": []})
            if count != review.trials:
                row["trials"] = review.trials
            if ref not in existing and ref not in row["evidence"]:
                row["evidence"].append(ref)
                highlights.setdefault(evidence_id, {})[(quote.page, quote.quote)] = (quote, ref)

    print(f"{manifest.paper}: {len(rows)} result rows ready for trial-count citations.")
    if not apply or not rows:
        return []

    for evidence_id, facts in highlights.items():
        ingest.highlight_facts(ctx, papers[evidence_id], list(facts.values()))
    written = ingest.save_rows(ctx, "results", rows)
    checked = ingest.check(ctx, written)
    if checked.errors or checked.warnings:
        raise Failed([f"{f.rule} {f.path}: {f.message}" for f in checked.errors + checked.warnings])
    print(f"Added trial-count citations to {len(written)} rows. Validation and grounding passed.")
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    config = lake.find_config()
    try:
        ctx = lake.open_context(config, config.parent / "kdb")
        try:
            replay(ctx, args.manifest, apply=args.apply)
        finally:
            ctx.lake.close()
    except (ValueError, OSError, Failed, lake.LakeError, duckdb.Error) as exc:
        print(f"reviewed trials: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
