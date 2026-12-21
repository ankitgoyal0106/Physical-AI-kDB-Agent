"""Link an explicit correction to the prior claim and the newly saved evidence."""

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Literal

from kdb_tools.actions import Context
from kdb_tools.actions.objects import UpsertObjects, read_row
from kdb_tools.agent import Quote
from kdb_tools.tools import KdbTools
from physical_ai_kdb.rules import EVIDENCE_REF, media_refs
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
RESULT_CLASS = "https://kdb.aegean.ai/vla/classes/result"
CONTESTED_CLASS = "https://kdb.aegean.ai/vla/classes/contested"
CLAIM_CLASSES = {
    RESULT_CLASS, "https://kdb.aegean.ai/vla/classes/model",
    "https://kdb.aegean.ai/vla/classes/dataset", "https://kdb.aegean.ai/vla/classes/trained-on",
}
RESULT_CONDITIONS = ("model", "task", "benchmark", "suite", "embodiment", "perturbation", "trials", "trials_reported")
ARXIV_PDF = re.compile(r"\d{4}\.\d{5}\.pdf")


class Dispute(Quote):
    claim: str = Field(max_length=512, description="Exact prior evidence reference from find_prior_claims")
    table: Literal["models", "datasets", "trained_on", "results"] = Field(
        description="Table of the new extracted fact carrying this exact quote",
    )


class PriorClaim(BaseModel):
    reference: str
    paper: str
    page: int
    evidence_preview: str
    row_title: str
    conditions: dict[str, str | int | bool | None] | None = None


def earlier_paper(old: str, new: str) -> bool:
    if old == new:
        return False
    if ARXIV_PDF.fullmatch(old) and ARXIV_PDF.fullmatch(new):
        return old < new
    return True


def find_prior_claims(ctx: Context, paper: Path, search: str) -> list[PriorClaim]:
    """Return a bounded set of exact evidence references matching a label or phrase."""
    query = search.strip().lower()
    if not query:
        return []
    rows = ctx.lake.con.execute(
        """
        WITH facts AS (
            SELECT iri, title, evidence, NULL::JSON AS conditions FROM models
            UNION ALL SELECT iri, title, evidence, NULL FROM datasets
            UNION ALL SELECT iri, iri, evidence, NULL FROM trained_on
            UNION ALL
            SELECT iri, title, evidence, to_json(struct_pack(
                model := model, metric := metric, task := task, benchmark := benchmark,
                suite := suite, embodiment := embodiment, perturbation := perturbation,
                trials := trials, trials_reported := trials_reported
            )) FROM results
        ), evidence AS (
            SELECT f.iri, f.title, f.conditions, m.name,
                   CAST(entry.key AS INTEGER) AS evidence_index,
                   CAST(json_extract_string(entry.value, '$.page') AS INTEGER) AS page,
                   coalesce(json_extract_string(entry.value, '$.quote'),
                            json_extract_string(entry.value, '$.value')) AS statement
            FROM facts f, LATERAL json_each(f.evidence) entry
            JOIN kdb.media m ON m.sha256 = json_extract_string(entry.value, '$.sha256')
        )
        SELECT iri, title, conditions, name, evidence_index, page, left(statement, 380)
        FROM evidence
        WHERE page IS NOT NULL AND statement IS NOT NULL AND name <> ?
          AND (NOT ? OR NOT regexp_full_match(name, ?) OR name < ?)
          AND (contains(lower(title), ?) OR contains(lower(statement), ?))
        ORDER BY contains(lower(title), ?) DESC, name DESC, iri, evidence_index
        LIMIT 8
        """,
        [paper.name, bool(ARXIV_PDF.fullmatch(paper.name)), ARXIV_PDF.pattern, paper.name, query, query, query],
    ).fetchall()
    return [
        PriorClaim(
            reference=f"{iri}#evidence/{index}", paper=name, page=page,
            evidence_preview=statement, row_title=title,
            conditions=None if conditions is None else json.loads(conditions),
        )
        for iri, title, conditions, name, index, page, statement in rows
    ]


def comparable(old: dict, new: dict) -> bool:
    if RESULT_CLASS not in (old["type"], new["type"]):
        return True
    if old["type"] != new["type"] or old.get("value") == new.get("value"):
        return False
    return (
        str(old.get("metric")).casefold().split() == str(new.get("metric")).casefold().split()
        and all(old.get(field) == new.get(field) for field in RESULT_CONDITIONS)
    )


def write_disputes(
    ctx: Context, paper: Path, sha256: str, disputes: list[Dispute], written: list[str]
) -> list[str]:
    if not disputes:
        return []

    statements = {}
    requested = {(dispute.table, dispute.page, dispute.quote) for dispute in disputes}
    tables = {dispute.table for dispute in disputes}
    for path in written:
        table, iri = path.split("/", 1)
        if table not in tables or (row := read_row(ctx, table, iri)) is None:
            continue
        for index, evidence in enumerate(media_refs(row.get("evidence"))):
            key = (table, evidence.get("page"), evidence.get("quote"))
            if key in requested and evidence.get("sha256") == sha256:
                statements.setdefault(key, []).append((f"{iri}#evidence/{index}", row, evidence))

    tools = KdbTools(ctx.root, ctx=ctx)
    pending = {}
    for dispute in disputes:
        matches = statements.get((dispute.table, dispute.page, dispute.quote), [])
        prior = EVIDENCE_REF.fullmatch(dispute.claim)
        old = tools.get_object(prior["iri"]) if prior else None
        refs = media_refs(old.get("evidence")) if old and old["type"] in CLAIM_CLASSES else []
        index = int(prior["index"]) if prior else len(refs)
        if len(matches) != 1 or index >= len(refs):
            logger.warning("Skipped dispute on page %s: missing or ambiguous evidence reference", dispute.page)
            continue
        reference, new, evidence = matches[0]
        old_sha = refs[index].get("sha256")
        source = ctx.lake.con.execute("SELECT name FROM kdb.media WHERE sha256 = ?", [old_sha]).fetchone()
        if old_sha == sha256 or source is None or not earlier_paper(source[0], paper.name) or not comparable(old, new):
            logger.warning("Skipped dispute on page %s: prior source or result conditions do not match", dispute.page)
            continue

        suffix = hashlib.sha256(dispute.claim.encode()).hexdigest()[:24]
        iri = f"{ctx.iri_base}contested/{suffix}"
        if iri not in pending:
            existing = read_row(ctx, "contested", iri) or {}
            prior_disputes = existing.get("disputed_by") or []
            pending[iri] = {
                "iri": iri, "claim": dispute.claim,
                "disputed_by": json.loads(prior_disputes) if isinstance(prior_disputes, str) else list(prior_disputes),
                "evidence": media_refs(existing.get("evidence")),
            }
        row = pending[iri]
        if reference not in row["disputed_by"]:
            row["disputed_by"].append(reference)
        if evidence not in row["evidence"]:
            row["evidence"].append(evidence)

    if pending:
        UpsertObjects().submit(ctx, {"class_iri": CONTESTED_CLASS, "rows": list(pending.values())})
    return [f"contested/{iri}" for iri in pending]
