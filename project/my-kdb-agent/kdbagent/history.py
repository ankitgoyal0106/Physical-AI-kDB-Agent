"""Local history of completed ask commands and their citations."""

from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import subprocess


@dataclass(frozen=True)
class RunMetadata:
    model: str
    input_tokens: int
    output_tokens: int
    kdb_commit: str | None
    lake_snapshot: int
    citations: list[dict]
    conversation: str


def _path(root: Path) -> Path:
    bundle = root.resolve()
    return bundle.with_name(f"{bundle.name}-history.sqlite3")


def bundle_commit(root: Path) -> str | None:
    """Read the commit of the Git repository containing the kDB bundle."""
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
            capture_output=True, text=True,
        )
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def record(root: Path, question: str, answer: str, analysis_iri: str | None, run: RunMetadata) -> None:
    """Save the rendered answer and the data needed to trace it to this run."""
    with closing(sqlite3.connect(_path(root))) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS questions (
                id INTEGER PRIMARY KEY,
                asked_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                analysis_iri TEXT
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS question_runs (
                question_id INTEGER PRIMARY KEY REFERENCES questions(id),
                model TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                kdb_commit TEXT,
                lake_snapshot INTEGER NOT NULL,
                citations TEXT NOT NULL,
                conversation TEXT NOT NULL
            )
        """)
        question_id = db.execute(
            "INSERT INTO questions (question, answer, analysis_iri) VALUES (?, ?, ?)",
            (question, answer, analysis_iri),
        ).lastrowid
        db.execute("""
            INSERT INTO question_runs (
                question_id, model, input_tokens, output_tokens, kdb_commit,
                lake_snapshot, citations, conversation
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (question_id, run.model, run.input_tokens, run.output_tokens, run.kdb_commit,
              run.lake_snapshot, json.dumps(run.citations, ensure_ascii=False), run.conversation))


def _cites_paper(answer: str, citations: str | None, paper: str) -> bool:
    if citations is not None:
        return any(citation["arxiv_id"] == paper for citation in json.loads(citations))

    # Older entries only have the paper IDs printed on citation lines.
    marker = f" (arXiv:{paper}), PDF page "
    filename_prefix = f"  {paper}.pdf, PDF page "
    return any(
        line.startswith("  ") and not line.startswith("   ")
        and (marker in line or line.startswith(filename_prefix))
        for line in answer.splitlines()
    )


def format_history(root: Path, paper: str | None = None) -> str:
    path = _path(root)
    empty = f"No questions in history cite arXiv:{paper}." if paper else "No questions in history yet."
    if not path.is_file():
        return empty

    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if "questions" not in tables:
            return empty
        if "question_runs" in tables:
            rows = db.execute("""
                SELECT asked_at, question, answer, analysis_iri,
                       model, input_tokens, output_tokens, kdb_commit, lake_snapshot, citations
                FROM questions LEFT JOIN question_runs ON questions.id = question_runs.question_id
                ORDER BY questions.id DESC
            """).fetchall()
        else:
            rows = db.execute("""
                SELECT asked_at, question, answer, analysis_iri, NULL, NULL, NULL, NULL, NULL, NULL
                FROM questions ORDER BY id DESC
            """).fetchall()

    entries = []
    for asked_at, question, answer, analysis_iri, model, input_tokens, output_tokens, commit, snapshot, citations in rows:
        if paper and not _cites_paper(answer, citations, paper):
            continue
        lines = [f"{asked_at}  {question}", answer]
        if model is not None:
            lines.append(f"Model: {model} | Tokens: {input_tokens} input, {output_tokens} output"
                         f" | kDB commit: {commit or 'unavailable'} | Lake snapshot: {snapshot}")
        if analysis_iri:
            lines.append(f"Saved analysis: {analysis_iri}")
        entries.append("\n".join(lines))
    return "\n\n".join(entries) or empty
