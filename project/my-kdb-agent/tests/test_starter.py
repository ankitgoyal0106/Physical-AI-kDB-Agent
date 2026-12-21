"""The starter's plumbing works offline.

A scripted model stands in for the server, and the lake is a local DuckLake catalog with a data
folder, no RustFS. The long test walks the whole flow a student follows: lake init, the term seed,
ingest with a write_rows of the student's kind, the checks, export and restore.
"""

import dataclasses
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
import yaml
from fpdf import FPDF
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelResponse, RetryPromptPart, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from kdb_tools import config, guard
from kdb_tools import ground as G
from kdb_tools import media as M
from kdb_tools import validate as V
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects
from kdb_tools.annotate import highlight
from kdb_tools.export import restore
from kdb_tools.lake import COMPOSE, Lake, load_config, store_for
from kdb_tools.report import Report
from kdb_tools.seed import seed_action
from kdb_tools.tools import KdbTools, ToolInputError
from kdbagent import ask, cli, disputes, history, ingest, reviewed_trials
from kdbagent import lake as KL
from kdbagent.request_guard import SuspectedPromptTruncation


STARTER = Path(__file__).resolve().parents[1]
QUOTE = "OpenVLA is trained on 970k robot episodes."
RESULT_QUOTE = "OpenVLA reaches 53.7 percent success on LIBERO-Long."
TERM_QUOTES = {  # (kind, slug, label): a sentence of the paper that defines the term
    ("tasks", "pick-and-place", "Pick and place"): "The robot picks up an object and places it in a basket.",
    ("benchmarks", "libero", "LIBERO"): "LIBERO is a benchmark for lifelong robot learning.",
    ("benchmarks", "libero-long", "LIBERO-Long"): "LIBERO-Long holds the long-horizon tasks of LIBERO.",
    ("embodiments", "franka-panda", "Franka Panda"): "All experiments use a Franka Panda arm.",
}
ROBOTICS = "https://kdb.aegean.ai/robotics/"
RESULT = "https://kdb.aegean.ai/vla/classes/result"
MODEL = "https://kdb.aegean.ai/vla/classes/model"
TEAM = "team-7"


def scripted(*outputs):
    """A model that returns each output in turn as its final answer, and records the retry prompts it saw."""
    seen = []

    def respond(messages, info: AgentInfo) -> ModelResponse:
        seen.extend(p.content for m in messages for p in m.parts if isinstance(p, RetryPromptPart))
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, outputs[min(respond.calls, len(outputs) - 1)])]
        )

    respond.calls = 0

    def counted(messages, info):
        out = respond(messages, info)
        respond.calls += 1
        return out

    return FunctionModel(counted), seen


@pytest.fixture
def paper(tmp_path):
    """kdb/papers/2406.09246.pdf: one page with the evidence sentences and the term definitions."""
    pdf = FPDF(unit="pt", format="letter")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    for n, line in enumerate([QUOTE, RESULT_QUOTE, *TERM_QUOTES.values()]):
        pdf.text(72, 100 + 20 * n, line)
    path = tmp_path / "project" / "kdb" / "papers" / "2406.09246.pdf"
    path.parent.mkdir(parents=True)
    pdf.output(str(path))
    return path


@pytest.fixture
def project(paper):
    """A student's project folder: kdb.toml copied from the example, and the kDB with one paper."""
    root = paper.parents[2]
    shutil.copyfile(STARTER / "kdb.toml.example", root / "kdb.toml")
    return root


def kdb(project, *args):
    return cli.main(["--config", str(project / "kdb.toml"), "--kdb", str(project / "kdb"), *args])


@pytest.fixture
def initialized(project, tmp_path, monkeypatch):
    """lake init, run from another folder, as a student might."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert kdb(project, "lake", "init", "--team", TEAM) == 0
    return project


@pytest.fixture
def ctx(initialized):
    c = KL.open_context(initialized / "kdb.toml", initialized / "kdb", model="scripted")
    yield c
    c.lake.close()


def action_count(project):
    c = KL.open_context(project / "kdb.toml", project / "kdb")
    try:
        return c.lake.con.execute("SELECT count(*) FROM kdb.action_log").fetchone()[0]
    finally:
        c.lake.close()


# --- the model server ---


def test_config_names_any_openai_compatible_server(tmp_path):
    (tmp_path / "kdb.toml").write_text('base_url = "http://localhost:8000/v1"\nmodel = "qwen3-32b"\ncontext = 32768\n')
    cfg = config.load(tmp_path / "kdb.toml")
    assert cfg.base_url == "http://localhost:8000/v1" and cfg.model == "qwen3-32b" and cfg.context == 32768
    assert config.model_from(cfg).model_name == "qwen3-32b"


def test_the_guard_refuses_a_prompt_the_server_would_cut():
    guard.check("short", context=32768)
    with pytest.raises(guard.PromptTooLong):
        guard.check("word " * 100_000, context=32768)


def test_openrouter_takes_its_key_from_the_environment(tmp_path, monkeypatch):
    (tmp_path / "kdb.toml").write_text(
        'base_url = "https://openrouter.ai/api/v1"\nmodel = "qwen/qwen3-32b:free"\n'
        'api_key_env = "OPENROUTER_API_KEY"\n'
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    cfg = config.load(tmp_path / "kdb.toml")
    assert cfg.api_key == "sk-or-test" and config.model_from(cfg).model_name == "qwen/qwen3-32b:free"
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(config.ConfigError, match="OPENROUTER_API_KEY"):
        config.load(tmp_path / "kdb.toml")


def test_a_key_written_into_the_config_file_is_refused(tmp_path):
    (tmp_path / "kdb.toml").write_text(
        'base_url = "https://openrouter.ai/api/v1"\nmodel = "x"\napi_key = "sk-or-secret"\n'
    )
    with pytest.raises(config.ConfigError, match="api_key_env"):
        config.load(tmp_path / "kdb.toml")


def test_reasoning_effort_reaches_both_agents(tmp_path):
    (tmp_path / "kdb.toml").write_text(
        'base_url = "http://localhost:11434/v1"\nmodel = "gemma4:31b-it-qat"\nreasoning_effort = "none"\n'
    )
    cfg = config.load(tmp_path / "kdb.toml")
    assert config.settings_from(cfg) == {"openai_reasoning_effort": "none"}
    model = scripted({"facts": []})[0]
    assert ask.make_agent(model, settings=config.settings_from(cfg)).model_settings == {
        "openai_reasoning_effort": "none"
    }

    settings = ingest.make_agent(
        model,
        settings=config.settings_from(cfg),
    ).model_settings

    assert settings["openai_reasoning_effort"] == "none"
    assert settings["max_tokens"] == 8192


def test_without_reasoning_effort_nothing_is_sent(tmp_path):
    (tmp_path / "kdb.toml").write_text('base_url = "http://localhost:11434/v1"\nmodel = "m"\n')
    assert config.settings_from(config.load(tmp_path / "kdb.toml")) == {}


# --- lake init ---


def test_lake_init_leaves_a_lake_you_can_use_at_once(initialized):
    assert config.load(initialized / "kdb.toml").model  # the model settings are still there
    cfg = load_config(initialized / "kdb.toml")
    assert cfg.team == TEAM and cfg.iri_base == f"https://data.aegean.ai/vla/{TEAM}/"
    assert not cfg.data_path.startswith("s3://") and cfg.catalog == initialized / "lake" / "catalog.ducklake"
    assert (
        'catalog = "lake/catalog.ducklake"' in (initialized / "kdb.toml").read_text()
    )  # relative: the folder can move
    assert (initialized / "compose.yml").read_text() == COMPOSE.read_text()
    lake = Lake.open(cfg)
    try:
        tables = {
            t
            for (t,) in lake.con.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_catalog = 'lake' AND table_schema = 'main'"
            ).fetchall()
        }
        report = V.validate(initialized / "kdb", lake=lake)
    finally:
        lake.close()
    assert {"papers", "models", "datasets", "trained_on", "results", "contested", "computations", "analyses"} <= tables
    assert report.findings == []


def test_lake_init_is_safe_to_run_again(initialized):
    log = (initialized / "kdb" / "log.md").read_text()
    before = action_count(initialized)
    assert kdb(initialized, "lake", "init", "--team", TEAM) == 0
    assert action_count(initialized) == before and (initialized / "kdb" / "log.md").read_text() == log


def test_lake_init_seeds_the_vla_classes_active_and_only_a_person_changes_them(initialized):
    """lake init runs as you, so it may create active classes and bind them. After that an agent may
    write rows but not change a class: adding a column to a table is for a person."""
    import physical_ai_kdb
    from kdb_tools.actions import Failed
    from kdb_tools.tools import NEEDS_A_PERSON

    person = KL.open_context(initialized / "kdb.toml", initialized / "kdb")
    try:
        mine = KdbTools(person.root, [], person)
        assert {
            c["iri"]: c["status"] for c in mine.list_classes() if c["iri"] in physical_ai_kdb.bindings()
        } == dict.fromkeys(physical_ai_kdb.bindings(), "active")
        binding = physical_ai_kdb.bindings()[MODEL]
        wider = dict(
            binding, columns=dict(binding["columns"], notes="https://kdb.aegean.ai/core/properties/description")
        )
        agent = KdbTools(person.root, [], dataclasses.replace(person, model="scripted"))
        with pytest.raises(Failed) as e:
            agent.submit("BindTable", {"class_iri": MODEL, "binding": wider})
        assert e.value.messages == [NEEDS_A_PERSON]
        assert mine.submit("BindTable", {"class_iri": MODEL, "binding": wider})["action_id"]
        assert "notes" in mine.get_class(MODEL)["binding"]["columns"]
    finally:
        person.lake.close()


def test_rerunning_lake_init_keeps_a_binding_a_person_extended(initialized):
    import physical_ai_kdb

    person = KL.open_context(initialized / "kdb.toml", initialized / "kdb")
    try:
        binding = physical_ai_kdb.bindings()[MODEL]
        wider = dict(
            binding, columns=dict(binding["columns"], notes="https://kdb.aegean.ai/core/properties/description")
        )
        KdbTools(person.root, [], person).submit("BindTable", {"class_iri": MODEL, "binding": wider})
    finally:
        person.lake.close()
    before = action_count(initialized)
    assert kdb(initialized, "lake", "init", "--team", TEAM) == 0
    assert action_count(initialized) == before
    person = KL.open_context(initialized / "kdb.toml", initialized / "kdb")
    try:
        assert "notes" in KdbTools(person.root, [], person).get_class(MODEL)["binding"]["columns"]
    finally:
        person.lake.close()


def test_lake_init_refuses_another_team_for_the_same_lake(initialized, capsys):
    assert kdb(initialized, "lake", "init", "--team", "team-8") == 1
    assert TEAM in capsys.readouterr().err


def test_lake_init_refuses_a_team_that_cannot_be_part_of_an_iri(project, capsys):
    assert kdb(project, "lake", "init", "--team", "Team 7") == 1
    assert "team" in capsys.readouterr().err


def test_the_example_config_holds_no_secret_and_nothing_reads_cloud_keys():
    live = [ln.split("#", 1)[0].strip() for ln in (STARTER / "kdb.toml.example").read_text().splitlines()]
    assert not any(ln.startswith(("key =", "secret =", "api_key =")) for ln in live)
    code = "".join(p.read_text() for p in (STARTER / "kdbagent").glob("*.py"))
    assert not any(word in code for word in ("R2_", "AWS_", "CLOUDFLARE"))


def test_commands_need_a_lake_first(project, capsys):
    assert kdb(project, "export", str(project / "out")) == 1
    assert "kdb lake init" in capsys.readouterr().err


# --- ingest ---


def test_the_ingest_agent_sends_back_a_quote_that_is_not_on_the_page(paper):
    good = {
        "entity": "OpenVLA",
        "kind": "model",
        "sentence": "OpenVLA was trained on 970k episodes.",
        "quote": QUOTE,
        "page": 1,
    }
    bad = dict(good, quote="OpenVLA is trained on one million episodes.")
    model, seen = scripted({"facts": [good, bad]}, {"facts": [good]})
    out = ingest.extract(ingest.make_agent(model), paper, [1], "PAPER text")
    assert [f.quote for f in out.facts] == [QUOTE]
    assert any("one million" in str(s) for s in seen)


def test_ingest_retries_unsupported_legacy_fact_kinds(paper):
    model, seen = scripted(
        {"facts": [{
            "entity": "LIBERO", "kind": "benchmark",
            "sentence": "LIBERO is a benchmark.", "quote": TERM_QUOTES[("benchmarks", "libero", "LIBERO")],
            "page": 1,
        }]},
        {"results": [{
            "model": "OpenVLA", "value": 53.7, "metric": "success rate",
            "benchmark": "LIBERO", "suite": "LIBERO-Long", "quote": RESULT_QUOTE, "page": 1,
        }]},
    )
    out = ingest.extract(ingest.make_agent(model), paper, [1], "Extract supported facts.")
    assert not out.facts
    assert [fact.benchmark for fact in out.results] == ["LIBERO"]
    assert any("facts" in str(message) and "kind" in str(message) for message in seen)


def test_the_ingest_agent_can_look_quotes_up_itself(paper):
    calls = []

    def respond(messages, info):
        names = {tool.name for tool in info.function_tools}
        assert {"find_quote", "find_value", "find_cell", "check_pages"} <= names
        calls.append(1)
        if len(calls) > 1:
            result = next(part.content for part in messages[-1].parts if isinstance(part, ToolReturnPart))
            if len(calls) <= 4:
                assert not result.found and "outside this chunk" in result.note
            else:
                assert result.found
                return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {
                    "models": [{"name": "OpenVLA", "quote": QUOTE, "page": 1}],
                })])
        page = 37 if len(calls) <= 3 else 1
        return ModelResponse(parts=[ToolCallPart("find_quote", {"page": page, "text": QUOTE})])

    agent = ingest.make_agent(FunctionModel(respond), root=paper.parents[1])
    facts = ingest.extract(agent, paper, [1], "Find grounded facts.")
    assert [fact.quote for fact in facts.models] == [QUOTE]
    assert len(calls) == 5


def test_ingest_ends_lookup_phase_and_retries_final_output(paper):
    offered_tools = []

    def respond(messages, info):
        names = {tool.name for tool in info.function_tools}
        offered_tools.append(names)
        if names:
            return ModelResponse(parts=[ToolCallPart(
                "find_pdf_values", {"page": 1, "values": ["53.7"]},
            )])

        saw_retry = any(
            isinstance(part, RetryPromptPart)
            for message in messages for part in message.parts
        )
        return ModelResponse(parts=[ToolCallPart(
            info.output_tools[0].name,
            {"models": [{"name": "OpenVLA", "page": 1, "quote": QUOTE if saw_retry else "Missing quote."}]},
        )])

    agent = ingest.make_agent(FunctionModel(respond), root=paper.parents[1])
    facts = ingest.extract(agent, paper, [1], "Extract facts and verify evidence.")

    assert [fact.quote for fact in facts.models] == [QUOTE]
    assert len(offered_tools) == ingest.LOOKUP_REQUEST_LIMIT + 2
    assert all("find_pdf_values" in names for names in offered_tools[:-2])
    assert offered_tools[-2:] == [set(), set()]


def test_ingest_cli_resumes_after_a_failed_chunk(initialized, paper, monkeypatch, capsys):
    second_quote = "DiT-A uses a diffusion transformer."
    doc = FPDF()
    for line in (QUOTE, "Methods", "Experiments", second_quote):
        doc.add_page()
        doc.set_font("Helvetica", size=12)
        doc.text(10, 20, line)
    doc.output(str(paper))

    calls = []
    fail_second_chunk = True

    def respond(messages, info):
        second_chunk = any("=== page 4 ===" in str(part) for message in messages for part in message.parts)
        calls.append(4 if second_chunk else 1)
        if second_chunk and fail_second_chunk:
            raise UsageLimitExceeded("Test extraction failure")
        fact = (
            {"name": "DiT-A", "page": 4, "quote": second_quote} if second_chunk
            else {"name": "OpenVLA", "page": 1, "quote": QUOTE}
        )
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"models": [fact]})])

    monkeypatch.setattr(config, "model_from", lambda cfg: FunctionModel(respond))
    checkpoints = initialized / "checkpoints"
    args = ("ingest", str(paper), "--checkpoint-dir", str(checkpoints))
    assert kdb(initialized, *args) == 1
    assert calls == [1, 4]
    assert len(list(checkpoints.rglob("*.json"))) == 1
    assert "Test extraction failure" in capsys.readouterr().err

    fail_second_chunk = False
    assert kdb(initialized, *args) == 0
    assert calls == [1, 4, 4]
    assert "Pages 1-3: reusing saved extraction" in capsys.readouterr().err
    assert len(list(checkpoints.rglob("*.json"))) == 2

    ctx = KL.open_context(initialized / "kdb.toml", initialized / "kdb")
    try:
        assert ctx.lake.con.execute("SELECT title FROM models ORDER BY title").fetchall() == [
            ("DiT-A",), ("OpenVLA",),
        ]
    finally:
        ctx.lake.close()


def test_ingest_can_look_up_multiple_pdf_values_in_one_call(paper):
    root = paper.parents[1]
    tools = KdbTools(root)
    requests = []

    def respond(messages, info):
        requests.append(1)
        if len(requests) == 1:
            return ModelResponse(parts=[ToolCallPart(
                "find_pdf_values", {"page": 1, "values": ["53.7", "970", "53.7"]},
            )])

        result = next(part.content for part in messages[-1].parts if isinstance(part, ToolReturnPart))
        assert set(result) == {"53.7", "970"}
        for value, match in result.items():
            boxes = tools.find_value(paper.stem, 1, value).boxes
            assert boxes
            assert match == {"boxes": boxes, "total_matches": len(boxes)}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"results": []})])

    agent = ingest.make_agent(FunctionModel(respond), root=root)
    ingest.extract(agent, paper, [1], "Extract result values.")
    assert len(requests) == 2


def test_ingest_loads_condition_labels_from_the_ontology(paper):
    root = paper.parents[1]
    terms = {
        "robotics/tasks": ("result task", "Cabinet opening"),
        "robotics/benchmarks": ("result benchmark or suite", "Cabinet Suite"),
        "robotics/embodiments": ("result embodiment", "Fixture robot"),
        "robotics/perturbations": ("result perturbation", "Camera shift"),
        "vla-datasets/collection": ("dataset collection", "Fixture demonstrations"),
        "datasets/roles": ("training role", "Fixture training role"),
        "vla-datasets/roles": ("training role", "Fixture VLA role"),
    }
    for folder, (_, label) in terms.items():
        directory = root / "ontology" / folder
        directory.mkdir(parents=True)
        (directory / "term.md").write_text(
            f"---\ntype: Term\npref_label: {label}\n---\n", encoding="utf-8"
        )

    def respond(messages, info):
        instructions = info.instructions or ""
        for field, label in terms.values():
            assert any(
                line.startswith(f"Seeded {field} labels: ") and label in line
                for line in instructions.splitlines()
            )
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"results": []})])

    agent = ingest.make_agent(FunctionModel(respond), root=root)
    ingest.extract(agent, paper, [1], "Extract results.")

FACT = {
    "entity": "OpenVLA",
    "kind": "model",
    "sentence": "OpenVLA reaches 53.7% on LIBERO-Long.",
    "quote": RESULT_QUOTE,
    "page": 1,
}


def test_ingest_registers_paper_and_writes_model(ctx, paper):
    agent = ingest.make_agent(scripted({"facts": [FACT]})[0])

    done = ingest.ingest(ctx, paper, agent, context=32768)

    # Verify the PDF was registered.
    row = M.lookup(ctx.lake, M.sha256_of(paper.read_bytes()))

    assert row["origin"] == "https://arxiv.org/abs/2406.09246"
    assert ctx.store.exists(row["object_key"])

    # Verify the model was written.
    iri = ctx.iri_base + "models/openvla"

    assert done.rows == [f"models/{iri}"]

    saved = ctx.lake.con.execute(
        "SELECT title FROM models WHERE iri = ?",
        [iri],
    ).fetchone()

    assert saved == ("OpenVLA",)
    assert done.checked.errors == []


def test_ingest_grounds_one_occurrence_of_a_repeated_quote(ctx, paper):
    pdf = FPDF(unit="pt", format="letter")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    pdf.text(72, 100, RESULT_QUOTE)
    pdf.text(72, 300, RESULT_QUOTE)
    pdf.output(str(paper))

    matches = KdbTools(ctx.root).find_quote(paper.stem, 1, RESULT_QUOTE).boxes
    assert len(matches) == 2

    agent = ingest.make_agent(scripted({"facts": [FACT]})[0])
    done = ingest.ingest(ctx, paper, agent, context=32768)

    iri = ctx.iri_base + "models/openvla"
    saved = ctx.lake.con.execute(
        "SELECT CAST(json_extract(evidence, '$[0].bbox') AS DOUBLE[]) FROM models WHERE iri = ?",
        [iri],
    ).fetchone()
    assert saved == (matches[0],)
    assert done.checked.errors == []


def seed_robotics_terms(ctx):
    """What okf-seed does with the papers of the library, here for four terms of this test's paper."""
    spec = {
        "domain": "robotics",
        "base_iri": ROBOTICS,
        "title": "Robotics",
        "description": "Test terms.",
        "papers": {"kim": "2406.09246"},
        "terms": [
            {
                "slug": slug,
                "kind": kind,
                "pref_label": label,
                "scope": [{"text": f"{label} is a term.", "quote": {"paper": "kim", "page": 1, "text": quote}}],
            }
            for (kind, slug, label), quote in TERM_QUOTES.items()
        ],
    }
    report = Report("test", extra={"written": [], "terms": 0, "types": 0})
    seed_action(ctx, "robotics", spec, report)
    assert report.findings == []


def write_rows(ctx, paper, facts):
    """A student's write_rows, cut down to one Result row: highlight, register the copy, dry run, submit."""
    fact = facts[0]
    match = KdbTools(ctx.root).find_quote(paper.arxiv_id, fact.page, fact.quote)
    bbox = [
        min(b[0] for b in match.boxes),
        min(b[1] for b in match.boxes),
        max(b[2] for b in match.boxes),
        max(b[3] for b in match.boxes),
    ]
    marked = ctx.root / "annotated" / paper.pdf.name
    assert highlight(paper.pdf, marked, [(fact.page, fact.quote, "result-1", bbox)]) == [True]
    RegisterMedia().submit(
        ctx, {"path": f"annotated/{paper.pdf.name}", "origin": "highlights by kdb ingest", "annotates": paper.sha256}
    )
    iri = ctx.iri_base + "results/openvla-libero-long"
    row = {
        "iri": iri,
        "title": "OpenVLA on LIBERO-Long",
        "task": ROBOTICS + "tasks/pick-and-place",
        "benchmark": ROBOTICS + "benchmarks/libero",
        "suite": ROBOTICS + "benchmarks/libero-long",
        "embodiment": ROBOTICS + "embodiments/franka-panda",
        "trials_reported": False,
        "value": 53.7,
        "metric": "success rate",
        "evidence": [{"sha256": paper.sha256, "page": fact.page, "bbox": bbox, "quote": fact.quote}],
    }
    params = {"class_iri": RESULT, "rows": [row]}
    plan = UpsertObjects().dry_run(ctx, params)
    assert [r.op for r in plan.row_edits] == ["insert"]
    UpsertObjects().submit(ctx, params, plan)
    return [f"results/{iri}"]


def test_ingest_then_the_checks_then_export_and_restore(ctx, paper, initialized, monkeypatch, tmp_path):
    seed_robotics_terms(ctx)
    monkeypatch.setattr(ingest, "write_rows", write_rows)
    done = ingest.ingest(ctx, paper, ingest.make_agent(scripted({"facts": [FACT]})[0]), context=32768)
    assert [f.quote for f in done.facts] == [RESULT_QUOTE]
    assert done.rows == [f"results/{ctx.iri_base}results/openvla-libero-long"]
    assert done.checked.errors == [] and done.checked.warnings == []

    root = initialized / "kdb"
    assert V.validate(root, lake=ctx.lake).findings == []
    grounded = G.ground(root, lake=ctx.lake, store=ctx.store)
    assert grounded.findings == [] and grounded.extra["checked"] >= 5  # four term quotes and the row's evidence
    ctx.lake.close()
    assert V.main([str(root)]) == 0  # okf-validate and okf-ground find kdb.toml above the kDB
    assert G.main([str(root)]) == 0

    out = tmp_path / "drive"
    assert kdb(initialized, "export", str(out)) == 0
    [export] = list(out.iterdir())
    cfg = restore(export, tmp_path / "restored")
    lake = Lake.open(cfg)
    try:
        assert lake.con.execute("SELECT value FROM results").fetchall() == [(53.7,)]
        assert lake.con.execute("SELECT count(*) FROM kdb.media").fetchone()[0] == 2
        assert all(
            store_for(cfg).exists(k) for (k,) in lake.con.execute("SELECT object_key FROM kdb.media").fetchall()
        )
    finally:
        lake.close()
    ctx.lake = Lake.open(load_config(initialized / "kdb.toml"))  # for the fixture to close


def test_kdb_ingest_cli_succeeds(initialized, paper, monkeypatch, capsys):
    monkeypatch.setattr(
        config,
        "model_from",
        lambda cfg: scripted({"facts": [FACT]})[0],
    )

    # The CLI should now succeed because write_rows is implemented.
    assert kdb(initialized, "ingest", str(paper)) == 0

    output = capsys.readouterr().out

    assert "1 facts" in output
    assert "1 rows written" in output
    assert "Results: 0 candidates, 0 rows written" in output


# --- ask ---


def test_the_ask_agent_reads_rows_not_pages():
    agent = ask.make_agent(scripted({"answerable": False})[0])
    names = {name for ts in agent.toolsets for name in getattr(ts, "tools", {})}
    assert {"query_objects", "get_object"} <= names and not {"list_pages", "read_page"} & names


def test_ask_search_results_by_paper_returns_matching_evidence_indexes(ctx, paper):
    seed_robotics_terms(ctx)
    other_pdf = paper.with_name("2310.08864.pdf")
    other_pdf.write_bytes(paper.read_bytes() + b"\n")
    first = ingest.register(ctx, paper)
    second = ingest.register(ctx, other_pdf)
    ingest.write_paper_row(ctx, first, "First benchmark paper")
    ingest.write_paper_row(ctx, second, "Second benchmark paper")
    model = ctx.iri_base + "models/openvla"
    UpsertObjects().submit(ctx, {"class_iri": MODEL, "rows": [{"iri": model, "title": "OpenVLA"}]})

    bbox, = KdbTools(ctx.root).find_value(first.arxiv_id, 1, "53.7").boxes
    cite_first = {"sha256": first.sha256, "page": 1, "bbox": bbox, "value": "53.7"}
    cite_second = {**cite_first, "sha256": second.sha256}
    row = {
        "model": model,
        "task": ROBOTICS + "tasks/pick-and-place",
        "benchmark": ROBOTICS + "benchmarks/libero",
        "suite": ROBOTICS + "benchmarks/libero-long",
        "embodiment": ROBOTICS + "embodiments/franka-panda",
        "trials_reported": False,
        "metric": "success rate",
        "value": 53.7,
    }
    target = ctx.iri_base + "results/b"
    UpsertObjects().submit(ctx, {"class_iri": RESULT, "rows": [
        {**row, "iri": ctx.iri_base + "results/a", "title": "First paper score", "evidence": [cite_first]},
        {**row, "iri": target, "title": "Score with two sources", "evidence": [cite_first, cite_second]},
        {**row, "iri": ctx.iri_base + "results/c", "title": "Another score", "evidence": [cite_second]},
    ]})

    def respond(messages, info):
        output = next((part for part in messages[-1].parts if isinstance(part, ToolReturnPart)), None)
        if output is None:
            return ModelResponse(parts=[ToolCallPart("search_results", {
                "model": "OpenVLA", "paper": "second benchmark", "limit": 1,
            })])
        assert output.content["more"] is True
        assert output.content["paper"] == "2310.08864"
        found, = output.content["rows"]
        assert found["iri"] == target
        assert found["evidence"] == [{"index": 1, "arxiv_id": "2310.08864", "page": 1, "value": "53.7"}]
        claim = {"text": "OpenVLA scored 53.7%.", "object": target, "evidence": [1]}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answerable": True, "claims": [claim]})])

    run = ask.run_answer(ask.make_agent(FunctionModel(respond)), ctx, "What score did the second benchmark paper report?")
    assert run.output.claims[0].evidence == [1]
    assert run.usage.requests == 2
    assert "arXiv:2310.08864" in ask.format_answer(run.output, ctx)
    assert ask._paper_source(ctx, "arXiv:2310.08864") == (second.arxiv_id, second.sha256)
    assert ask._paper_source(ctx, "A missing paper") is None
    with pytest.raises(ToolInputError, match="matches multiple"):
        ask._paper_source(ctx, "benchmark paper")


def test_ask_search_results_resolves_robot_and_task_aliases_and_narrower_terms(ctx, paper):
    shutil.copytree(
        STARTER / "kdb" / "ontology" / "robotics",
        ctx.root / "ontology" / "robotics",
        dirs_exist_ok=True,
    )
    source = ingest.register(ctx, paper)
    ingest.write_paper_row(ctx, source, "A benchmark paper")
    model = ctx.iri_base + "models/openvla"
    UpsertObjects().submit(ctx, {"class_iri": MODEL, "rows": [{"iri": model, "title": "OpenVLA"}]})
    bbox, = KdbTools(ctx.root).find_value(source.arxiv_id, 1, "53.7").boxes
    evidence = [{"sha256": source.sha256, "page": 1, "bbox": bbox, "value": "53.7"}]
    row = {
        "model": model,
        "benchmark": ROBOTICS + "benchmarks/libero",
        "suite": ROBOTICS + "benchmarks/libero-long",
        "trials_reported": False,
        "metric": "success rate",
        "value": 53.7,
        "evidence": evidence,
    }
    findings = [
        ("widowx-pushing", "widowx-250", "pushing"),
        ("google-stacking", "google-robot", "stacking"),
        ("widowx-stacking", "widowx-250", "stacking"),
    ]
    UpsertObjects().submit(ctx, {"class_iri": RESULT, "rows": [
        {**row, "iri": ctx.iri_base + "results/" + key, "title": key,
         "embodiment": ROBOTICS + "embodiments/" + robot, "task": ROBOTICS + "tasks/" + task}
        for key, robot, task in findings
    ]})

    def respond(messages, info):
        returned = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if not returned:
            return ModelResponse(parts=[
                ToolCallPart("search_results", {"task": "block stacking", "robot": "WidowX"}),
                ToolCallPart("search_results", {"task": "robot manipulation", "robot": "WidowX"}),
                ToolCallPart("search_results", {"robot": "RT-1 robot"}),
            ])
        assert len(returned) == 3
        rows = [part.content["rows"] for part in returned]
        assert [[r["title"] for r in found] for found in rows] == [
            ["widowx-stacking"], ["widowx-pushing", "widowx-stacking"], ["google-stacking"],
        ]
        result = rows[0][0]
        assert result["evidence"] == [{"index": 0, "arxiv_id": "2406.09246", "page": 1, "value": "53.7"}]
        claim = {"text": "The WidowX stacking score is 53.7%.", "object": result["iri"], "evidence": [0]}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answerable": True, "claims": [claim]})])

    run = ask.run_answer(ask.make_agent(FunctionModel(respond)), ctx, "How did OpenVLA stack blocks on WidowX?")
    assert run.output.answerable
    assert run.usage.requests == 2


def test_ask_retries_scores_with_missing_or_wrong_support(ctx, monkeypatch):
    iri = ctx.iri_base + "results/rt-1-x"
    row = {
        "iri": iri, "type": RESULT, "value": 73.0, "metric": "Success rate",
        "embodiment": ROBOTICS + "embodiments/widowx-250",
        "evidence": [{"value": "73"}, {"quote": "The evaluation used a WidowX 250."}],
    }
    monkeypatch.setattr(KdbTools, "get_object", lambda self, key: row if key == iri else None)
    examples = [
        ("RT-1-X scored 73% and 29.4%.", [0]),
        ("RT-1-X scored 73%.", [1]),
        ("RT-1-X achieved a success rate of 73.", [0]),
        ("RT-1-X scored 73% on WidowX 250 on six skills in Table 2 of arXiv:2310.08864.", [0]),
    ]
    outputs = [{"answerable": True, "claims": [{"text": text, "object": iri, "evidence": entries}]}
               for text, entries in examples]
    model, retries = scripted(*outputs)
    run = ask.run_answer(ask.make_agent(model, retries=3), ctx, "What did the six-skills evaluation report?")
    assert run.output.claims[0].text == examples[-1][0]
    assert run.usage.requests == 4
    multiple, wrong_citation, missing_unit = dict.fromkeys(retries)
    assert "separate claims" in multiple
    assert "Select the evidence entry" in wrong_citation
    assert "73%, with its percent unit" in missing_unit


def test_ask_serializes_batched_lake_reads(ctx, monkeypatch):
    query_objects = KdbTools.query_objects

    def slow_query(tools, *args):
        # Keep DuckDB busy while the tools from the same model response are scheduled.
        tools.ctx.lake.con.execute("SELECT sum(sin(i)) FROM range(10000000) AS numbers(i)").fetchall()
        return query_objects(tools, *args)

    monkeypatch.setattr(KdbTools, "query_objects", slow_query)

    def respond(messages, info):
        returned = [part for part in messages[-1].parts if isinstance(part, ToolReturnPart)]
        if not returned:
            return ModelResponse(parts=[
                ToolCallPart("query_objects", {"class_iri": MODEL}),
                ToolCallPart("query_objects", {"class_iri": RESULT}),
            ])
        assert len(returned) == 2
        assert all(part.content == {"rows": [], "more": False} for part in returned)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answerable": False})])

    assert not ask.answer(ask.make_agent(FunctionModel(respond)), ctx, "Are there any test rows?").answerable


@pytest.mark.parametrize(
    ("input_tokens", "should_abort"),
    [(6500, False), (4300, False), (900, True), (0, False)],
    ids=["normal", "estimator-variance", "truncated", "usage-omitted"],
)
def test_ask_checks_reported_prompt_usage(ctx, input_tokens, should_abort):
    prompt = "Please consider this sample of ordinary text. " * 500

    def respond(messages, info):
        if not any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            return ModelResponse(
                parts=[ToolCallPart("list_classes", {})],
                provider_name="openai",
                usage=RequestUsage(input_tokens=6500, output_tokens=8),
            )
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, {"answerable": False})],
            provider_name="openai",
            usage=RequestUsage(input_tokens=input_tokens, output_tokens=8),
        )

    agent = ask.make_agent(FunctionModel(respond))
    if should_abort:
        with pytest.raises(SuspectedPromptTruncation, match=r"reported 900 input tokens"):
            ask.answer(agent, ctx, prompt)
    else:
        assert ask.answer(agent, ctx, prompt).answerable is False


def test_ingest_aborts_when_server_reports_truncated_prompt(paper):
    prompt = "A paragraph of extracted robotics evidence. " * 500

    def respond(messages, info):
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, {})],
            provider_name="openai",
            usage=RequestUsage(input_tokens=900, output_tokens=8),
        )

    with pytest.raises(SuspectedPromptTruncation, match="prompt may have been truncated"):
        ingest.extract(ingest.make_agent(FunctionModel(respond)), paper, [1], prompt)


def test_ask_rejects_oversized_tool_response_before_next_request(initialized, monkeypatch, capsys):
    path = initialized / "kdb.toml"
    path.write_text(path.read_text().replace("context = 32768", "context = 4096", 1))
    calls = []

    def respond(messages, info):
        calls.append(1)
        if len(calls) == 1:
            return ModelResponse(parts=[ToolCallPart("list_classes", {})])
        pytest.fail("The oversized follow-up request reached the model")

    monkeypatch.setattr(config, "model_from", lambda cfg: FunctionModel(respond))
    monkeypatch.setattr(KdbTools, "list_classes", lambda self: [{"description": "evidence " * 2500}])

    assert kdb(initialized, "ask", "What is the result?") == 1
    assert calls == [1]
    assert "more than the 3072 that fit a 4096-token context" in capsys.readouterr().err


def test_ask_compacts_old_lookups_but_keeps_cited_evidence(ctx, monkeypatch):
    iri = ctx.iri_base + "models/openvla"
    row = {"iri": iri, "title": "OpenVLA", "description": "description " * 1000,
           "evidence": [{"page": 1, "quote": QUOTE}]}
    monkeypatch.setattr(KdbTools, "query_objects", lambda self, *args: [row] * 9)
    monkeypatch.setattr(KdbTools, "get_object", lambda self, iri: row)
    compacted = []

    def respond(messages, info):
        returns = [part for msg in messages for part in msg.parts if isinstance(part, ToolReturnPart)]
        if not returns:
            return ModelResponse(parts=[ToolCallPart("get_object", {"iri": iri})])
        citation, *lookups = returns
        assert citation.content["evidence"] == [{"index": 0, "page": 1, "quote": QUOTE}]
        if lookups:
            assert "description" in lookups[-1].content["rows"][0]
            for lookup in lookups[:-1]:
                if "note" in lookup.content:
                    assert lookup.content["more"]
                    assert lookup.content["rows"][0] == {"iri": iri, "title": "OpenVLA", "evidence_count": 1}
                    compacted.append(lookup.tool_call_id)
        if len(lookups) < 4:
            return ModelResponse(parts=[ToolCallPart("query_objects", {"class_iri": MODEL, "limit": 8})])
        claim = {"text": "OpenVLA trained on 970k episodes.", "object": iri, "evidence": [0]}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answerable": True, "claims": [claim]})])

    answer = ask.answer(ask.make_agent(FunctionModel(respond)), ctx, "What did OpenVLA train on?", context=6144)
    assert compacted
    assert answer.claims[0].evidence == [0]


def test_ask_tool_responses_bound_rows_and_keep_evidence_indexes(ctx, monkeypatch):
    iri = ctx.iri_base + "models/openvla"
    quote = "evidence " * 1000
    refs = [{"page": page, "quote": quote} for page in range(1, 101)]
    row = {"iri": iri, "title": "OpenVLA", "description": quote, "evidence": refs}
    monkeypatch.setattr(KdbTools, "query_objects", lambda self, *args: [row] * 9)
    monkeypatch.setattr(KdbTools, "get_object", lambda self, iri: row)

    def respond(messages, info):
        tool = next((part for part in messages[-1].parts if isinstance(part, ToolReturnPart)), None)
        if tool is None:
            return ModelResponse(parts=[ToolCallPart("query_objects", {"class_iri": MODEL, "limit": 8})])
        if tool.tool_name == "query_objects":
            assert tool.content["more"]
            assert len(tool.content["rows"]) == 8
            assert all("evidence" not in item for item in tool.content["rows"])
            assert len(tool.content["rows"][0]["description"]) <= 401
            return ModelResponse(parts=[ToolCallPart("get_object", {"iri": iri, "evidence_offset": 9})])
        assert tool.content["evidence_count"] == 100
        assert [ref["index"] for ref in tool.content["evidence"]] == list(range(9, 15))
        assert tool.content["next_evidence_offset"] == 15
        assert len(tool.content["evidence"][0]["quote"]) <= 401
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answerable": False})])

    assert not ask.answer(ask.make_agent(FunctionModel(respond)), ctx, "What was the result?").answerable


def test_the_ask_agent_sends_back_evidence_that_is_not_on_the_row(ctx, paper):
    RegisterMedia().submit(ctx, {"path": "papers/2406.09246.pdf", "origin": "https://arxiv.org/abs/2406.09246"})
    sha = M.sha256_of(paper.read_bytes())
    iri = ctx.iri_base + "models/openvla"
    UpsertObjects().submit(
        ctx,
        {
            "class_iri": MODEL,
            "rows": [
                {
                    "iri": iri,
                    "title": "OpenVLA",
                    "evidence": [{"sha256": sha, "page": 1, "bbox": [72, 680, 300, 694], "quote": QUOTE}],
                }
            ],
        },
    )
    claim = {"text": "OpenVLA was trained on 970k episodes.", "object": iri, "evidence": [0]}
    model, seen = scripted(
        {"answerable": True, "claims": [dict(claim, evidence=[3])]},
        {"answerable": True, "claims": [dict(claim, object=ctx.iri_base + "models/made-up")]},
        {"answerable": True, "claims": [claim]},
    )
    answer = ask.answer(ask.make_agent(model, retries=3), ctx, "What was OpenVLA trained on?")
    assert answer.claims[0].evidence == [0]
    assert any("evidence[3]" in str(s) for s in seen) and any("made-up" in str(s) for s in seen)


def test_ask_cli_displays_sources_for_the_selected_evidence(initialized, paper, monkeypatch, capsys):
    from base64 import b64encode
    import json
    from urllib.parse import unquote, urlsplit

    import pdfplumber
    from kdbagent import citation_view

    with pdfplumber.open(paper) as document:
        quote_box, = ingest.find_pdf_boxes(document.pages[0], QUOTE)
        value_box, = ingest.find_pdf_boxes(document.pages[0], "53.7")

    ctx = KL.open_context(initialized / "kdb.toml", initialized / "kdb")
    try:
        source = ingest.register(ctx, paper)
        ingest.write_paper_row(ctx, source, "A benchmark paper")
        iri = ctx.iri_base + "models/openvla"
        UpsertObjects().submit(ctx, {
            "class_iri": MODEL,
            "rows": [{
                "iri": iri,
                "title": "OpenVLA",
                "evidence": [
                    {"sha256": source.sha256, "page": 1, "bbox": quote_box, "quote": QUOTE},
                    {"sha256": source.sha256, "page": 1, "bbox": value_box, "value": "53.7"},
                ],
            }],
        })
        snapshot = ctx.lake.snapshot()
    finally:
        ctx.lake.close()

    capsys.readouterr()
    commit = "a" * 40
    monkeypatch.setattr(history, "bundle_commit", lambda root: commit)
    configured_model = config.load(initialized / "kdb.toml").model
    claims = [
        {"text": "OpenVLA was trained on 970k robot episodes.", "object": iri, "evidence": [0]},
        {"text": "OpenVLA recorded 53.7.", "object": iri, "evidence": [1]},
    ]
    monkeypatch.setattr(config, "model_from", lambda cfg: scripted({"answerable": True, "claims": claims})[0])
    assert kdb(initialized, "ask", "What did OpenVLA report?") == 0
    assert capsys.readouterr().out == (
        f"{claims[0]['text']}\n"
        f'  A benchmark paper (arXiv:2406.09246), PDF page 1\n    "{QUOTE}"\n\n'
        f"{claims[1]['text']}\n"
        "  A benchmark paper (arXiv:2406.09246), PDF page 1\n    Printed value: 53.7\n"
    )

    assert kdb(initialized, "ask", "--json", "What was the OpenVLA score?") == 0
    assert json.loads(capsys.readouterr().out)["claims"] == claims


    opened = []
    monkeypatch.setattr(citation_view.webbrowser, "open", opened.append)
    assert kdb(initialized, "ask", "--show", "--json", "Where is the OpenVLA evidence?") == 0
    logged = capsys.readouterr()
    assert json.loads(logged.out)["claims"] == claims
    uri, = opened
    view = Path(unquote(urlsplit(uri).path))
    html = view.read_text()
    assert str(view) in logged.err
    assert html.count("data:image/png;base64,") == 2
    pngs = sorted(view.parent.glob("evidence-*.png"))
    assert [path.name for path in pngs] == ["evidence-01.png", "evidence-02.png"]
    for path in pngs:
        data = path.read_bytes()
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        assert f"Highlighted PNG: {path}" in logged.err
        assert b64encode(data).decode("ascii") in html
    assert "Region unavailable" not in html
    assert "A benchmark paper (arXiv:2406.09246), PDF page 1" in html
    assert "Printed value: 53.7" in html

    def fail_if_opened(*args, **kwargs):
        pytest.fail("History should read the SQLite file without loading the model or lake")

    monkeypatch.setattr(config, "load", fail_if_opened)
    monkeypatch.setattr(KL, "open_context", fail_if_opened)
    assert kdb(initialized, "history") == 0
    history_text = capsys.readouterr().out
    assert (history_text.index("Where is the OpenVLA evidence?")
            < history_text.index("What was the OpenVLA score?")
            < history_text.index("What did OpenVLA report?"))
    assert history_text.count("A benchmark paper (arXiv:2406.09246), PDF page 1") == 6
    assert history_text.count("Printed value: 53.7") == 3
    assert f"kDB commit: {commit} | Lake snapshot: {snapshot}" in history_text

    assert kdb(initialized, "history", "--paper", "2406.09246") == 0
    assert capsys.readouterr().out == history_text
    assert kdb(initialized, "history", "--paper", "2310.08864") == 0
    assert capsys.readouterr().out == "No questions in history cite arXiv:2310.08864.\n"

    with closing(sqlite3.connect(initialized / "kdb-history.sqlite3")) as db:
        model, input_tokens, output_tokens, kdb_commit, lake_snapshot, citations, conversation = db.execute(
            "SELECT model, input_tokens, output_tokens, kdb_commit, lake_snapshot, citations, conversation "
            "FROM question_runs WHERE question_id = 1"
        ).fetchone()
    assert (model, kdb_commit, lake_snapshot) == (configured_model, commit, snapshot)
    assert input_tokens > 0 and output_tokens > 0
    refs = json.loads(citations)
    assert [(ref["row_iri"], ref["evidence_index"], ref["arxiv_id"]) for ref in refs] == [
        (iri, 0, "2406.09246"), (iri, 1, "2406.09246"),
    ]
    assert refs[0]["evidence"]["quote"] == QUOTE
    assert refs[1]["evidence"]["value"] == "53.7"
    messages = json.loads(conversation)
    assert {message["kind"] for message in messages} == {"request", "response"}
    assert "What did OpenVLA report?" in conversation


def test_ask_save_writes_a_grounded_analysis(initialized, paper, monkeypatch, capsys):
    import json

    root = initialized / "kdb"
    config_path = initialized / "kdb.toml"
    ctx = KL.open_context(config_path, root)
    try:
        source = ingest.register(ctx, paper)
        tools = KdbTools(root)
        text_box, = tools.find_quote(source.arxiv_id, 1, QUOTE).boxes
        value_box, = tools.find_value(source.arxiv_id, 1, "53.7").boxes
        unused_box, = tools.find_quote(source.arxiv_id, 1, RESULT_QUOTE).boxes
        text_ref = {"sha256": source.sha256, "page": 1, "bbox": text_box, "quote": QUOTE}
        value_ref = {"sha256": source.sha256, "page": 1, "bbox": value_box, "value": "53.7"}
        unused_ref = {"sha256": source.sha256, "page": 1, "bbox": unused_box, "quote": RESULT_QUOTE}
        model_iri = ctx.iri_base + "models/openvla"
        second_iri = ctx.iri_base + "models/openvla-variant"
        UpsertObjects().submit(ctx, {"class_iri": MODEL, "rows": [
            {"iri": model_iri, "title": "OpenVLA", "evidence": [unused_ref, text_ref]},
            {"iri": second_iri, "title": "OpenVLA variant", "evidence": [value_ref, text_ref]},
        ]})
    finally:
        ctx.lake.close()

    question = "What did the paper report about OpenVLA?"
    claims = [
        {"text": "OpenVLA trained on 970k episodes.", "object": model_iri, "evidence": [1, 1]},
        {"text": "The OpenVLA variant scored 53.7.", "object": second_iri, "evidence": [0, 1]},
    ]
    monkeypatch.setattr(config, "model_from", lambda cfg: scripted({"answerable": True, "claims": claims})[0])
    capsys.readouterr()
    before = action_count(initialized)
    assert kdb(initialized, "ask", "--save", question) == 1
    assert "ground.highlight" in capsys.readouterr().err
    assert action_count(initialized) == before

    ctx = KL.open_context(config_path, root)
    try:
        output = root / "annotated" / paper.name
        output.parent.mkdir(exist_ok=True)
        assert highlight(paper, output, [(1, QUOTE, "text", text_box), (1, "53.7", "value", value_box)]) == [True, True]
        RegisterMedia().submit(ctx, {
            "path": f"annotated/{paper.name}", "origin": "test evidence", "annotates": source.sha256,
        })
        snapshot_before_save = ctx.lake.snapshot()
    finally:
        ctx.lake.close()

    before = action_count(initialized)
    assert kdb(initialized, "ask", "--save", "--json", question) == 0
    saved = capsys.readouterr()
    assert json.loads(saved.out)["claims"] == claims
    iri = saved.err.strip().removeprefix("Saved analysis: ")
    ctx = KL.open_context(config_path, root)
    try:
        tools = KdbTools(root, ctx=ctx)
        row, = tools.query_objects(ask.ANALYSIS_CLASS)
        assert row["iri"] == iri
        assert row["question"] == question
        assert row["answer"] == "\n".join(claim["text"] for claim in claims)
        assert row["drew_on"] == [model_iri, second_iri]
        assert row["evidence"] == [text_ref, value_ref]
        checked = tools.check_pages([f"analyses/{iri}"])
        assert checked.errors == checked.warnings == []
    finally:
        ctx.lake.close()

    assert kdb(initialized, "ask", "--save", question) == 0
    assert f"Saved analysis: {iri}" in capsys.readouterr().err
    missing = {"answerable": False, "note": "The lake has no matching evaluation."}
    monkeypatch.setattr(config, "model_from", lambda cfg: scripted(missing)[0])
    assert kdb(initialized, "ask", "--save", "What is missing?") == 0
    assert "Saving requires an answer with cited evidence." in capsys.readouterr().err
    assert action_count(initialized) == before + 1
    assert kdb(initialized, "history") == 0
    history_text = capsys.readouterr().out
    assert history_text.count(question) == 2
    assert history_text.count(f"Saved analysis: {iri}") == 2
    assert "The lake has no matching evaluation." in history_text
    with closing(sqlite3.connect(initialized / "kdb-history.sqlite3")) as db:
        assert db.execute("SELECT lake_snapshot FROM question_runs WHERE question_id = 1").fetchone() == (
            snapshot_before_save,
        )


def test_legacy_history_can_filter_and_keep_entries_after_new_record(tmp_path):
    root = tmp_path / "kdb"
    path = tmp_path / "kdb-history.sqlite3"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""
            CREATE TABLE questions (
                id INTEGER PRIMARY KEY,
                asked_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z',
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                analysis_iri TEXT
            )
        """)
        db.executemany("INSERT INTO questions (question, answer) VALUES (?, ?)", [
            ("An older question", "An answer.\n  A paper (arXiv:2406.09246), PDF page 1"),
            ("Filename citation", "An answer.\n  2406.09246.pdf, PDF page 2"),
            ("Mentioned 2406.09246?", "The lake has no evidence."),
        ])
    original = path.read_bytes()
    filtered = history.format_history(root, "2406.09246")
    assert "An older question" in filtered
    assert "Filename citation" in filtered
    assert "Mentioned" not in filtered
    assert path.read_bytes() == original

    run = history.RunMetadata("scripted", 10, 3, None, 12, [{"arxiv_id": "2310.08864"}], "[]")
    history.record(root, "A new question", "A new answer.", None, run)
    assert "An older question" in history.format_history(root, "2406.09246")
    assert "A new question" in history.format_history(root, "2310.08864")
    assert "Lake snapshot: 12" in history.format_history(root)
    assert "Mentioned 2406.09246" in history.format_history(root)


def test_empty_history_does_not_create_database(initialized, capsys):
    capsys.readouterr()
    assert kdb(initialized, "history") == 0
    assert "No questions in history yet." in capsys.readouterr().out
    assert not (initialized / "kdb-history.sqlite3").exists()


def test_a_missing_kdb_toml_says_to_copy_the_example(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main(["--config", str(empty / "kdb.toml"), "ask", "What is OpenVLA?"]) == 1
    assert "copy kdb.toml.example to kdb.toml" in capsys.readouterr().err


def test_a_model_run_that_fails_is_a_clear_message(initialized, monkeypatch, capsys):
    from pydantic_ai.exceptions import UnexpectedModelBehavior

    def fails(*args, **kwargs):
        raise UnexpectedModelBehavior("Exceeded maximum retries (1) for output validation")

    monkeypatch.setattr(config, "model_from", lambda cfg: FunctionModel(fails))
    assert kdb(initialized, "ask", "What is OpenVLA?") == 1
    assert capsys.readouterr().err == (
        "kdb ask: the model run failed: Exceeded maximum retries (1) for output validation\n"
    )


def test_locate_evidence_valid_quote(ctx, paper):
    # Register the PDF in the database.
    registered = ingest.register(ctx, paper)

    # Create a fact containing a quote that exists in the PDF.
    fact = ingest.Fact(**FACT)

    # Locate the evidence.
    evidence = ingest.locate_evidence(ctx, registered, fact)

    # Verify the returned evidence.
    assert evidence["sha256"] == registered.sha256
    assert evidence["page"] == 1
    assert evidence["quote"] == RESULT_QUOTE

    # Verify that the bounding box is valid.
    bbox = evidence["bbox"]
    assert len(bbox) == 4
    assert bbox[0] < bbox[2]
    assert bbox[1] < bbox[3]


def test_locate_evidence_invalid_quote(ctx, paper):
    # Register the PDF.
    registered = ingest.register(ctx, paper)

    # Create a fact with a quote that does NOT exist.
    fact = ingest.Fact(
        **{
            **FACT,
            "quote": "This sentence does not appear in the PDF.",
        }
    )

    # Our function should reject the invalid quote.
    with pytest.raises(ValueError, match="Quote not found"):
        ingest.locate_evidence(ctx, registered, fact)


def test_annotate_facts_valid_quote(ctx, paper):
    # Register the original PDF.
    registered = ingest.register(ctx, paper)

    # Create a fact with a valid quote.
    fact = ingest.Fact(**FACT)

    # Count registered media before annotation.
    before = ctx.lake.con.execute("SELECT COUNT(*) FROM kdb.media").fetchone()[0]

    # Create the annotated PDF.
    evidence = ingest.annotate_facts(ctx, registered, [fact])

    annotated = ctx.root / "annotated" / paper.name

    # Verify the output file and evidence.
    assert annotated.exists()
    assert annotated.read_bytes().startswith(b"%PDF-")
    assert len(evidence) == 1
    assert evidence[0]["quote"] == RESULT_QUOTE
    assert evidence[0]["page"] == 1

    # Verify the annotated PDF was registered.
    row = M.lookup(ctx.lake, M.sha256_of(annotated.read_bytes()))
    assert row is not None
    assert row["origin"] == "highlights by kdb ingest"

    after = ctx.lake.con.execute("SELECT COUNT(*) FROM kdb.media").fetchone()[0]

    assert after == before + 1


def test_annotate_facts_invalid_quote(ctx, paper):
    registered = ingest.register(ctx, paper)

    # Create a fact containing a nonexistent quote.
    fact = ingest.Fact(
        **{
            **FACT,
            "quote": "This quote does not exist in the PDF.",
        }
    )

    annotated = ctx.root / "annotated" / paper.name

    # Invalid evidence must be rejected.
    with pytest.raises(ValueError, match="Quote not found"):
        ingest.annotate_facts(ctx, registered, [fact])

    # No annotated PDF should be created.
    assert not annotated.exists()


def test_write_rows_creates_model_row(ctx, paper):
    # Register our synthetic test PDF.
    registered = ingest.register(ctx, paper)

    # Create a fact supported by the PDF.
    fact = ingest.Fact(
        entity="OpenVLA",
        kind="model",
        sentence="OpenVLA is trained on 970k robot episodes.",
        quote=QUOTE,
        page=1,
    )

    # Write the fact into the lake.
    rows = ingest.write_rows(ctx, registered, [fact])

    iri = ctx.iri_base + "models/openvla"

    # Verify the returned row identifier.
    assert rows == [f"models/{iri}"]

    # Verify the row actually exists in DuckLake.
    saved = ctx.lake.con.execute(
        "SELECT title FROM models WHERE iri = ?",
        [iri],
    ).fetchone()

    assert saved == ("OpenVLA",)

    # Verify evidence grounding.
    checked = ingest.check(ctx, rows)

    assert checked.errors == []
    assert checked.warnings == []


def test_write_paper_row(ctx, paper):
    registered = ingest.register(ctx, paper)

    row_id = ingest.write_paper_row(
        ctx,
        registered,
        title="Synthetic Test Research Paper",
        version="v1",
    )

    iri = ctx.iri_base + "papers/2406.09246"

    assert row_id == f"papers/{iri}"

    saved = ctx.lake.con.execute(
        """
        SELECT title, arxiv_id, version, media
        FROM papers
        WHERE iri = ?
        """,
        [iri],
    ).fetchone()

    assert saved == (
        "Synthetic Test Research Paper",
        "2406.09246",
        "v1",
        registered.sha256,
    )


def test_end_to_end_one_model(ctx, paper):
    # Create a Pydantic AI agent with a scripted response.
    # No OpenRouter API call is needed.
    model, _ = scripted({"facts": [FACT]})
    agent = ingest.make_agent(model, root=ctx.root)

    # Run the complete ingestion pipeline.
    done = ingest.ingest(
        ctx,
        paper,
        agent,
        context=32768,
    )

    iri = ctx.iri_base + "models/openvla"

    # 1. Verify the model row was written.
    assert done.rows == [f"models/{iri}"]

    saved = ctx.lake.con.execute(
        "SELECT title FROM models WHERE iri = ?",
        [iri],
    ).fetchone()

    assert saved == ("OpenVLA",)

    # 2. Verify the annotated PDF was created.
    annotated = ctx.root / "annotated" / paper.name
    assert annotated.exists()

    # 3. Verify database and evidence checks passed.
    assert done.checked.errors == []
    assert done.checked.warnings == []


def test_write_rows_multiple_model_facts(ctx, paper):
    registered = ingest.register(ctx, paper)

    # Two different facts about the same model.
    facts = [
        ingest.Fact(
            entity="OpenVLA",
            kind="model",
            sentence="OpenVLA was trained on 970k robot episodes.",
            quote=QUOTE,
            page=1,
        ),
        ingest.Fact(
            entity="OpenVLA",
            kind="model",
            sentence="OpenVLA achieved 53.7% on LIBERO-Long.",
            quote=RESULT_QUOTE,
            page=1,
        ),
    ]

    rows = ingest.write_rows(ctx, registered, facts)

    iri = ctx.iri_base + "models/openvla"

    # Both facts should produce only one model row.
    assert rows == [f"models/{iri}"]

    # The model row must contain evidence for both facts.
    import json

    saved = ctx.lake.con.execute(
        "SELECT evidence FROM models WHERE iri = ?",
        [iri],
    ).fetchone()

    assert saved is not None

    evidence = json.loads(saved[0]) if isinstance(saved[0], str) else saved[0]
    assert len(evidence) == 2

    # Verify the evidence is valid.
    checked = ingest.check(ctx, rows)

    assert checked.errors == []
    assert checked.warnings == []


def test_write_rows_preserves_existing_evidence(ctx, paper):
    registered = ingest.register(ctx, paper)

    first = ingest.Fact(
        entity="OpenVLA",
        kind="model",
        sentence="OpenVLA was trained on 970k robot episodes.",
        quote=QUOTE,
        page=1,
    )

    second = ingest.Fact(
        entity="OpenVLA",
        kind="model",
        sentence="OpenVLA achieved 53.7% on LIBERO-Long.",
        quote=RESULT_QUOTE,
        page=1,
    )

    # Two separate writes, simulating incremental ingestion.
    ingest.write_rows(ctx, registered, [first])
    ingest.write_rows(ctx, registered, [second])

    iri = ctx.iri_base + "models/openvla"

    saved = ctx.lake.con.execute(
        "SELECT evidence FROM models WHERE iri = ?",
        [iri],
    ).fetchone()

    assert saved is not None

    import json

    evidence = json.loads(saved[0]) if isinstance(saved[0], str) else saved[0]

    assert [item["quote"] for item in evidence] == [QUOTE, RESULT_QUOTE]


def test_annotate_facts_preserves_previous_highlights(ctx, paper):
    from pypdf import PdfReader

    registered = ingest.register(ctx, paper)

    first = ingest.Fact(
        entity="OpenVLA",
        kind="model",
        sentence="OpenVLA was trained on 970k episodes.",
        quote=QUOTE,
        page=1,
    )

    second = ingest.Fact(
        entity="OpenVLA",
        kind="model",
        sentence="OpenVLA achieved 53.7% success.",
        quote=RESULT_QUOTE,
        page=1,
    )

    # Simulate two separate ingestion passes.
    ingest.annotate_facts(ctx, registered, [first])
    ingest.annotate_facts(ctx, registered, [second])

    annotated = ctx.root / "annotated" / paper.name

    # Verify that the annotated PDF exists.
    assert annotated.exists()

    annotations = PdfReader(annotated).pages[0].get("/Annots", [])
    highlight_count = sum(ref.get_object().get("/Subtype") == "/Highlight" for ref in annotations)
    assert highlight_count >= 2


def test_structured_extraction_schema():
    data = {
        "models": [
            {
                "name": "OpenVLA",
                "quote": QUOTE,
                "page": 1,
            }
        ],
        "results": [
            {
                "model": "OpenVLA",
                "value": 53.7,
                "metric": "success rate",
                "benchmark": "LIBERO-Long",
                "quote": RESULT_QUOTE,
                "page": 1,
            }
        ],
    }

    extracted = ingest.ChunkFacts.model_validate(data)

    assert extracted.models[0].name == "OpenVLA"
    assert extracted.models[0].aliases == []

    assert extracted.results[0].value == 53.7
    assert extracted.results[0].benchmark == "LIBERO-Long"

    # Optional fields can be omitted.
    assert extracted.results[0].trials is None
    assert extracted.results[0].perturbation is None

    # Empty categories are allowed.
    assert extracted.datasets == []
    assert extracted.training == []


def test_ingest_warns_when_a_results_table_yields_no_scores(paper, caplog):
    doc = FPDF(unit="pt", format="letter")
    doc.add_page()
    doc.set_font("Helvetica", size=10)
    doc.text(72, 100, "Table 1: Evaluation results by suite")
    doc.text(72, 120, "Model       Success rate")
    doc.text(72, 140, "OpenVLA     53.7")
    doc.add_page()
    doc.set_font("Helvetica", size=10)
    doc.text(72, 100, "Table 2: Training datasets")
    doc.text(72, 120, "See Table 3.")
    doc.text(72, 140, "Results are summarized later.")
    doc.output(str(paper))

    agent = ingest.make_agent(scripted({})[0])
    collected = ingest.collect_chunk_facts(agent, paper, context=32768)

    assert not collected.results
    assert [record.getMessage() for record in caplog.records] == [
        f"{paper.name} page 1: possible results table yielded no extracted scores"
    ]


def test_tinyvla_table_rows_use_preceding_setup_and_extended_terms(ctx):
    source = STARTER / "kdb" / "papers" / "2409.12514.pdf"
    if not source.is_file():
        pytest.skip("requires the course-pinned TinyVLA PDF")
    pdf = ctx.root / "papers" / source.name
    shutil.copyfile(source, pdf)
    shutil.copytree(
        STARTER / "kdb" / "ontology" / "robotics",
        ctx.root / "ontology" / "robotics",
        dirs_exist_ok=True,
    )
    paper = ingest.register(ctx, pdf)
    spec_path = STARTER / "ontology_specs" / "tinyvla.yaml"
    spec = yaml.safe_load(spec_path.read_text())
    report = Report("seed")
    report.extra.update(written=[], terms=0, types=0)
    seed_action(ctx, str(spec_path), spec, report)
    assert not report.errors

    benchmark = "TinyVLA real-robot evaluation"
    suite = "TinyVLA single-arm tasks"
    cells = [
        ("Pick and place", 90.0, [286.22, 617.43, 299.64, 625.1]),
        ("Stacking", 98.3, [380.85, 617.43, 394.26, 625.1]),
        ("CloseDrawer", 96.7, [430.61, 617.43, 444.02, 625.1]),
        ("FlipMug", 98.3, [333.72, 617.43, 347.13, 625.1]),
        ("OpenBox", 86.7, [479.8, 617.43, 493.21, 625.1]),
    ]

    def respond(messages, info):
        instructions = info.instructions or ""
        assert benchmark in instructions and suite in instructions
        prompt = next(
            part.content for part in messages[-1].parts if isinstance(part, UserPromptPart)
        )
        context, active = prompt.split("=== page 4 ===", 1)
        assert "Preceding page 3 (context only)" in context
        assert "Franka Panda" in context
        assert "TABLE II" in active and "20 trials" in active
        payload = {
            "models": [{"name": "TinyVLA-H", "quote": "TinyVLA-H", "page": 4}],
            "results": [{
                "model": "TinyVLA-H", "metric": "success rate", "page": 4,
                "task": task, "value": value, "quote": str(value), "cell_bbox": bbox,
                "suite": suite, "embodiment": "Franka Panda",
                "trials": 20, "trials_reported": True,
            } for task, value, bbox in cells],
        }
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, payload)])

    agent = ingest.make_agent(FunctionModel(respond), root=ctx.root)
    chunk, prompt = next((chunk, prompt) for chunk, prompt in ingest.pdf_chunks(pdf) if 4 in chunk.pages)
    assert chunk.pages == [4, 5, 6]
    facts = ingest.extract(agent, pdf, chunk.pages, prompt)
    written = ingest.write_rows(ctx, paper, [*facts.models, *facts.results])
    rows = ctx.lake.con.execute(
        "SELECT value, task, benchmark, suite, embodiment, trials FROM results"
    ).fetchall()
    base = spec["base_iri"]
    assert set(rows) == {
        (value, task, base + "benchmarks/tinyvla-real-robot-evaluation",
         base + "benchmarks/tinyvla-single-arm-tasks", ROBOTICS + "embodiments/franka-panda", 20)
        for value, task in [
            (86.7, base + "tasks/box-lid-opening"),
            (90.0, ROBOTICS + "tasks/pick-and-place"),
            (96.7, ROBOTICS + "tasks/articulated-object-manipulation"),
            (98.3, ROBOTICS + "tasks/stacking"),
            (98.3, base + "tasks/mug-uprighting"),
        ]
    }
    assert len(rows) == 5
    assert not ingest.check(ctx, written).errors

    # An explicit benchmark and an inferred benchmark identify the same observation.
    explicit = [fact.model_copy(update={"benchmark": benchmark}) for fact in facts.results]
    expected_paths = [row for row in written if row.startswith("results/")]
    assert ingest.write_rows(ctx, paper, explicit) == expected_paths
    repeated_suite = [fact.model_copy(update={"benchmark": fact.suite}) for fact in facts.results]
    assert ingest.write_rows(ctx, paper, repeated_suite) == expected_paths
    assert ctx.lake.con.execute("SELECT count(*) FROM results").fetchone() == (5,)


@pytest.mark.parametrize("explicit", [True, False], ids=["explicit", "source-matched"])
def test_normal_ingest_materializes_a_table_from_shared_conditions(ctx, tmp_path, explicit):
    source = STARTER / "kdb" / "papers" / "2409.12514.pdf"
    if not source.is_file():
        pytest.skip("requires the course-pinned TinyVLA PDF")
    pdf = ctx.root / "papers" / source.name
    shutil.copyfile(source, pdf)
    shutil.copytree(
        STARTER / "kdb" / "ontology" / "robotics",
        ctx.root / "ontology" / "robotics",
        dirs_exist_ok=True,
    )
    spec_path = STARTER / "ontology_specs" / "tinyvla.yaml"
    report = Report("seed")
    report.extra.update(written=[], terms=0, types=0)
    seed_action(ctx, str(spec_path), yaml.safe_load(spec_path.read_text()), report)
    assert not report.errors

    models = ["Diffusion Policy", "Multimodal Diffusion", "OpenVLA", "TinyVLA-S", "TinyVLA-B", "TinyVLA-H"]
    columns = {
        "PlaceTennis": "Pick and place", "FlipMug": "Mug uprighting", "StackCubes": "Stacking",
        "CloseDrawer": "Articulated object manipulation", "OpenBox": "Box lid opening",
    }

    def respond(messages, info):
        prompt = next(part.content for part in messages[-1].parts if isinstance(part, UserPromptPart))
        payload = {}
        if "=== page 4 ===" in prompt:
            assert "Structured TABLE II:" in prompt
            assert "shown in Table II. We evaluate each model 20 trials per" in prompt
            payload = {
                "models": [{"name": name, "quote": name, "page": 4} for name in models] if explicit else [],
                "table_setups": [{
                    "table": "Table II", "page": 4, "suite": "TinyVLA single-arm tasks" if explicit else None,
                    "embodiment": "Franka Panda", "trials": 20, "trials_reported": True,
                    "columns": [{"column": column, "task": task} for column, task in columns.items()],
                    "evidence": [
                        {"page": 3, "quote": "a Franka Panda 7Dof robot arms"},
                        {"page": 4, "quote": "We evaluate each model 20 trials per task in single arm setting."},
                    ],
                }],
            }
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, payload)])

    agent = ingest.make_agent(FunctionModel(respond), root=ctx.root)
    first = ingest.ingest(ctx, pdf, agent, 32768, checkpoint_dir=tmp_path / "checkpoints")
    assert len([row for row in first.rows if row.startswith("results/")]) == 30
    assert not first.checked.errors and not first.checked.warnings
    bot, benchmark, count = ctx.lake.con.execute(
        "SELECT DISTINCT embodiment, benchmark, count(*) FROM results GROUP BY ALL"
    ).fetchone()
    assert bot == ROBOTICS + "embodiments/franka-panda"
    assert benchmark.endswith("/tinyvla-real-robot-evaluation") and count == 30

    replay = ingest.ingest(ctx, pdf, agent, 32768)
    assert not any(row.startswith("results/") for row in replay.rows)
    assert ctx.lake.con.execute("SELECT count(*) FROM results").fetchone() == (30,)


def test_collect_chunk_facts(paper):
    response = {
        "models": [
            {
                "name": "OpenVLA",
                "quote": QUOTE,
                "page": 1,
            }
        ],
        "results": [
            {
                "model": "OpenVLA",
                "value": 53.7,
                "metric": "success rate",
                "quote": RESULT_QUOTE,
                "page": 1,
            }
        ],
        "paper_title": "OpenVLA: An Open-Source Vision-Language-Action Model",
    }

    model, _ = scripted(response)
    agent = ingest.make_agent(model)

    collected = ingest.collect_chunk_facts(
        agent,
        paper,
        context=32768,
    )

    assert len(collected.models) == 1
    assert collected.models[0].name == "OpenVLA"

    assert len(collected.results) == 1
    assert collected.results[0].value == 53.7

    assert collected.datasets == []
    assert collected.training == []
    assert collected.paper_title == "OpenVLA: An Open-Source Vision-Language-Action Model"


def test_ingest_links_an_explicit_correction_without_replacing_the_prior_result(ctx, paper, caplog):
    seed_robotics_terms(ctx)
    original = {
        "model": "OpenVLA", "metric": "success rate", "value": 53.7, "quote": RESULT_QUOTE,
        "page": 1, "task": "Pick and place", "benchmark": "LIBERO", "suite": "LIBERO-Long",
        "embodiment": "Franka Panda", "trials_reported": False,
    }
    older, _ = scripted({
        "models": [{"name": "OpenVLA", "page": 1, "quote": QUOTE}],
        "results": [original],
    })
    earlier = ingest.ingest(ctx, paper, ingest.make_agent(older, root=ctx.root), 32768)
    [old_iri] = [path.split("/", 1)[1] for path in earlier.rows if path.startswith("results/")]
    old_row = ctx.lake.con.execute("SELECT * FROM results WHERE iri = ?", [old_iri]).fetchone()
    assert not earlier.checked.errors

    correction = "We correct the earlier OpenVLA result on LIBERO-Long: the success rate was 58.4 percent."
    repeat = "In a separate ten-trial repeat on LIBERO-Long, OpenVLA achieved 62.1 percent success."
    newer_pdf = paper.with_name("2501.00001.pdf")
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    pdf.text(10, 20, correction)
    pdf.text(10, 30, repeat)
    pdf.output(str(newer_pdf))

    def respond(messages, info):
        returns = [part.content for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if not returns:
            return ModelResponse(parts=[ToolCallPart("find_prior_claims", {"search": "OpenVLA"})])
        claim = f"{old_iri}#evidence/0"
        assert claim in str(returns[-1])
        assert RESULT_QUOTE in str(returns[-1])
        output = {
            "results": [
                dict(original, value=58.4, quote=correction),
                dict(original, value=62.1, quote=repeat, trials=10, trials_reported=True),
            ],
            "disputes": [
                {"claim": claim, "table": "results", "page": 1, "quote": correction},
                {"claim": claim, "table": "results", "page": 1, "quote": repeat},
            ],
        }
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, output)])

    agent = ingest.make_agent(FunctionModel(respond), root=ctx.root, lake_ctx=ctx)
    newer = ingest.ingest(ctx, newer_pdf, agent, 32768)
    assert not newer.checked.errors and not newer.checked.warnings
    assert ctx.lake.con.execute("SELECT * FROM results WHERE iri = ?", [old_iri]).fetchone() == old_row
    assert ctx.lake.con.execute("SELECT count(*) FROM results").fetchone() == (3,)
    corrected_iri, = ctx.lake.con.execute("SELECT iri FROM results WHERE value = 58.4").fetchone()
    [contested_path] = [path for path in newer.rows if path.startswith("contested/")]
    contested = KdbTools(ctx.root, ctx=ctx).get_object(contested_path.split("/", 1)[1])
    assert contested["claim"] == f"{old_iri}#evidence/0"
    assert contested["disputed_by"] == [f"{corrected_iri}#evidence/0"]
    assert contested["evidence"][0]["quote"] == correction
    assert "result conditions do not match" in caplog.text
    snapshot = ctx.lake.snapshot()
    duplicate = disputes.Dispute(claim=contested["claim"], table="results", page=1, quote=correction)
    assert disputes.write_disputes(ctx, newer.paper.pdf, newer.paper.sha256, [duplicate], newer.rows) == [contested_path]
    assert ctx.lake.snapshot() == snapshot


def test_annotate_model_fact(ctx, paper):
    registered = ingest.register(ctx, paper)

    # Use our new structured extraction class.
    fact = ingest.ModelFact(
        name="OpenVLA",
        quote=QUOTE,
        page=1,
    )

    # Verify and annotate the evidence.
    evidence = ingest.annotate_facts(ctx, registered, [fact])

    assert len(evidence) == 1
    assert evidence[0]["quote"] == QUOTE
    assert evidence[0]["page"] == 1
    assert evidence[0]["sha256"] == registered.sha256

    # Verify the annotated PDF was created.
    annotated = ctx.root / "annotated" / paper.name
    assert annotated.exists()


def test_write_rows_structured_model(ctx, paper):
    registered = ingest.register(ctx, paper)

    fact = ingest.ModelFact(
        name="OpenVLA",
        quote=QUOTE,
        page=1,
    )

    rows = ingest.write_rows(ctx, registered, [fact])

    iri = ctx.iri_base + "models/openvla"

    assert rows == [f"models/{iri}"]

    saved = ctx.lake.con.execute(
        "SELECT title FROM models WHERE iri = ?",
        [iri],
    ).fetchone()

    assert saved == ("OpenVLA",)

    checked = ingest.check(ctx, rows)
    assert checked.errors == []
    assert checked.warnings == []


def test_write_rows_training(ctx, paper, caplog):
    quote = "OpenVLA was pretrained on the Robot Corpus (RC)."
    dataset_quote = "The Robot Corpus (RC) was collected by teleoperation."
    missing_quote = "OpenVLA was also pretrained on an External Dataset."

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    for text in (quote, dataset_quote, missing_quote):
        pdf.text(10, pdf.get_y(), text)
        pdf.ln(10)

    path = paper.parent / "synthetic-training-test.pdf"
    pdf.output(str(path))

    registered = ingest.register(ctx, path, origin="synthetic-test")
    for domain in ("datasets", "vla-datasets"):
        shutil.copytree(
            STARTER / "kdb" / "ontology" / domain,
            ctx.root / "ontology" / domain,
            dirs_exist_ok=True,
        )
    ingest.write_rows(ctx, registered, [
        ingest.ModelFact(name="OpenVLA", quote=quote, page=1),
        ingest.DatasetFact(
            name="Robot Corpus", aliases=["RC"], collection=["Teleoperation"],
            quote=dataset_quote, page=1,
        ),
    ])

    fact = ingest.TrainingFact(
        model="OpenVLA",
        dataset="rc",
        role="Pretraining",
        quote=quote,
        page=1,
    )
    missing_dataset = ingest.DatasetFact(
        name="External Dataset", quote=missing_quote, page=1,
    )
    unresolved = fact.model_copy(update={"dataset": "External Dataset", "quote": missing_quote})

    rows = ingest.write_rows(ctx, registered, [fact, missing_dataset, unresolved])

    iri = ctx.iri_base + "trained_on/openvla--robot-corpus--pretraining"

    assert rows == [f"trained_on/{iri}"]
    assert "External Dataset): dataset row is missing" in caplog.text
    assert ctx.lake.con.execute("SELECT title FROM datasets").fetchall() == [("Robot Corpus",)]
    assert ctx.lake.con.execute("SELECT count(*) FROM trained_on").fetchone() == (1,)

    saved = ctx.lake.con.execute(
        "SELECT model, dataset, evidence FROM trained_on WHERE iri = ?",
        [iri],
    ).fetchone()

    assert saved is not None
    assert saved[0] == ctx.iri_base + "models/openvla"
    assert saved[1] == ctx.iri_base + "datasets/robot-corpus"
    assert saved[2]
    assert ingest.check(ctx, rows).errors == []


def test_ingest_merges_aliases_and_keeps_supported_training_links(ctx, paper, caplog):
    for domain in ("datasets", "vla-datasets"):
        shutil.copytree(
            STARTER / "kdb" / "ontology" / domain, ctx.root / "ontology" / domain, dirs_exist_ok=True,
        )

    def ingest_paper(filename, lines, output):
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", size=10)
        for number, line in enumerate(lines):
            pdf.text(10, 20 + 10 * number, line)
        path = paper.with_name(filename)
        pdf.output(str(path))
        model, _ = scripted(output)
        return ingest.ingest(ctx, path, ingest.make_agent(model, root=ctx.root), 32768)

    model_name = "Atlas Policy (AP) is a robot policy."
    corpus = "The Robot Corpus (RC) was collected by teleoperation."
    first = ingest_paper("2406.09247.pdf", [model_name, corpus], {
        "models": [{"name": "Atlas Policy", "aliases": ["AP"], "page": 1, "quote": model_name}],
        "datasets": [{"name": "Robot Corpus", "aliases": ["RC"], "collection": ["Teleoperation"],
                      "page": 1, "quote": corpus}],
    })
    assert not first.checked.errors

    model_alias = "AP, also called the Atlas Agent, is our starting policy."
    dataset_alias = "RC is also called the Robot Data Collection."
    training = "Atlas Agent was pretrained on the Robot Data Collection."
    training_only = "Wilson Policy was fine-tuned on RC."
    unknown_role = "Wilson Policy used RC in an unclassified training stage."
    second = ingest_paper("2406.09248.pdf", [model_alias, dataset_alias, training, training_only, unknown_role], {
        "models": [{"name": "AP", "aliases": ["Atlas Agent"], "page": 1, "quote": model_alias}],
        "datasets": [{"name": "RC", "aliases": ["Robot Data Collection"], "page": 1, "quote": dataset_alias}],
        "training": [
            {"model": model, "dataset": dataset, "role": role, "page": 1, "quote": quote}
            for model, dataset, role, quote in (
                ("Atlas Agent", "Robot Data Collection", "Pretrained on", training),
                ("Wilson Policy", "RC", "Fine-tuning", training_only),
                ("Wilson Policy", "RC", "Unclassified stage", unknown_role),
            )
        ],
    })

    assert not second.checked.errors and not second.checked.warnings
    assert "training role 'Unclassified stage' could not be resolved" in caplog.text
    base = ctx.iri_base
    tools = KdbTools(ctx.root, ctx=ctx)
    atlas = tools.get_object(base + "models/atlas-policy")
    corpus_row = tools.get_object(base + "datasets/robot-corpus")
    wilson = tools.get_object(base + "models/wilson-policy")
    assert atlas["title"] == "Atlas Policy" and atlas["aliases"] == ["AP", "Atlas Agent"]
    assert corpus_row["title"] == "Robot Corpus" and corpus_row["aliases"] == ["RC", "Robot Data Collection"]
    assert len(atlas["evidence"]) == len(corpus_row["evidence"]) == 2
    assert wilson["evidence"][0]["quote"] == "Wilson Policy"
    assert ctx.lake.con.execute("SELECT count(*) FROM models").fetchone() == (2,)
    assert ctx.lake.con.execute("SELECT count(*) FROM datasets").fetchone() == (1,)
    assert ctx.lake.con.execute("SELECT model, dataset FROM trained_on ORDER BY model").fetchall() == [
        (base + "models/atlas-policy", base + "datasets/robot-corpus"),
        (base + "models/wilson-policy", base + "datasets/robot-corpus"),
    ]


def test_write_rows_result(ctx, paper):
    seed_robotics_terms(ctx)
    registered = ingest.register(ctx, paper)

    model_fact = ingest.ModelFact(
        name="OpenVLA",
        quote=QUOTE,
        page=1,
    )

    result_fact = ingest.ResultFact(
        model="OpenVLA",
        value=53.7,
        metric="success rate",
        task="Pick and place",
        benchmark="LIBERO",
        suite="LIBERO-Long",
        embodiment="Franka Panda",
        trials_reported=False,
        quote=RESULT_QUOTE,
        page=1,
    )

    rows = ingest.write_rows(ctx, registered, [model_fact, result_fact])

    assert len(rows) == 2
    assert any(row.startswith("models/") for row in rows)
    assert any(row.startswith("results/") for row in rows)

    saved = ctx.lake.con.execute("SELECT model, value, metric, evidence FROM results").fetchone()

    assert saved is not None
    assert saved[0] == ctx.iri_base + "models/openvla"
    assert saved[1] == 53.7
    assert saved[2] == "success rate"
    assert saved[3]


def test_ingest_structured_result(ctx, paper, caplog):
    seed_robotics_terms(ctx)
    response = {
        "models": [
            {
                "name": "OpenVLA",
                "quote": QUOTE,
                "page": 1,
            }
        ],
        "results": [
            {
                "model": "OpenVLA",
                "value": 53.7,
                "metric": "success rate",
                "task": "Pick and place",
                "benchmark": "LIBERO",
                "suite": "LIBERO-Long",
                "embodiment": "Franka Panda",
                "trials_reported": False,
                "quote": RESULT_QUOTE,
                "page": 1,
            }
        ],
    }

    valid = response["results"][0]
    response["results"] = [
        dict(valid, benchmark=None, suite=None),
        dict(valid, suite="Unseeded suite"),
        dict(valid, trials_reported=None),
        valid,
    ]
    model, _ = scripted(response)
    agent = ingest.make_agent(model)

    done = ingest.ingest(
        ctx,
        paper,
        agent,
        context=32768,
    )
    assert "missing benchmark, missing suite" in caplog.text
    assert "unmapped suite 'Unseeded suite'" in caplog.text
    assert "missing trials" in caplog.text
    assert len(done.facts) == 5
    assert len(done.rows) == 2

    assert any(row.startswith("models/") for row in done.rows)
    assert any(row.startswith("results/") for row in done.rows)

    saved = ctx.lake.con.execute("SELECT value, metric FROM results").fetchall()

    assert saved == [(53.7, "success rate")]
    assert done.checked.errors == []
    assert done.checked.warnings == []


@pytest.mark.parametrize(
    ("paper_id", "page", "model_name", "value", "quote", "bbox", "conditions", "skip_reason"),
    [
        (
            "2307.15818", 9, "RT-2-PaLI-3B", 90, "90", [472.45, 693.93, 481.71, 701.9],
            {"benchmark": "Language-Table", "suite": "Language-Table", "task": "Pushing"},
            "unmapped benchmark 'Language-Table'",
        ),
        (
            "2405.12213", 7, "Octo", 70, "70%", [175.76, 696.61, 190.61, 704.03],
            {"suite": "Berkeley Insertion", "trials": 20, "trials_reported": True},
            "unmapped suite 'Berkeley Insertion'",
        ),
        (
            "2502.19645", 6, "OpenVLA-OFT", 94.5, "94.5", [448.52, 365.44, 462.01, 373.15],
            {
                "suite": "LIBERO-Long", "task": "Long-horizon manipulation",
                "embodiment": "Franka Emika Panda", "trials": 500, "trials_reported": True,
            },
            None,
        ),
        (
            "2112.03227", 6, "MCIL", 53.9,
            "We observe that the baseline with images of the static camera achieves a success rate of 53.9% "
            "for the MTLC evaluation setting, when training and testing the 34 manipulation tasks "
            "on the same environment.",
            None,
            {"benchmark": "CALVIN", "suite": "CALVIN", "task": "Robot manipulation", "trials": 340},
            "missing embodiment",
        ),
        (
            "2503.19757", 5, "Dita", 83.7, "83.7%", [132.33, 597.88, 156.99, 606.84],
            {
                "benchmark": "SIMPLER", "suite": "SIMPLER", "task": "Pick and place",
                "embodiment": "Google Robot", "trials_reported": False,
            },
            None,
        ),
    ],
)
def test_keeps_grounded_score_candidates_without_saving_unresolved_rows(
    ctx, tmp_path, caplog, paper_id, page, model_name, value, quote, bbox, conditions, skip_reason,
):
    source = STARTER / "kdb" / "papers" / f"{paper_id}.pdf"
    if not source.is_file():
        pytest.skip("requires the course-pinned PDF")
    pdf = ctx.root / "papers" / source.name
    shutil.copyfile(source, pdf)
    shutil.copytree(
        STARTER / "kdb" / "ontology" / "robotics",
        ctx.root / "ontology" / "robotics",
        dirs_exist_ok=True,
    )
    payload = {"results": [{
        "model": model_name, "metric": "success rate", "value": value,
        "quote": quote, "page": page, "cell_bbox": bbox, **conditions,
    }]}
    if skip_reason is None:
        payload["models"] = [{"name": model_name, "quote": model_name, "page": page}]

    def respond(messages, info):
        assert "result candidate when a task, benchmark, suite, embodiment, or trial count is unresolved" in (
            info.instructions or ""
        )
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, payload)])

    paper = ingest.register(ctx, pdf)
    agent = ingest.make_agent(FunctionModel(respond), root=ctx.root)
    chunk, prompt = next((chunk, text) for chunk, text in ingest.pdf_chunks(pdf) if page in chunk.pages)
    checkpoint = tmp_path / "checkpoints"
    facts = ingest.extract_checkpointed(agent, chunk, prompt, 32768, checkpoint)
    saved = ingest.ChunkFacts.model_validate_json(next(checkpoint.glob("*.json")).read_bytes())
    assert [(result.value, result.cell_bbox) for result in saved.results] == [(value, bbox)]

    written = ingest.write_rows(ctx, paper, [*facts.models, *facts.results])
    rows = ctx.lake.con.execute("SELECT value FROM results").fetchall()
    if skip_reason is not None:
        assert skip_reason in caplog.text
        assert rows == []
        assert not (ctx.root / "annotated" / pdf.name).exists()
    else:
        assert rows == [(value,)]
        if paper_id == "2502.19645":
            assert ctx.lake.con.execute("SELECT benchmark FROM results").fetchone() == (
                ROBOTICS + "benchmarks/libero",
            )
        assert not ingest.check(ctx, written).errors


def test_suite_relationship_requires_one_top_level_benchmark(tmp_path):
    subdir = "robotics/benchmarks"
    directory = tmp_path / "ontology" / subdir
    directory.mkdir(parents=True)
    for slug, parents in {
        "main": [],
        "other": [],
        "suite": ["main.md"],
        "ambiguous": ["main.md", "other.md"],
        "subsuite": ["suite.md"],
    }.items():
        data = {
            "type": "Term", "iri": f"https://example.org/{slug}",
            "pref_label": slug, "broader": parents,
        }
        (directory / f"{slug}.md").write_text(f"---\n{yaml.safe_dump(data)}---\n")
    assert ingest.suite_benchmarks(tmp_path, (subdir,)) == {
        "https://example.org/suite": ("https://example.org/main", "main"),
    }


def test_write_rows_structured_dataset(ctx, paper):
    quote = "Open X-Embodiment demonstrations were collected by teleoperation."

    # Step 1: Create a synthetic PDF with supporting evidence.
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.cell(0, 10, quote)

    path = paper.parent / "synthetic-dataset-test.pdf"
    pdf.output(str(path))

    registered = ingest.register(
        ctx,
        path,
        origin="synthetic-test",
    )

    # Step 2: Create a structured dataset fact.
    fact = ingest.DatasetFact(
        name="Open X-Embodiment",
        collection=["Teleoperation"],
        quote=quote,
        page=1,
    )

    # Step 3: Copy the complete dataset ontology hierarchy.
    for domain in ("datasets", "vla-datasets"):
        shutil.copytree(
            STARTER / "kdb" / "ontology" / domain,
            ctx.root / "ontology" / domain,
            dirs_exist_ok=True,
        )

    # Step 4: Write the dataset row.
    rows = ingest.write_rows(ctx, registered, [fact])

    iri = ctx.iri_base + "datasets/open-x-embodiment"

    assert rows == [f"datasets/{iri}"]

    # Step 5: Verify the stored data.
    saved = ctx.lake.con.execute(
        "SELECT title, collection, evidence FROM datasets WHERE iri = ?",
        [iri],
    ).fetchone()

    assert saved is not None
    assert saved[0] == "Open X-Embodiment"

    expected_collection_iri = "https://kdb.aegean.ai/vla-datasets/collection/teleoperation"

    assert expected_collection_iri in str(saved[1])
    assert saved[2]

    # Step 6: Validate the dataset against the ontology.
    checked = ingest.check(ctx, rows)

    assert checked.errors == [], [(p.rule, p.message) for p in checked.errors]

    assert checked.warnings == [], [(p.rule, p.message) for p in checked.warnings]


def test_ingest_all_five_tables(ctx, paper):
    title = "Synthetic VLA Research Study"

    dataset_quote = "The Test Robot Dataset was collected through teleoperation."
    training_quote = "OpenVLA was pretrained on the Test Robot Dataset."

    # Step 1: Create a synthetic research paper.
    pdf = FPDF(unit="pt", format="letter")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)

    lines = [
        title,
        QUOTE,
        RESULT_QUOTE,
        dataset_quote,
        training_quote,
        *TERM_QUOTES.values(),
    ]

    for i, line in enumerate(lines):
        pdf.text(72, 100 + 20 * i, line)

    # Use the existing temporary test-paper path.
    pdf.output(str(paper))

    # Step 2: Prepare the complete ontology hierarchy.
    seed_robotics_terms(ctx)

    for domain in ("datasets", "vla-datasets"):
        shutil.copytree(
            STARTER / "kdb" / "ontology" / domain,
            ctx.root / "ontology" / domain,
            dirs_exist_ok=True,
        )

    # Step 3: Simulate AI extraction for all five tables.
    response = {
        "paper_title": title,
        "models": [
            {
                "name": "OpenVLA",
                "quote": QUOTE,
                "page": 1,
            }
        ],
        "datasets": [
            {
                "name": "Test Robot Dataset",
                "collection": ["Teleoperation"],
                "quote": dataset_quote,
                "page": 1,
            }
        ],
        "training": [
            {
                "model": "OpenVLA",
                "dataset": "Test Robot Dataset",
                "role": "Pretraining",
                "quote": training_quote,
                "page": 1,
            }
        ],
        "results": [
            {
                "model": "OpenVLA",
                "value": 53.7,
                "metric": "success rate",
                "task": "Pick and place",
                "benchmark": "LIBERO",
                "suite": "LIBERO-Long",
                "embodiment": "Franka Panda",
                "trials_reported": False,
                "quote": RESULT_QUOTE,
                "page": 1,
            }
        ],
    }

    model, _ = scripted(response)
    agent = ingest.make_agent(model)

    # Step 4: Run the complete ingestion pipeline.
    done = ingest.ingest(
        ctx,
        paper,
        agent,
        context=32768,
    )

    # Step 5: Verify all five tables received rows.
    expected_tables = {
        "papers",
        "models",
        "datasets",
        "trained_on",
        "results",
    }

    written_tables = {row.split("/", 1)[0] for row in done.rows}

    assert written_tables == expected_tables
    assert len(done.rows) == 5
    assert len(done.facts) == 4

    # Step 6: Verify the saved paper title.
    saved_title = ctx.lake.con.execute("SELECT title FROM papers").fetchone()

    assert saved_title == (title,)

    # Step 7: Confirm the stored rows pass validation.
    assert done.checked.errors == [], [(p.rule, p.message) for p in done.checked.errors]

    assert done.checked.warnings == [], [(p.rule, p.message) for p in done.checked.warnings]


def test_rejects_incorrect_result_value(ctx, paper):
    registered = ingest.register(ctx, paper)

    fact = ingest.ResultFact(
        model="OpenVLA",
        value=99.9,
        metric="success rate",
        quote=RESULT_QUOTE,
        page=1,
    )

    with pytest.raises(ValueError, match="99.9"):
        ingest.write_rows(ctx, registered, [fact])


def test_invalid_result_triggers_model_retry(tmp_path):
    from fpdf import FPDF
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from kdb_tools.agent import Chunk
    from kdbagent.ingest import make_agent

    # Create a small PDF containing the correct value.
    quote = "OpenVLA achieved 80% success."
    pdf_path = tmp_path / "test_paper.pdf"

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.cell(0, 10, quote)
    pdf.output(str(pdf_path))

    calls = []

    def respond(messages, info):
        calls.append(1)

        if len(calls) == 1:
            value = 99.9  # Incorrect result
        else:
            # Confirm the model received the validation error.
            assert any("These numerical results could not be verified" in str(msg) for msg in messages)
            value = 80.0  # Corrected result

        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    {
                        "results": [
                            {
                                "model": "OpenVLA",
                                "value": value,
                                "metric": "success rate",
                                "quote": quote,
                                "page": 1,
                            }
                        ]
                    },
                )
            ]
        )

    agent = make_agent(FunctionModel(respond), root=tmp_path)

    result = agent.run_sync(
        "Extract the success rate.",
        deps=Chunk(pdf_path, [1]),
    )

    assert len(calls) == 2
    assert result.output.results[0].value == 80.0


def test_oversized_prompt_rejected_before_model(tmp_path):
    from fpdf import FPDF
    from pydantic_ai.models.function import FunctionModel
    from kdb_tools import guard
    from kdbagent import ingest

    # Create a small valid PDF.
    pdf_path = tmp_path / "test_paper.pdf"

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.cell(0, 10, "Test paper")
    pdf.output(str(pdf_path))

    calls = []

    def respond(messages, info):
        calls.append(1)
        raise AssertionError("The model should not be called")

    agent = ingest.make_agent(FunctionModel(respond))

    # Deliberately provide too little context for this request.
    large_prompt = "Extract information from this paper. " * 10000

    with pytest.raises(guard.PromptTooLong):
        ingest.extract(
            agent,
            pdf_path,
            [1],
            large_prompt,
            context=32768,
        )

    assert calls == []

    # Verify the request was blocked before reaching the model.
    assert len(calls) == 0


def test_prompt_guard_runs_again_after_retry(tmp_path, monkeypatch):
    from fpdf import FPDF
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from kdb_tools import guard
    from kdbagent import ingest

    pdf_path = tmp_path / "test_paper.pdf"
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.cell(0, 10, "OpenVLA is a robot model.")
    pdf.output(str(pdf_path))

    model_calls = []
    guard_calls = []
    original_check = guard.check

    def check_size(text, context):
        guard_calls.append(1)

        # Simulate an oversized request after validation feedback.
        if len(guard_calls) == 2:
            raise guard.PromptTooLong("Retry request exceeds context")

        return original_check(text, context)

    monkeypatch.setattr(ingest.guard, "check", check_size)

    def respond(messages, info):
        model_calls.append(1)
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    {
                        "facts": [
                            {
                                "entity": "OpenVLA",
                                "kind": "model",
                                "sentence": "Incorrect evidence",
                                "quote": "This quote does not exist.",
                                "page": 1,
                            }
                        ]
                    },
                )
            ]
        )

    agent = ingest.make_agent(FunctionModel(respond))

    with pytest.raises(guard.PromptTooLong):
        ingest.extract(agent, pdf_path, [1], "Extract facts.")

    assert len(guard_calls) == 2
    assert len(model_calls) == 1



def test_dataset_preserves_information_from_two_papers(ctx, paper):
    import json

    # Load the complete collection-method ontology.
    for domain in ("datasets", "vla-datasets"):
        shutil.copytree(
            STARTER / "kdb" / "ontology" / domain,
            ctx.root / "ontology" / domain,
            dirs_exist_ok=True,
        )

    def create_paper(filename, quote):
        path = paper.parent / filename

        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        pdf.cell(0, 10, quote)
        pdf.output(str(path))

        return ingest.register(ctx, path, origin="synthetic-test")

    # Paper A: First observation about the dataset.
    quote_a = "Test Robot Dataset (TRD) was collected through teleoperation."
    paper_a = create_paper("paper-a.pdf", quote_a)

    fact_a = ingest.DatasetFact(
        name="Test Robot Dataset",
        aliases=["TRD"],
        description="Robot demonstrations collected through teleoperation.",
        collection=["Teleoperation"],
        quote=quote_a,
        page=1,
    )

    ingest.write_rows(ctx, paper_a, [fact_a])

    # Paper B: Additional information about the same dataset.
    quote_b = "Test Robot Dataset (RobotData) pools data across robot embodiments."
    paper_b = create_paper("paper-b.pdf", quote_b)

    fact_b = ingest.DatasetFact(
        name="Test Robot Dataset",
        aliases=["RobotData"],
        description="Robot data pooled across multiple embodiments.",
        collection=["Cross-embodiment pooling"],
        quote=quote_b,
        page=1,
    )

    ingest.write_rows(ctx, paper_b, [fact_b])

    # Only one dataset row should exist.
    iri = ctx.iri_base + "datasets/test-robot-dataset"

    saved = ctx.lake.con.execute(
        "SELECT aliases, description, collection, evidence "
        "FROM datasets WHERE iri = ?",
        [iri],
    ).fetchone()

    assert saved is not None

    aliases, description, collection, evidence = saved

    def decode(value):
        return json.loads(value) if isinstance(value, str) else value

    aliases = decode(aliases)
    collection = decode(collection)
    evidence = decode(evidence)

    # Preserve aliases from both papers.
    assert set(aliases) == {"TRD", "RobotData"}

    # Preserve the original description.
    assert description == fact_a.description

    # Preserve both collection methods.
    assert len(collection) == 2

    # Preserve the PDF evidence from both papers.
    assert len(evidence) == 2
    assert {ev["sha256"] for ev in evidence} == {
        paper_a.sha256,
        paper_b.sha256,
    }

    # Confirm no duplicate dataset was created.
    count = ctx.lake.con.execute(
        "SELECT COUNT(*) FROM datasets WHERE iri = ?",
        [iri],
    ).fetchone()[0]

    assert count == 1


def test_ingest_highlights_the_selected_openvla_oft_cell(ctx, caplog):
    relative_pdf = Path('kdb/papers/2502.19645.pdf')
    source = STARTER / relative_pdf
    if not source.is_file():
        pytest.skip('requires the course-pinned OpenVLA-OFT PDF')
    pdf = ctx.root / 'papers' / source.name
    shutil.copyfile(source, pdf)
    shutil.copytree(
        STARTER / 'kdb' / 'ontology' / 'robotics',
        ctx.root / 'ontology' / 'robotics',
        dirs_exist_ok=True,
    )

    model_iri = ctx.iri_base + 'models/openvla-oft'
    params = {'class_iri': MODEL, 'rows': [{'iri': model_iri, 'title': 'OpenVLA-OFT'}]}
    action = UpsertObjects()
    action.submit(ctx, params, action.dry_run(ctx, params))

    expected_bbox = [448.52, 365.44, 462.01, 373.15]
    tools = KdbTools(ctx.root, ctx=ctx)
    assert len(tools.find_value('2502.19645', 6, '94.5').boxes) == 3

    oft_result = {
        'model': 'OpenVLA-OFT (OpenVLA (fine-tuned) + PD&AC, Cont-L1) (ours)',
        'metric': 'success rate (%)', 'value': 94.5,
        'quote': '94.5', 'page': 6, 'cell_bbox': [448.5, 365.4, 462.0, 373.2],
        'task': 'Long-horizon manipulation', 'benchmark': 'LIBERO',
        'suite': 'LIBERO-Long', 'embodiment': 'Franka Panda',
        'trials': 500, 'trials_reported': True,
    }
    variant = "OpenVLA (fine-tuned) + PD & AC"
    variant_result = dict(
        oft_result, model=variant, value=86.5, quote="86.5",
        cell_bbox=[448.52, 551.62, 462.01, 559.33],
    )
    incomplete_label = dict(variant_result, model="OpenVLA (fine-tuned)")
    model, _ = scripted({"results": [oft_result, incomplete_label, variant_result]})
    agent = ingest.make_agent(model, root=ctx.root)
    facts = ingest.extract(agent, pdf, [6], 'Extract the wrist-camera and proprioception result.')
    paper = ingest.register(ctx, pdf)
    ingest.write_paper_row(ctx, paper, "Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success", "v2")
    paths = ingest.write_rows(ctx, paper, facts.results)
    variant_iri = ctx.iri_base + "models/openvla-fine-tuned-pd-ac"
    assert f"models/{variant_iri}" in paths
    assert "model label could not be verified" in caplog.text
    path, variant_path = [path for path in paths if path.startswith("results/")]
    row = tools.get_object(path.split('/', 1)[1])

    assert row['model'] == model_iri
    assert row['evidence'] == [{
        'sha256': paper.sha256, 'page': 6, 'value': '94.5', 'bbox': expected_bbox,
    }]
    variant_model = tools.get_object(variant_iri)
    assert variant_model["title"] == variant
    assert variant_model["evidence"][0]["quote"] == variant
    assert tools.get_object(variant_path.split("/", 1)[1])["model"] == variant_iri
    assert ctx.lake.con.execute(
        "SELECT count(*) FROM results r LEFT JOIN models m ON r.model = m.iri WHERE m.iri IS NULL"
    ).fetchone() == (0,)
    assert not G.ground(ctx.root, pages=paths, lake=ctx.lake, store=ctx.store).errors

    source = STARTER / "reviewed_results" / "openvla-oft-trials.json"
    snapshot = ctx.lake.snapshot()
    assert reviewed_trials.replay(ctx, source) == []
    assert ctx.lake.snapshot() == snapshot
    assert reviewed_trials.replay(ctx, source, apply=True) == [path]
    updated = tools.get_object(path.split("/", 1)[1])
    assert updated["evidence"][0] == row["evidence"][0]
    assert updated["evidence"][1]["page"] == 6
    assert "500 trials for each task suite" in updated["evidence"][1]["quote"]
    assert updated["trials"] == 500
    assert len(tools.get_object(variant_path.split("/", 1)[1])["evidence"]) == 1
    snapshot = ctx.lake.snapshot()
    assert reviewed_trials.replay(ctx, source, apply=True) == []
    assert ctx.lake.snapshot() == snapshot



def test_fine_tuning_quote_separates_the_starting_weights_from_the_result():
    source = "Using the training data, we fine-tuned a new model starting from the official OpenVLA weights."
    original = ingest.TrainingFact(page=1, quote=source, dataset="Training data", model="OpenVLA")
    assert ingest.training_evidence_problems(ingest.ChunkFacts(training=[original]))
    same_model = original.model_copy(update={"starting_checkpoint": "OpenVLA"})
    assert ingest.training_evidence_problems(ingest.ChunkFacts(training=[same_model]))
    fine_tuned_model = same_model.model_copy(update={"model": "Post-trained OpenVLA"})
    assert ingest.training_evidence_problems(ingest.ChunkFacts(training=[fine_tuned_model])) == []



def test_ingest_retries_a_rejected_chunk_one_page_at_a_time(paper, tmp_path, caplog):
    labels = ("Atlas Policy uses training data.", "Wilson Policy uses training data.")
    doc = FPDF()
    for label in labels:
        doc.add_page()
        doc.set_font("Helvetica", size=12)
        doc.text(10, 20, label)
    doc.output(str(paper))

    attempts = []

    def respond(messages, info):
        prompt = next(part.content for message in messages for part in message.parts
                      if isinstance(part, UserPromptPart))
        pages = [page for page in (1, 2) if f"=== page {page} ===" in prompt]
        attempts.append(pages)
        quote = "Unsupported statement." if len(pages) == 2 else labels[pages[0] - 1]
        output = {"models": [{"name": "Policy", "page": pages[0], "quote": quote}]}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, output)])

    agent = ingest.make_agent(FunctionModel(respond), root=paper.parents[1])
    checkpoints = tmp_path / "checkpoints"
    result = ingest.collect_chunk_facts(agent, paper, 32768, 2, checkpoint_dir=checkpoints)
    assert [model.quote for model in result.models] == list(labels)
    assert attempts == [[1, 2]] * 3 + [[1], [2]]
    assert "Unsupported statement." in caplog.text
    assert sorted(file.name.split("-")[1:3] for file in checkpoints.glob("*.json")) == [["1", "1"], ["2", "2"]]
