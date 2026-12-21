from pathlib import Path

import pdfplumber
import pytest
from fpdf import FPDF
from kdb_tools.locate import find_quote

from kdbagent import ingest
from kdbagent.reviewed_results import Manifest, _reviewed_table
from kdbagent.result_tables import _is_change_row, extract_result_tables


PAPERS = Path(__file__).resolve().parents[1] / "kdb" / "papers"


def test_reviewed_layout_selects_rt_x_headline_and_ablation_rows():
    pdf = PAPERS / "2310.08864.pdf"
    if not pdf.is_file():
        pytest.skip("requires the course-pinned RT-X PDF")
    manifest = PAPERS.parents[1] / "reviewed_results" / "tables.json"
    reviews = Manifest.model_validate_json(manifest.read_text()).reviews
    review, = [item for item in reviews if item.paper == "2310.08864" and item.setup.table == "Table II"]
    with pdfplumber.open(pdf) as doc:
        page = doc.pages[5]
        table = _reviewed_table(page, review.setup, review.layout)
        assert [(cell.model, cell.column, cell.value) for cell in table.cells] == [
            ("RT-2", "Emergent Skills Evaluation", 27.3),
            ("RT-2", "RT-2 Generalization Evaluation", 62.0),
            ("RT-2-X", "Emergent Skills Evaluation", 75.8),
            ("RT-2-X", "RT-2 Generalization Evaluation", 61.0),
            ("RT-2-X (55B, without Bridge)", "Emergent Skills Evaluation", 42.8),
            ("RT-2-X (55B, without Bridge)", "RT-2 Generalization Evaluation", 54.0),
            ("RT-2-X (5B, history 2, web co-training)", "Emergent Skills Evaluation", 44.4),
            ("RT-2-X (5B, history 2, web co-training)", "RT-2 Generalization Evaluation", 52.0),
            ("RT-2-X (5B, no history, web co-training)", "Emergent Skills Evaluation", 14.5),
            ("RT-2-X (5B, no history, web co-training)", "RT-2 Generalization Evaluation", 30.0),
            ("RT-2-X (5B, history 2, from scratch)", "Emergent Skills Evaluation", 0.0),
            ("RT-2-X (5B, history 2, from scratch)", "RT-2 Generalization Evaluation", 1.0),
            ("RT-2-X (5B, history 2, web-pretrained, no web co-training)", "Emergent Skills Evaluation", 48.7),
            ("RT-2-X (5B, history 2, web-pretrained, no web co-training)", "RT-2 Generalization Evaluation", 47.0),
        ]
        assert all(list(cell.bbox) in find_quote(page, cell.quote) for cell in table.cells)


def test_reviewed_layout_keeps_rt_x_table_i_sites_and_sparse_baseline_separate():
    pdf = PAPERS / "2310.08864.pdf"
    if not pdf.is_file():
        pytest.skip("requires the course-pinned RT-X PDF")
    manifest = PAPERS.parents[1] / "reviewed_results" / "tables.json"
    reviews = Manifest.model_validate_json(manifest.read_text()).reviews
    review, = [item for item in reviews if item.paper == "2310.08864" and item.setup.table == "Table I"]
    with pdfplumber.open(pdf) as doc:
        page = doc.pages[4]
        table = _reviewed_table(page, review.setup, review.layout)
        sites = ("IRIS (Stanford)", "RAIL Lab (UCB)", "Google Robotic Lab")
        expected = {
            "Original Method": (13, 13),
            "RT-1": (40, 30, 92),
            "RT-1-X": (27, 27, 73),
            "RT-2-X (55B)": (50, 30, 91),
        }
        assert [(cell.model, cell.column, cell.value) for cell in table.cells] == [
            (model, site, value)
            for model, values in expected.items()
            for site, value in zip(sites, values)
        ]
        assert all(list(cell.bbox) in find_quote(page, cell.quote) for cell in table.cells)


@pytest.mark.parametrize(
    ("paper", "page_number", "label", "columns", "matrix"),
    [
        (
            "2409.12514", 4, "Table II",
            ("PlaceTennis", "FlipMug", "StackCubes", "CloseDrawer", "OpenBox", "Avg."),
            {
                "Diffusion Policy": (16.7, 30, 3.3, 73.3, 53.3, 35.3),
                "Multimodal Diffusion": (23.3, 13.3, 6.7, 36.7, 10.0, 18.0),
                "OpenVLA": (83.3, 51.7, 40, 85, 81.7, 68.3),
                "TinyVLA-S": (8.3, 6.7, 6.7, 60, 35, 23.3),
                "TinyVLA-B": (76.7, 76.7, 71.7, 81.7, 80, 77.4),
                "TinyVLA-H": (90, 98.3, 98.3, 96.7, 86.7, 94.0),
            },
        ),
        (
            "2212.06817", 10, "Table 2",
            ("Seen Tasks", "Unseen Tasks", "Distractors", "Backgrounds"),
            {
                "Gato": (65, 52, 43, 35),
                "BC-Z": (72, 19, 47, 41),
                "BC-Z XL": (56, 43, 23, 35),
                "RT-1": (97, 76, 83, 59),
            },
        ),
        (
            "2212.06817", 11, "Table 3",
            ("All", "L1", "L2", "L3"),
            {
                "Gato": (30, 63, 25, 0),
                "BC-Z": (45, 38, 50, 50),
                "BC-Z XL": (55, 63, 75, 38),
                "RT-1": (70, 88, 75, 50),
            },
        ),
        (
            "2501.15830", 8, "Table III",
            ("LIBERO-Spatial", "LIBERO-Object", "LIBERO-Goal", "LIBERO-Long", "Average"),
            {
                "Diffusion Policy from scratch": (78.3, 92.5, 68.3, 50.5, 72.4),
                "Octo fine-tuned": (78.9, 85.7, 84.6, 51.1, 75.1),
                "OpenVLA fine-tuned": (84.7, 88.4, 79.2, 53.7, 76.5),
                "TraceVLA fine-tuned": (84.6, 85.2, 75.1, 54.1, 74.8),
                "SpatialVLA fine-tuned": (88.2, 89.9, 78.6, 55.5, 78.1),
            },
        ),
        (
            "2411.19650", 6, "Table 2",
            ("Put Spoon on Towel", "Put Carrot on Plate", "Stack Green Block on Yellow Block",
             "Put Eggplant in Yellow Basket", "Average"),
            {
                "RT-1-X": (0.0, 4.2, 0.0, 0.0, 1.1),
                "Octo-Base": (15.8, 12.5, 0.0, 41.7, 17.5),
                "Octo-Small": (41.7, 8.2, 0.0, 56.7, 26.7),
                "OpenVLA": (4.2, 0.0, 0.0, 12.5, 4.2),
                "Ours": (71.7, 50.8, 15.0, 67.5, 51.3),
            },
        ),
    ],
)
def test_ruled_table_preserves_every_model_column_and_score(paper, page_number, label, columns, matrix):
    path = PAPERS / f"{paper}.pdf"
    if not path.exists():
        pytest.skip("requires the course-pinned PDF")
    with pdfplumber.open(path) as document:
        page = document.pages[page_number - 1]
        matches = [table for table in extract_result_tables(page) if table.label == label]
        assert len(matches) == 1
        table = matches[0]
        expected = {(model, column): value for model, row in matrix.items() for column, value in zip(columns, row)}
        assert {(c.model, c.column): c.value for c in table.cells} == expected
        assert len(table.cells) == len(expected)
        assert len({c.bbox for c in table.cells}) == len(expected)
        for cell in table.cells:
            assert cell.page == page_number
            assert list(cell.bbox) in find_quote(page, cell.quote)
            assert cell.aggregate == (cell.column in {"Avg.", "Average"})


def test_tables_side_by_side_keep_their_own_cells(tmp_path):
    path = tmp_path / "paired.pdf"
    pdf = FPDF(unit="pt", format="letter")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    for left, number, model, values in [(50, 1, "Alpha", (10, 20)), (320, 2, "Beta", (30, 40))]:
        pdf.text(left, 62, f"Table {number}: Success rates")
        for y in (70, 90, 112):
            pdf.line(left, y, left + 205, y)
        pdf.text(left + 4, 83, "Model")
        pdf.text(left + 100, 83, "Pick")
        pdf.text(left + 160, 83, "Stack")
        pdf.text(left + 4, 104, model)
        pdf.text(left + 106, 104, str(values[0]))
        pdf.text(left + 169, 104, str(values[1]))
    pdf.output(path)

    with pdfplumber.open(path) as document:
        tables = extract_result_tables(document.pages[0])
    assert {table.label: [(cell.model, cell.column, cell.value) for cell in table.cells] for table in tables} == {
        "Table 1": [("Alpha", "Pick", 10), ("Alpha", "Stack", 20)],
        "Table 2": [("Beta", "Pick", 30), ("Beta", "Stack", 40)],
    }


def test_paper_local_model_label_cannot_resolve_to_a_global_row():
    assert ingest.resolve_result_model_iri(None, "Ours", {"ours": {"https://example.com/models/ours"}}) is None


def test_benchmark_sections_require_matching_setup():
    path = PAPERS / "2506.01844.pdf"
    if not path.exists():
        pytest.skip("requires the course-pinned PDF")
    chunk, _ = next((chunk, prompt) for chunk, prompt in ingest.pdf_chunks(path) if 11 in chunk.pages)
    sections = {t.section: t for t in chunk.tables if t.label == "Table 2" and t.page == 11}
    assert set(sections) == {"LIBERO", "Meta-World"}
    assert len(sections["LIBERO"].cells) == 40
    assert len(sections["Meta-World"].cells) == 35
    suites = ("Spatial", "Object", "Goal", "Long")
    saved = ingest.ChunkFacts.model_validate({"table_setups": [{
        "table": "Table 2", "page": 11, "suite": "LIBERO", "metric": "Success Rate",
        "evidence": [{"page": 11, "quote": "Simulation benchmarks (LIBERO and Meta-World)."}],
        "columns": [{"column": suite, "suite": f"LIBERO-{suite}"} for suite in suites],
    }]})
    used = set()
    results = ingest.table_results(chunk, saved, used)
    assert len(results) == 32
    assert {r.suite for r in results} == {f"LIBERO-{suite}" for suite in suites}
    assert [(r.suite, r.value) for r in results if r.model == "SmolVLA (0.24B)"] == [
        ("LIBERO-Spatial", 87), ("LIBERO-Object", 93), ("LIBERO-Goal", 88), ("LIBERO-Long", 63),
    ]
    assert ingest.table_results(chunk, saved, used) == []


def test_long_caption_is_matched_within_its_column():
    path = PAPERS / "2505.06111.pdf"
    if not path.exists():
        pytest.skip("requires the course-pinned PDF")
    with pdfplumber.open(path) as doc:
        table, = [t for t in extract_result_tables(doc.pages[5]) if t.label == "Table I"]
        assert len(table.cells) == 30
        assert [c.value for c in table.cells if c.model == "OpenVLA" and not c.aggregate] == [
            84.7, 88.4, 79.2, 53.7,
        ]


def test_grouped_model_uses_only_the_qualifier_above_the_row():
    path = PAPERS / "2509.09674.pdf"
    if not path.exists():
        pytest.skip("requires the course-pinned PDF")
    with pdfplumber.open(path) as doc:
        bbox = max(find_quote(doc.pages[12], "17.3"), key=lambda box: box[1])
    evidence = {"page": 13, "bbox": bbox, "value": "17.3"}
    reference = "https://example.com/models/openvla-oft"
    labels = {"openvlaoft": {reference}}
    paper = ingest.Paper(path, "unused")
    assert ingest.resolve_grouped_result_model(
        paper, "OpenVLA-OFT (One-Trajectory SFT)", evidence, labels,
    ) == reference
    assert ingest.resolve_grouped_result_model(
        paper, "OpenVLA-OFT (Full-Trajectory SFT)", evidence, labels,
    ) is None


def test_ingest_chunk_includes_table_layout_when_it_fits():
    path = PAPERS / "2409.12514.pdf"
    if not path.exists():
        pytest.skip("requires the course-pinned PDF")

    def page_four_prompt(context):
        return next(prompt for chunk, prompt in ingest.pdf_chunks(path, context=context) if 4 in chunk.pages)

    prompt = page_four_prompt(32768)
    assert "Structured TABLE II:" in prompt
    assert "FlipMug: 98.3 @ [333.72, 617.43, 347.13, 625.1]" in prompt
    assert "StackCubes: 98.3 @ [380.85, 617.43, 394.26, 625.1]" in prompt
    assert "Avg. (aggregate): 94.0" in prompt
    assert ingest.RESULT_TABLE_CAPTION.search("TABLE II: Quantitative results in real-world experiments.")

    limit = 10000
    fallback = page_four_prompt(limit)
    assert "=== page 4 ===" in fallback
    assert "Structured TABLE II:" not in fallback


def test_ingest_builds_grouped_scores_from_a_shared_setup():
    path = PAPERS / "2501.15830.pdf"
    if not path.exists():
        pytest.skip("requires the course-pinned PDF")

    chunk, prompt = next((chunk, text) for chunk, text in ingest.pdf_chunks(path) if 8 in chunk.pages)
    assert "Structured TABLE III:" in prompt
    output = ingest.ChunkFacts.model_validate({"table_setups": [{
        "table": "Table III", "page": 8, "benchmark": "LIBERO",
        "evidence": [{"page": 8, "quote": "LIBERO Simulation Benchmark Results"}],
        "columns": [
            {"column": column, "suite": column}
            for column in ("LIBERO-Spatial", "LIBERO-Object", "LIBERO-Goal", "LIBERO-Long")
        ],
    }]})
    occupied = set()
    facts = ingest.table_results(chunk, output, occupied)
    assert len(facts) == 20
    assert {fact.metric for fact in facts} == {"success rate"}
    assert {fact.page for fact in facts} == {8}
    assert all(fact.cell_bbox and fact.suite in {"LIBERO-Spatial", "LIBERO-Object", "LIBERO-Goal", "LIBERO-Long"}
               for fact in facts)
    assert ingest.table_results(chunk, output, occupied) == []


def test_rt1_prompt_pulls_cited_hardware_context_from_earlier_pages():
    path = PAPERS / "2212.06817.pdf"
    if not path.exists():
        pytest.skip("requires the course-pinned PDF")
    chunk, prompt = next((chunk, text) for chunk, text in ingest.pdf_chunks(path) if 10 in chunk.pages)
    assert 4 in chunk.setup_pages
    assert 4 not in chunk.pages
    setup = prompt.split("=== Preceding page", 1)[0]
    assert "PDF page 4:" in setup
    assert "We use mobile manipulators from Everyday" in setup

    output = ingest.ChunkFacts.model_validate({"table_setups": [{
        "table": "Table 2", "page": 10, "embodiment": "Google Robot",
        "evidence": [{"page": 4, "quote": "We use mobile manipulators from Everyday Robots"}],
        "metric": "success rate",
        "columns": [{"column": "Distractors", "perturbation": "Object distractor"}],
    }]})
    facts = ingest.table_results(chunk, output, set())
    assert len(facts) == 16
    assert all(fact.embodiment == "Google Robot" for fact in facts)
    assert sum(fact.perturbation == "Object distractor" for fact in facts) == 4

    output.table_setups[0].evidence[0].quote = "All experiments used a different robot."
    assert ingest.table_results(chunk, output, set()) == []


def test_libero_profile_only_uses_conditions_with_verified_sources(tmp_path):
    from shutil import copyfile

    from kdbagent.result_conditions import grounded_benchmark_conditions

    sources = ("2306.03310", "2502.19645")
    if any(not (PAPERS / f"{paper}.pdf").is_file() for paper in sources):
        pytest.skip("requires the course-pinned source PDFs")
    folder = tmp_path / "papers"
    folder.mkdir()
    base = "https://kdb.aegean.ai/robotics/"
    key = (base + "benchmarks/libero", base + "benchmarks/libero-long")
    assert grounded_benchmark_conditions(tmp_path)[key] == {}
    copyfile(PAPERS / "2306.03310.pdf", folder / "2306.03310.pdf")
    assert grounded_benchmark_conditions(tmp_path)[key] == {"task": base + "tasks/manipulation"}
    copyfile(PAPERS / "2502.19645.pdf", folder / "2502.19645.pdf")
    assert grounded_benchmark_conditions(tmp_path)[key] == {
        "task": base + "tasks/manipulation", "embodiment": base + "embodiments/franka-panda",
    }


def test_trial_scope_distinguishes_collective_total_from_per_result_count():
    from kdbagent.result_conditions import TableSetup, is_collective_trial_count

    setup = TableSetup.model_validate({
        "table": "Table 2", "page": 9, "trials": 500,
        "evidence": [{"page": 9, "quote": "Each method is evaluated on four task suites over 500 trials."}],
    })
    assert is_collective_trial_count(setup)
    setup.evidence[0].quote += " This is 500 trials per method."
    assert is_collective_trial_count(setup)
    setup.evidence[0].quote = "We evaluate each model for 500 trials per task suite."
    assert not is_collective_trial_count(setup)


def test_final_scores_remain_in_their_printed_evaluation_setup():
    path = PAPERS / "2405.05941.pdf"
    if not path.exists():
        pytest.skip("requires the course-pinned PDF")
    with pdfplumber.open(path) as document:
        page = document.pages[18]
        sections = {table.section: table for table in extract_result_tables(page) if table.label == "Table V"}
        assert set(sections) == {"Real Eval", "SIMPLER Eval (Visual Matching)"}
        assert {name: len(table.cells) for name, table in sections.items()} == {
            "Real Eval": 12, "SIMPLER Eval (Visual Matching)": 12,
        }
        simulation = sections["SIMPLER Eval (Visual Matching)"]
        assert [cell.value for cell in simulation.cells if cell.model == "Octo-Base"] == [0.125, 0.083, 0.0, 0.431]
        assert [cell.value for cell in sections["Real Eval"].cells if cell.model == "Octo-Base"] == [
            0.333, 0.25, 0.0, 0.233,
        ]
        assert len({cell.bbox for table in sections.values() for cell in table.cells}) == 24
        for cell in simulation.cells:
            assert list(cell.bbox) in find_quote(page, cell.quote)
            assert not cell.column.startswith("Grasp ")

    chunk = ingest.PdfChunk(path, [19], tables=list(sections.values()), setup_pages=[19])
    data = ingest.ChunkFacts.model_validate({"table_setups": [{
        "page": 19, "table": "Table V", "section": "SIMPLER Eval (Visual Matching)",
        "benchmark": "SIMPLER", "suite": "SIMPLER", "embodiment": "WidowX 250",
        "trials_reported": False,
        "evidence": [{"page": 19, "quote": "SIMPLER Eval (Visual Matching)"}],
    }]})
    results = ingest.table_results(chunk, data, set())
    assert len(results) == 12
    assert {tuple(fact.cell_bbox) for fact in results} == {cell.bbox for cell in simulation.cells}
    data.table_setups[0].section = None
    assert ingest.table_results(chunk, data, set()) == []


def test_suite_match_requires_unambiguous_table_evidence():
    path = PAPERS / "2409.12514.pdf"
    if not path.exists():
        pytest.skip("requires the course-pinned TinyVLA PDF")
    chunk, _ = next((chunk, prompt) for chunk, prompt in ingest.pdf_chunks(path) if 4 in chunk.pages)
    quote = "We evaluate each model 20 trials per task in single arm setting."
    sources = {(4, quote): {"Single arm", "Different suite"}}
    setup = ingest.TableSetup(
        table="Table II", page=4, metric="success rate", evidence=[{"page": 4, "quote": quote}],
    )
    result = ingest.table_results(chunk, ingest.ChunkFacts(table_setups=[setup]), set(), suite_sources=sources)
    assert len(result) == 30
    assert all(fact.suite is None for fact in result)

    sources[(4, quote)] = {"Single arm"}
    other = setup.model_copy(update={"table": "Table III"})
    result = ingest.table_results(
        chunk, ingest.ChunkFacts(table_setups=[setup, other]), set(), suite_sources=sources,
    )
    assert len(result) == 39
    assert all(fact.suite is None for fact in result)


def test_seed_iterations_do_not_supply_a_trial_count():
    from kdbagent.result_conditions import is_collective_trial_count

    setup = ingest.TableSetup(
        table="Table 1", page=1, trials=15, evidence=[{
            "page": 1, "quote": "We used 3 seeds and averaged the success rate over five iterations.",
        }],
    )
    assert is_collective_trial_count(setup)
    setup.evidence[0].quote += " There were 15 trials per task."
    assert not is_collective_trial_count(setup)


def test_smolvla_long_horizon_task_override_is_grounded_and_paper_scoped(tmp_path):
    from shutil import copyfile

    from kdbagent.result_conditions import grounded_benchmark_conditions

    folder = tmp_path / "papers"
    folder.mkdir()
    for paper in ("2306.03310", "2502.19645", "2506.01844"):
        source = PAPERS / f"{paper}.pdf"
        if not source.is_file():
            pytest.skip("requires the course-pinned source PDFs")
        if paper != "2506.01844":
            copyfile(source, folder / source.name)
    base = "https://kdb.aegean.ai/robotics/"
    libero = base + "benchmarks/libero"
    long = (libero, libero + "-long")
    baseline = grounded_benchmark_conditions(tmp_path)
    assert grounded_benchmark_conditions(tmp_path, paper_id="2506.01844")[long] == baseline[long]

    copyfile(PAPERS / "2506.01844.pdf", folder / "2506.01844.pdf")
    general = grounded_benchmark_conditions(tmp_path, paper_id="2502.19645")
    smolvla = grounded_benchmark_conditions(tmp_path, paper_id="2506.01844")
    assert general[long] == {
        "task": base + "tasks/manipulation",
        "embodiment": base + "embodiments/franka-panda",
    }
    assert smolvla[long] == {
        **general[long],
        "task": base + "tasks/long-horizon-manipulation",
    }
    assert all(conditions == smolvla[key] for key, conditions in general.items() if key != long)


def test_smolvla_alias_requires_matching_paper_and_both_quotes(tmp_path):
    from shutil import copyfile

    real = PAPERS / "2506.01844.pdf"
    if not real.is_file():
        pytest.skip("requires the course-pinned source PDF")
    facts = ingest.grounded_model_alias_facts(ingest.Paper(real, ""))
    assert [(fact.page, fact.name, fact.aliases) for fact in facts] == [
        (10, "SmolVLA", ["SmolVLA (0.45B)"]),
        (11, "SmolVLA", ["SmolVLA (0.45B)"]),
    ]

    other = tmp_path / "other.pdf"
    copyfile(real, other)
    assert ingest.grounded_model_alias_facts(ingest.Paper(other, "")) == []

    document = FPDF(unit="pt")
    document.set_font("Helvetica", size=11)
    for _ in range(11):
        document.add_page()
    document.text(50, 100, "SmolVLA (0.45B)")
    missing_statement = tmp_path / real.name
    document.output(missing_statement)
    assert ingest.grounded_model_alias_facts(ingest.Paper(missing_statement, "")) == []



def test_grouped_suites_keep_model_headings_on_a_continued_page():
    source = PAPERS / "2510.13626.pdf"
    if not source.is_file():
        pytest.skip("requires the course-pinned LIBERO-Plus PDF")
    with pdfplumber.open(source) as doc:
        first, = extract_result_tables(doc.pages[30])
        second, = extract_result_tables(doc.pages[31], previous=[first])
        assert first.label == second.label == "Table 10"
        observations = [cell for table in (first, second) for cell in table.cells if not cell.aggregate]
        assert len(observations) == 352
        tests = [(31, "OpenVLA", "Spatial", "Camera", 0.0),
                 (32, "π 0", "Spatial", "Camera", 17.8),
                 (32, "π 0-Fast", "Long", "Language", 43.6),
                 (32, "Ours", "Long", "Total", 77.7)]
        for page, model, suite, column, value in tests:
            cell, = [cell for cell in observations
                     if (cell.page, cell.model, cell.suite, cell.column) == (page, model, suite, column)]
            assert cell.value == value
            assert list(cell.bbox) in find_quote(doc.pages[page - 1], cell.quote)



def test_post_training_references_keep_the_baseline_and_test_benchmark_separate():
    source = PAPERS / "2510.13626.pdf"
    if not source.is_file():
        pytest.skip("requires the course-pinned LIBERO-Plus PDF")
    facts = ingest.ChunkFacts(
        models=[
            ingest.ModelFact(name="Ours (OpenVLA-OFT + PT)", page=8, aliases=["OpenVLA-OFT_m"],
                             quote="Using this dataset, we conducted mixed fine-tuning starting from the official OpenVLA-OFT weights."),
            ingest.ModelFact(name="OpenVLA-OFT_m", page=9, quote="OpenVLA-OFT_m"),
            ingest.ModelFact(name="OpenVLA-OFTs", page=15,
                             quote="B.2 OpenVLA (Kim et al., 2024) and OpenVLA-OFTs (Kim et al., 2025)"),
        ],
        datasets=[
            ingest.DatasetFact(name="LIBERO-Plus", page=18, quote="test-only benchmark"),
            ingest.DatasetFact(name="LIBERO generalized training dataset", page=8, quote="automated generalization pipeline"),
            ingest.DatasetFact(name="LIBERO-Plus generalized training dataset", page=19, quote="wide range of task variations"),
        ],
        training=[
            ingest.TrainingFact(model="Ours", dataset="generalized dataset", page=8,
                                quote="Using this dataset, we conducted mixed fine-tuning starting from the official OpenVLA-OFT weights."),
            ingest.TrainingFact(model="OpenVLA-OFT_m", dataset="LIBERO-Plus generalized training dataset", page=20,
                                quote="Using this dataset, we performed mixed fine-tuning based on the official OpenVLA-OFT weights."),
            ingest.TrainingFact(model="OpenVLA-OFT_m", dataset="LIBERO", page=16, quote="an unrelated training claim"),
        ],
    )
    ingest.resolve_post_training_references(ingest.Paper(source, ""), facts)
    assert [(fact.name, fact.aliases) for fact in facts.models] == [
        ("LIBERO-Plus post-trained OpenVLA-OFT", []), ("OpenVLA-OFT_m", []),
    ]
    assert [fact.name for fact in facts.datasets] == ["LIBERO-Plus"] + ["LIBERO-Plus generalized training dataset"] * 2
    assert [(fact.model, fact.dataset) for fact in facts.training] == [
        ("LIBERO-Plus post-trained OpenVLA-OFT", "LIBERO-Plus generalized training dataset"),
        ("LIBERO-Plus post-trained OpenVLA-OFT", "LIBERO-Plus generalized training dataset"),
        ("OpenVLA-OFT_m", "LIBERO"),
    ]



@pytest.mark.parametrize(("parts", "expected"), [
    (["↓", "75.4", "↓", "72.4"], True),
    (["↑37.2", "↑8.6", "—"], True),
    (["Policy", "91.2", "↑", "4.5"], False),
    (["76.5", "1.1", "4.1"], False),
])
def test_arrow_marked_comparison_rows(parts, expected):
    assert _is_change_row([{"text": token} for token in parts]) is expected


@pytest.mark.parametrize(("page", "label", "count", "examples"), [
    (3, "Table 1", 80, [
        ("OpenVLA", "Original", 76.5),
        ("OpenVLA", "Camera", 1.1),
        ("π 0 -fast", "Original", 85.5),
    ]),
    (9, "Table 2", 88, [
        ("Openvla-OFT_m", "Total", 67.9),
        ("Ours", "Total", 79.5),
        ("Ours", "Camera", 92.8),
    ]),
])
def test_comparison_tables_keep_primary_scores_and_exact_boxes(page, label, count, examples):
    source = PAPERS / "2510.13626.pdf"
    if not source.is_file():
        pytest.skip("requires the course-pinned LIBERO-Plus PDF")
    with pdfplumber.open(source) as doc:
        view = doc.pages[page - 1]
        table, = [table for table in extract_result_tables(view) if table.label == label]
        assert len(table.cells) == count
        assert len({(cell.model, cell.column) for cell in table.cells}) == count
        for model, column, value in examples:
            cell, = [cell for cell in table.cells if (cell.model, cell.column) == (model, column)]
            assert cell.value == value
            assert list(cell.bbox) in find_quote(view, cell.quote)


def test_grounded_comparison_setup_corrects_benchmark_scope():
    from kdbagent.result_conditions import grounded_table_setups

    pdf = PAPERS / "2510.13626.pdf"
    if not pdf.is_file():
        pytest.skip("requires the course-pinned LIBERO-Plus PDF")
    setups = grounded_table_setups(pdf)
    assert set(setups) == {(3, "table 1"), (9, "table 2")}
    for page, label, benchmark, total in [
        (3, "table 1", "LIBERO", None), (9, "table 2", "LIBERO-Plus", "Perturbation"),
    ]:
        setup = setups[page, label]
        with pdfplumber.open(pdf) as doc:
            table, = [table for table in extract_result_tables(doc.pages[page - 1])
                      if table.label.casefold() == label]
        chunk = ingest.PdfChunk(pdf, [page], tables=[table], setup_pages=[ref.page for ref in setup.evidence])
        facts = ingest.table_results(chunk, ingest.ChunkFacts(table_setups=[setup]), set())
        assert len(facts) == len(table.cells)
        assert all(fact.benchmark == fact.suite == benchmark for fact in facts)
        matches = [fact for fact in facts if fact.model == "OpenVLA"
                   and fact.value == (76.5 if page == 3 else 15.6)]
        assert len(matches) == 1 and matches[0].perturbation == total
