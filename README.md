# Physical AI Knowledge Base Agent

**Ankit Goyal**

This command-line agent answers questions about robot learning using a knowledge base built from 30 vision-language-action research papers. Answers cite the exact passage or table cell in the source PDF. The agent also incorporates new papers into the existing knowledge base.

## What I built

- **Paper ingestion.** Built a Python pipeline with Pydantic AI that extracts model details, training datasets, and benchmark results and links each finding to its location in the source PDF.
- **Incremental updates.** Implemented DuckLake updates that merge new findings into existing records, preserve earlier citations, and record the test conditions behind benchmark results.
- **Command-line Q&A.** Extended the course starter to show highlighted PDF evidence, save answers with validated citations for reuse, and filter question history by source paper.

[Watch the demo](https://drive.google.com/drive/folders/1Vx8oh1jFeWZvOni61Y2KonkV9lRdjz9q?usp=drive_link) · [Read the held-out paper update report](https://drive.google.com/file/d/12LfeI5zsrnwQw0cXrZZyXBB4WBLgXyeC/view?usp=drive_link)

## Run the demo locally

You’ll need Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), and an OpenRouter API key or another OpenAI-compatible model endpoint.

1. From the repository root, install the dependencies.

   ```sh
   cd project/my-kdb-agent
   uv sync
   ```

2. Download the [final lake export](https://drive.google.com/drive/folders/1MoruDDbI7-JXJAs1rGrxS9SKOamNYxoE?usp=drive_link). Extract it if needed, then restore the folder containing `manifest.json`.

   ```sh
   demo_dir="$(mktemp -d)"
   uv run okf-restore "/path/to/ankitgoyal-297" "$demo_dir/lake"
   ```

3. Copy the model settings from `kdb.toml.example` into `$demo_dir/lake/kdb.toml`, above the existing `[lake]` section. If you’re using OpenRouter, set `OPENROUTER_API_KEY` in your shell.

4. Ask a question that draws on two papers, save the answer, and display the question history.

   ```sh
   uv run kdb --config "$demo_dir/lake/kdb.toml" --kdb kdb ask --show --save \
     "What dataset did both Octo and OpenVLA use for pretraining?"

   uv run kdb --config "$demo_dir/lake/kdb.toml" --kdb kdb history
   ```

The [initial lake export](https://drive.google.com/drive/folders/1e7s_fye_2ma5IDL8cg7wTOSaeAI8gTlN?usp=drive_link) captures the knowledge base before the held-out paper was added.

## Tests

From `project/my-kdb-agent`, run `uv run pytest`. The tests use a scripted model and a temporary local lake. The first run may need network access to install the DuckLake extension.
