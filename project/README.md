# Physical AI kDB Agent

**Author** Ankit Goyal  
**Submission date** 12/05/2026

This command-line agent answers questions about robot learning using a library of research papers. It cites the papers it uses, displays highlighted evidence, and can save an answer to the knowledge database.

## Run the code

From the repository root, install the dependencies with Python 3.11 or newer and `uv`.

```sh
cd project/my-kdb-agent
uv sync
```

Use the submitted `kdb/` bundle and a populated lake. To use the Submission 2 export, download and unzip it, then restore the folder containing `manifest.json` into a fresh directory.

```sh
demo_dir="$(mktemp -d)"
uv run okf-restore "/path/to/ankitgoyal-297" "$demo_dir/lake"
```

Open the restored `$demo_dir/lake/kdb.toml` and add the model settings from `kdb.toml.example` **above** its `[lake]` section. For OpenRouter, set `OPENROUTER_API_KEY` in your terminal.

```sh
uv run kdb --config "$demo_dir/lake/kdb.toml" --kdb kdb ask --show --save \
  "What dataset did both Octo and OpenVLA use for pretraining?"

uv run kdb --config "$demo_dir/lake/kdb.toml" --kdb kdb history
```

The first command answers the question, opens the highlighted evidence, and prints the saved Analysis ID. The second lists the question and answer in the local history.

## Run the tests

From `project/my-kdb-agent`, run:

```sh
uv run pytest
```

The tests use a scripted model and a temporary local lake. The first run may need network access to install the DuckLake extension.

## Notebook

This project runs from the command line. A notebook is not required.

## kDB History repo
https://github.com/ankitgoyal0106/CS-GY6033-Assignments/tree/kdb-history
## Submission 1.

**Agent code and command-line program:** https://github.com/ankitgoyal0106/CS-GY6033-Assignments/commit/2d62833a3bf925fed26c6cb8e1ef4133d83d52ef

**kDB repository:** https://github.com/ankitgoyal0106/CS-GY6033-Assignments/commit/6be705a8e828d00552f36cd889ea78eb2ea72a30

(Above is the Submission 1 kDB commit containing the ontology, original papers, and annotated PDFs.)

**Lake export:** https://drive.google.com/drive/folders/1e7s_fye_2ma5IDL8cg7wTOSaeAI8gTlN?usp=drive_link

## Submission 2.

**Agent code and command-line program:** https://github.com/ankitgoyal0106/CS-GY6033-Assignments/commit/6b6cc17472b6f237386400b7e80302a5379709e0

**Updated kDB repository:** https://github.com/ankitgoyal0106/CS-GY6033-Assignments/commit/8c7e2b813013e3f2c3757c508605613526aac9d9

**New annotated PDF:** https://github.com/ankitgoyal0106/CS-GY6033-Assignments/blob/8c7e2b813013e3f2c3757c508605613526aac9d9/annotated/2510.13626.pdf

**Lake export:** https://drive.google.com/drive/folders/1MoruDDbI7-JXJAs1rGrxS9SKOamNYxoE?usp=drive_link

## Project Demo
https://drive.google.com/drive/folders/1Vx8oh1jFeWZvOni61Y2KonkV9lRdjz9q?usp=drive_link

## Report after I ingested held-out-paper

https://drive.google.com/file/d/12LfeI5zsrnwQw0cXrZZyXBB4WBLgXyeC/view?usp=drive_link


https://github.com/ankitgoyal0106/CS-GY6033-Assignments/blob/main/project/Project_report.pdf
