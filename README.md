# DataPilot — Verified Analytical Agent

A bounded, tool-using data analysis agent. Ask a question about a CSV or one of four included datasets, inspect the selected tools and intermediate evidence, and export a reproducible report.

## Architecture

```mermaid
flowchart LR
    A[Question + dataset schema] --> B[Goal splitter]
    B --> C[Planner]
    C --> D[Typed Python tool]
    D --> E[Rule-based critic]
    E -->|retry within budget| C
    E -->|accepted| F[Evidence and report]
    F --> G[SQLite history]
```

LangGraph orchestrates the planner, executor and critic. The optional local Qwen model scores a bounded set of tool candidates; the default rule planner requires no model. Supported tools include schema profiling, missingness, aggregates, grouped summaries, correlations, distributions, monthly trends and held-out classification/regression. Separate read-only SQLite query and local MCP stdio tools are included. The CLI stores task history, and an optional TF-IDF search utility uses NumPy or FAISS if installed.

## Run locally (no paid APIs)

Python 3.10+ recommended. From this repository root:

```bash
python -m pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 ; upload a CSV or choose an example dataset. API docs: http://127.0.0.1:8000/docs.

Examples:

- What is the average of sepal_length?
- mean petal_length by species then correlation between petal_length and petal_width
- Monthly total revenue by date
- train a classification model for species

Select the corresponding dataset before running. SQL uses the table name `data`.

CLI and report export:

```bash
python run.py --dataset iris --question "mean petal_length by species then correlation between petal_length and petal_width"
python examples/iris_analysis/replay.py examples/iris_analysis/dataset.csv
python -m unittest discover -s tests -v
python mcp_server.py
```

For local model inference install `requirements-llm.txt`, then add `--model Qwen/Qwen2.5-1.5B-Instruct` to the CLI command or set the `DATAPILOT_MODEL` environment variable before starting the web app. Model download requires internet; inference requires sufficient RAM/GPU memory. The included notebook runs the model on Kaggle GPU without a paid API key.

## Evaluation

Actual Qwen2.5-1.5B-Instruct run on Kaggle T4 GPU, 67 single-goal numeric tasks spanning scikit-learn Iris, Wine and Diabetes and a generated sales dataset. Each accepted numeric result was compared to reference values.

| Mode | Correct | Accuracy | Mean attempts | Mean latency |
|---|---:|---:|---:|---:|
| One-shot + verification | 53/67 | 79.10% | 1.00 | 207 ms |
| Iterative + verification | 66/67 | 98.51% | 1.28 | 230 ms |
| Deterministic rule baseline | 67/67 | 100% | 1.00 | See raw result |

The retry loop recovered 13 additional tasks. The missed task was monthly revenue by date. Latencies include tool execution and planning; the first run includes warm-up. Results are not general LLM accuracy. The parser guides candidates and critic, and the deterministic baseline wins on these templated tasks. No evidence that the LLM improves on the rule baseline; broader paraphrases and held-out tasks are future work.

- `results/kaggle_llm_comparison.json`: actual per-case results.
- `results/rules.json`: deterministic baseline.
- `DataPilot_Kaggle.ipynb`: runnable source notebook.
- `examples/iris_analysis/`: saved dataset, report, JSON evidence and replay script.

## Limitations

The system executes only registered analytical functions, not arbitrary generated Python. The critic checks the parsed request and tool arguments, not universal factual correctness. The web app is a single-user local demo, not a secure multi-tenant deployment; uploaded data shares the local process, so do not expose the app to untrusted users or upload sensitive data. FAISS is optional and not included in the tested installation. No permanent hosted LLM service is supplied. Diabetes is a statistical regression example, not a clinical tool.

## Project structure

- `datapilot/`: core planner, orchestration, tools, data, SQL, persistence and report components
- `web/` and `app.py`: local web UI and API
- `mcp_server.py`: local MCP server
- `evaluate.py`, `tests/`, `results/`: benchmark and automated tests
- `Dockerfile`: local container recipe
