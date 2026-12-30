# Work with your tools

AI Made Easy mirrors runs to the experiment trackers you already use, registers models
in their registries, pushes to the Hugging Face Hub and reads datasets from Kaggle and
the Hub. Sign-in always stays with the tool itself: AI Made Easy never asks for, stores
or logs a password, token or key. Every integration is off until you turn it on.

```bash
pip install 'ai-made-easy[tracking]'   # MLflow + Weights & Biases
pip install 'ai-made-easy[hub]'        # the Hugging Face Hub and Hub datasets
pip install 'ai-made-easy[kaggle]'     # Kaggle datasets, competitions and kernels
```

In the browser, **Tools** in the header holds tracking, datasets and the run history,
and each registered model has a **Share** menu on the Models page. On the desktop the
same actions are **Run ▸ Experiment Tracking…**, **Data ▸ Download a Dataset (Kaggle /
Hub)…**, **Export ▸ Run History…** and the **Share** menu in Experiments ▸ Models.

| Tools | Share a model |
|---|---|
| ![Tools](images/web_tools.png) | ![Share](images/web_share.png) |

## Experiment tracking: MLflow and Weights & Biases

Turn tracking on per project with **Run ▸ Experiment Tracking…** (the design's
`meta.tracking`), or for every run with `AIME_TRACKING=mlflow,wandb`. Each run then
mirrors as it goes:

- **at the start:** every block parameter, where it trains, and the design JSON
- **every epoch:** its metrics, with the epoch as the step
- **at the end:** the final metrics (as `final_<metric>` in MLflow, the summary in W&B),
  the run's result files and its status

Mirroring works the same on every backend (this computer, SSH, Kaggle, Colab, Modal,
Docker), because it follows the events the app already receives. A tracker that fails
(not signed in, server down) writes a line to the run's log and switches off. It never
stops the run. The run record lists where each run went (`tracking` in `run.json`).

| Tracker | Where runs go | Sign in |
| --- | --- | --- |
| MLflow | `MLFLOW_TRACKING_URI`; without it, a local SQLite store in `~/.aime/mlflow` (`mlflow ui --backend-store-uri sqlite:///$HOME/.aime/mlflow/mlflow.db`) | the server's own (`MLFLOW_TRACKING_USERNAME`, Databricks profiles, …) |
| W&B | the project named like your AI Made Easy project (or `WANDB_PROJECT`) | `wandb login`; `WANDB_MODE=offline` keeps runs local |

```bash
aime tracking                      # what's on, the MLflow store, what's installed
aime tracking project.json         # a project's setting
```

## Model registries

Registering or promoting a version in the app's model registry can also register it in
MLflow's model registry, with the stage as an alias (`models:/name@production`), or as a
W&B model artifact with the stage as an alias. Use **Experiments ▸ Models ▸ Share** or:

```bash
aime models register RUN_ID churn --also mlflow
aime models stage churn 3 production --also mlflow,wandb
```

An MLflow model opens as a design when the importers can read it: the PyTorch flavor
(a saved module) or an ONNX model.

```bash
aime import mlflow models:/churn/3 --shape 16 -o churn.json
```

Unpickling a saved PyTorch module runs code, so only open models you trust.

## The Hugging Face Hub

- **Push a run** as a private model repo: the trained files, the design, the run record
  and the model card AI Made Easy writes (with the Hub's `library_name` and tags).
- **Pull it back:** the download registers as a model version, so it packages and
  predicts like a local run.
- **Deploy a Space:** the FastAPI package becomes a Docker Space.

```bash
hf auth login                                   # once, the Hub's own sign-in
aime hub push RUN_ID you/churn-mlp              # --public to make it public
aime hub push churn/3 you/churn-mlp --model     # a registered version
aime hub pull you/churn-mlp                     # registers churn-mlp v1
aime hub space RUN_ID you/churn-api --formats onnx
```

The desktop app asks before anything leaves your computer.

## Datasets from Kaggle and the Hub

A source names where the data lives. It downloads once into `~/.aime/datasets` and is
then detected like a local file or folder:

| Source | What it downloads |
| --- | --- |
| `kaggle:owner/name` | a Kaggle dataset (add `/file.csv` for one file) |
| `kaggle-competition:name` | a competition's files; the training table is picked (`train.csv` before `test.csv`) |
| `hf:owner/repo` | a Hub dataset (add `:test` for another split): a Parquet table, or one folder per class for image datasets |

Use a source anywhere a data path goes: **File ▸ New from Task**, **Data ▸ Download a
Dataset**, `aime new <task> --data kaggle:owner/name`, or:

```bash
aime data fetch kaggle-competition:titanic
```

Competitions need you to join them and accept their rules on kaggle.com first.
Downloaded files are ordinary local data, so remote runs (SSH, Modal, …) take them along
like any other dataset.

**Submitting to a competition** asks every time, because submissions count against the
daily limit:

```bash
aime kaggle submit titanic predictions.csv -m "random forest, 5 folds"
```

## Run history for notebooks

```bash
aime runs export -o runs.parquet                # one row per run
aime runs export -o epochs.csv --epochs         # one row per epoch
```

Each run row has its identity, status, timing and backend, then `param.<block.param>`,
`final.<metric>` and `best.<metric>` columns. The desktop app has **Export ▸ Run
History**, and the web API has `GET /api/export/runs?format=parquet`.

Epoch tables reserve `run_id`, `name` and `epoch` for the run and its position
in training. A metric with one of those names gets a `metric.` prefix in both
CSV and Parquet. Each existing prefix on a reserved name moves one level deeper,
so `epoch` and `metric.epoch` metrics appear as `metric.epoch` and
`metric.metric.epoch`. This rule applies across rows and projects. Other names
such as `loss` and `metric.loss` stay unchanged.

History and epoch exports skip damaged entries and keep subsequent valid rows.
Epoch indices must be nonnegative whole numbers. Older values such as `"2"`
and `2.0` are read as `2`. Reading or exporting leaves the log untouched.
Resuming rewrites it with valid rows through the saved checkpoint.

Keep each run folder named after its `run_id`. History skips a mismatched
record so a copied folder cannot read another run's epochs or redirect updates.
The files stay on disk for recovery.

On Windows, history waits briefly if another process has the run summary
open. It retries only the file replacement, so it never appends the same
epoch twice during a retry. If a write still fails, the live run reports
the error and continues reading worker output until the process finishes.
The saved summary may be out of date. Check free space, folder permissions
and open files before resuming from the last checkpoint.

Exports sort run paths first and load each saved graph on demand. Both summary
and epoch CSV exports read each record once. Columns that appear later have
blank cells for earlier rows. The CSV exporter buffers up to
1 MiB of encoded rows before using a temporary file beside the destination.
Allow room for both the temporary data and the new CSV. If reading or writing
fails, the previous export stays in place.

Parquet epoch exports write up to 4,096 rows at a time. Longer histories use a
temporary file beside the destination to discover all column names and types
before writing the first row group. This keeps a late metric or an integer that
later becomes a decimal consistent across the file. Allow space for the temporary
rows and the new Parquet file. The extra disk I/O trades some speed for a lower
memory requirement. Parquet run summaries still use a single table.

## API, web and MCP

| | |
| --- | --- |
| REST | `GET/POST /api/tracking`, `POST /api/models/{name}/{version}/mirror`, `POST /api/hub/push`, `/api/hub/pull`, `/api/hub/space`, `POST /api/data/fetch`, `POST /api/kaggle/submit` (needs `"confirm": true`), `GET /api/export/runs` |
| MCP | `tracking_status`, `mirror_model`, `export_runs`, `fetch_dataset`, `open_mlflow_model`, `push_to_hub` |

Kaggle submissions aren't an MCP tool: they always go through a person.
