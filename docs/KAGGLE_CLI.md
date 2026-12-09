# Running a notebook on Kaggle from this PC (`scripts/kaggle_run.py`)

The launch happens locally; all compute still runs on Kaggle.

## 1. Connect once

1. Install the CLI: `pip install kaggle` (2.x).
2. Log in, choosing one of these:
   - `kaggle auth login` (opens the browser; no token file to manage), or
   - kaggle.com > Settings > API > **Generate New Token**, then save the token text to
     `%USERPROFILE%\.kaggle\access_token`, or set `KAGGLE_API_TOKEN` in the environment.
3. GPU and Internet need a **phone-verified** Kaggle account (Settings > Phone verification).
4. Check: `kaggle kernels list --mine` should list your notebooks.
5. Private repo: the notebooks read the Kaggle secret `GITHUB_TOKEN`. Secrets are attached per notebook in the web
   UI (Add-ons > Secrets). Push to a notebook that already has it attached (`--slug <its slug>`), or attach it once
   after the first push and run again.

## 2. Run a notebook

```
python scripts/kaggle_run.py notebooks/16_zoom_residual.ipynb --user <kaggle-username>
```

- Kernel id: `<user>/da3-<notebook name>` (e.g. `da3-16-zoom-residual`), private, **GPU T4 x2** (`NvidiaTeslaT4`),
  **Internet on**.
- Inputs: `--dataset owner/slug` (repeatable); an earlier notebook output for `RESUME_FROM`: `--kernel-source owner/slug`.
- Notebook settings (`SMOKE_TEST`, `RESUME_FROM`, ...) are taken from the `.ipynb` as it is: change them in
  `notebooks/make_notebooks.py`, regenerate, then push.
- `--dry-run` writes and prints `kernel-metadata.json` without pushing.

## 3. Queue / retry loop

After each push the script waits `--check` seconds (10), then reads the status:

| status | action |
|---|---|
| `running` | done, prints the URL |
| `queued` (anything not running) | cancel that session, wait until Kaggle confirms, push again |
| `error` / `complete` | stop (the notebook failed at start; retrying would loop forever) |

It loops until the notebook is running (`--max-tries N` to cap it). It never pushes again unless the previous session's
cancel was confirmed, so two versions are never queued at once (both could start and use GPU quota twice). The cancel
uses the session id from the push answer (`scriptVersionId`); if Kaggle does not return it, the script stops after the
first try and prints the raw answer.

Follow a run: `kaggle kernels status <user>/<slug>`, `kaggle kernels logs <user>/<slug>`;
outputs: `kaggle kernels output <user>/<slug> -p <folder>`.
