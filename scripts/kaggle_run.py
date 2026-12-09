"""Push one notebook of notebooks/ to Kaggle and run it (GPU T4 x2, Internet on); retry until it is RUNNING.

Loop: push (save & run) -> wait CHECK_S seconds (default 10) -> read the session status.
  running            -> done (prints the URL and exits 0).
  queued (or other)  -> cancel that session, wait until Kaggle confirms the cancel, push again.
  error / complete   -> stop (a notebook that fails at start would otherwise loop forever).
The script never pushes a new version while the previous one could still start: if a cancel is not confirmed,
it stops instead (two queued versions could both start and burn GPU quota twice).

Setup (once): pip install kaggle; then `kaggle auth login` (browser) or put the API token from
https://www.kaggle.com/settings/api in %USERPROFILE%\\.kaggle\\access_token (see docs/KAGGLE_CLI.md).

Examples:
  python scripts/kaggle_run.py notebooks/16_zoom_residual.ipynb
  python scripts/kaggle_run.py notebooks/15_poisson_zoom.ipynb --dataset someone/tartanair-subset \\
      --kernel-source myuser/da3-15-poisson-zoom --check 10 --max-tries 0
  python scripts/kaggle_run.py notebooks/16_zoom_residual.ipynb --dry-run   # only write + show the metadata

Only the launch happens here; all compute runs on Kaggle.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

ACCELERATOR = "NvidiaTeslaT4"  # Kaggle's "GPU T4 x2"


def slug_for(nb: Path) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", nb.stem.lower()).strip("-")
    return f"da3-{s}"


def status_name(resp) -> str:
    st = getattr(resp, "status", resp)
    name = getattr(st, "name", None) or str(st)
    return name.split(".")[-1].lower()  # "KernelWorkerStatus.QUEUED" / "queued" -> "queued"


def session_id_from(resp) -> int | None:
    """The kernel session id of a fresh push. Kaggle's session id is the version's scriptVersionId."""
    for field in ("url", "ref"):
        m = re.search(r"scriptVersionId=(\d+)", str(getattr(resp, field, "") or ""))
        if m:
            return int(m.group(1))
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("notebook", type=Path, help="e.g. notebooks/16_zoom_residual.ipynb")
    ap.add_argument("--user", default=os.environ.get("KAGGLE_USERNAME", ""),
                    help="Kaggle username (default: KAGGLE_USERNAME or the CLI config)")
    ap.add_argument("--slug", default="", help="kernel slug (default: da3-<notebook name>); use the slug of an "
                    "existing Kaggle notebook to keep its secrets (GITHUB_TOKEN) and inputs")
    ap.add_argument("--title", default="", help="kernel title (default: from the slug)")
    ap.add_argument("--dataset", action="append", default=[], help="dataset input owner/slug (repeatable)")
    ap.add_argument("--kernel-source", action="append", default=[],
                    help="earlier notebook output as input, owner/slug (repeatable; for RESUME_FROM)")
    ap.add_argument("--model-source", action="append", default=[], help="model input (repeatable)")
    ap.add_argument("--public", action="store_true", help="make the notebook public (default private)")
    ap.add_argument("--check", type=float, default=10.0, help="seconds between push and status check (10)")
    ap.add_argument("--max-tries", type=int, default=0, help="stop after N pushes (0 = until running)")
    ap.add_argument("--cancel-wait", type=float, default=60.0, help="max seconds to wait for a cancel to land")
    ap.add_argument("--dry-run", action="store_true", help="write the metadata and stop (no push)")
    a = ap.parse_args()

    nb = a.notebook.resolve()
    if not nb.is_file() or nb.suffix != ".ipynb":
        sys.exit(f"not a notebook: {nb}")

    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    if not (a.dry_run and a.user):
        api.authenticate()
    user = a.user or (api.get_config_value("username") or "")
    if not user:
        sys.exit("Kaggle username unknown: pass --user <name> or set KAGGLE_USERNAME")
    slug = a.slug or slug_for(nb)
    kernel = f"{user}/{slug}"

    stage = Path(tempfile.mkdtemp(prefix="kaggle_push_"))
    shutil.copy2(nb, stage / nb.name)
    meta = {
        "id": kernel,
        "title": a.title or slug,
        "code_file": nb.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": not a.public,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": ACCELERATOR,
        "dataset_sources": a.dataset,
        "competition_sources": [],
        "kernel_sources": a.kernel_source,
        "model_sources": a.model_source,
    }
    (stage / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"kernel   : {kernel}\nnotebook : {nb}\nstaging  : {stage}\nGPU      : {ACCELERATOR} (T4 x2), internet on")
    if a.dry_run:
        print(json.dumps(meta, indent=2))
        return 0

    from kagglesdk.kernels.types.kernels_api_service import ApiCancelKernelSessionRequest

    def status() -> tuple[str, str]:
        r = api.kernels_status(kernel)
        return status_name(r), (getattr(r, "failure_message", "") or "")

    def cancel(sid: int) -> bool:
        req = ApiCancelKernelSessionRequest()
        req.kernel_session_id = sid
        with api.build_kaggle_client() as k:
            r = k.kernels.kernels_api_client.cancel_kernel_session(req)
        if getattr(r, "error_message", ""):
            print(f"  cancel error: {r.error_message}")
            return False
        t0 = time.time()
        while time.time() - t0 < a.cancel_wait:
            st, _ = status()
            if st.startswith("cancel") or st in ("error", "complete"):
                print(f"  cancelled (status {st})")
                return True
            time.sleep(3)
        print("  cancel not confirmed in time")
        return False

    tries = 0
    while True:
        tries += 1
        print(f"\n[try {tries}] {time.strftime('%H:%M:%S')} push (save & run) ...")
        resp = api.kernels_push(str(stage), acc=ACCELERATOR)
        err = getattr(resp, "error", "") or ""
        if err:
            print(f"push error: {err}")
            return 2
        sid = session_id_from(resp)
        print(f"  version {getattr(resp, 'version_number', '?')}  url {getattr(resp, 'url', '')}  session {sid}")
        time.sleep(a.check)
        st, msg = status()
        print(f"  after {a.check:.0f}s: {st}" + (f"  ({msg})" if msg else ""))
        if st == "running":
            print(f"\nRUNNING: https://www.kaggle.com/code/{kernel}  (logs: kaggle kernels logs {kernel})")
            return 0
        if st in ("error", "complete"):
            print(f"stopped: the notebook ended with '{st}' right after the start; not retrying. "
                  f"See: kaggle kernels logs {kernel}")
            return 3
        if a.max_tries and tries >= a.max_tries:
            print(f"stopped after {tries} tries; the last version stays {st} (not cancelled)")
            return 4
        if sid is None:
            print("cannot cancel: Kaggle's push answer has no session id (scriptVersionId). Stopping so two "
                  "versions are never queued at once; the last version stays queued. Raw answer:\n"
                  f"  {resp!r}")
            return 5
        print(f"  not running -> cancel session {sid} and push again")
        if not cancel(sid):
            print("stopped: cancel failed; not pushing again (would queue two versions)")
            return 6


if __name__ == "__main__":
    sys.exit(main())
