"""The dashboard runs with app/requirements.txt only (the hosted app and the CI browser job install nothing else).

On 10 Dec 2026 Model Lab imported src.evaluate, which pulls in the feature builder and `holidays`: every test passed in the
full environment, and the CI browser job (and the hosted app, once merged) showed an exception. Here every page renders
in a fresh interpreter in which the pipeline-only packages cannot be imported, with the repo root off the path at first,
as on a cold start.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
ROOT = Path(__file__).resolve().parents[1]
BLOCKED = ("holidays", "sklearn", "lightgbm", "joblib", "entsoe", "optuna", "shap", "mlflow", "duckdb", "fastapi")
SCRIPT = f"""
import sys, pathlib
for name in {BLOCKED!r}:
    sys.modules[name] = None                      # import raises ImportError, as when the package is not installed
APP = pathlib.Path({str(ROOT / "app")!r})
sys.path = [p for p in sys.path if pathlib.Path(p or ".").resolve() != APP.parent]
sys.path.insert(0, str(APP))
from streamlit.testing.v1 import AppTest
from model_lab import KEY, TABS
pages = [APP / "home.py", APP / "overview.py", *sorted((APP / "views").glob("*.py"))]
runs = [(p, None) for p in pages if "Model_Lab" not in p.name] + [(APP / "views" / "5_Model_Lab.py", t) for t in TABS]
bad = []
for p, tab in runs:
    at = AppTest.from_file(str(p), default_timeout=300)
    at.session_state["_ui_init"] = True
    at.session_state["ui_lang"], at.session_state["ui_theme"] = "EN", "Light"
    if tab:
        at.session_state[KEY] = tab
    at.run()
    if at.exception:
        bad.append(f"{{p.name}} {{tab or ''}}: {{at.exception[0].value}} {{at.exception[0].stack_trace[-3:] if at.exception[0].stack_trace else ''}}")
for line in bad:
    print("BAD", line)
print("DONE", len(runs))
"""


@pytest.mark.slow                 # about 40 s: every page in a fresh interpreter
def test_every_page_runs_without_the_pipeline_packages():
    if not (ROOT / "reports" / "market_hourly.parquet").exists():
        pytest.skip("reports/ not generated")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"PYTHONIOENCODING": "utf-8"}
    r = subprocess.run([sys.executable, "-c", SCRIPT], cwd=ROOT / "app", capture_output=True, text=True, timeout=900, env=env)
    assert r.returncode == 0, r.stderr[-4000:]
    out = r.stdout.splitlines()
    assert any(x.startswith("DONE") for x in out), r.stdout[-2000:] + r.stderr[-2000:]
    assert not [x for x in out if x.startswith("BAD")], [x for x in out if x.startswith("BAD")]
