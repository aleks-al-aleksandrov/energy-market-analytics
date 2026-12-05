"""Import boundaries (ADR-0003 #1): production code and the dashboard never import a one-off study.

Studies live in src/experiments/ and may import production modules; the reverse would let a finished study's code change
what the daily run does. Lazy imports inside functions count too.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module:
            out.add(n.module)
            out |= {f"{n.module}.{a.name}" for a in n.names}
        elif isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
    return out


def _production_files() -> list[Path]:
    files = [p for p in (ROOT / "src").glob("*.py")]
    for d in ("app", "api", "scripts"):
        files += [p for p in (ROOT / d).rglob("*.py") if "__pycache__" not in p.parts]
    return files


def test_production_and_app_never_import_studies():
    bad = {str(p.relative_to(ROOT)): sorted(m for m in _imports(p) if m.startswith("src.experiments"))
           for p in _production_files()}
    assert not {k: v for k, v in bad.items() if v}


def test_every_study_is_in_the_experiments_package():
    loose = [p.name for p in (ROOT / "src").glob("*.py")
             if p.stem.endswith("_experiment") and p.stem not in {"robust_experiment", "outage_experiment"}]
    assert not loose, f"move these studies to src/experiments/: {loose}"


def test_the_weekly_studies_that_stay_in_src_are_the_ones_production_runs():
    run_all = _imports(ROOT / "src" / "run_all.py") | _imports(ROOT / "src" / "retest_optional.py")
    assert "src.robust_experiment" in run_all and "src.outage_experiment" in run_all
