"""One Python and one uv everywhere: .python-version is the source, and every place that names a version must agree with it.

CI, the daily run, the Docker image, the dev container and the type checker all ran 3.12 by convention only; a bump in one
place would have tested one version and shipped another.
"""
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
PY = (ROOT / ".python-version").read_text(encoding="utf-8").strip()


def test_python_version_names_a_minor_release():
    assert re.fullmatch(r"3\.\d+", PY), f".python-version should name a minor release such as 3.12, not {PY!r}"


def test_every_workflow_sets_up_the_same_python():
    found = {w.name: re.findall(r'python-version:\s*"([^"]+)"', w.read_text(encoding="utf-8")) for w in WORKFLOWS}
    assert any(found.values()), "no workflow sets up Python"
    for name, versions in found.items():
        assert set(versions) <= {PY}, f"{name} sets up Python {sorted(set(versions))}; .python-version says {PY}"


def test_docker_dev_container_and_tools_use_the_same_python():
    assert re.search(rf"^FROM python:{re.escape(PY)}-", (ROOT / "Dockerfile").read_text(encoding="utf-8"), re.M), "Dockerfile"
    image = re.search(r'"image":\s*"([^"]+)"', (ROOT / ".devcontainer" / "devcontainer.json").read_text(encoding="utf-8")).group(1)  # JSON with comments
    assert f"-{PY}-" in image, f"dev container image {image}"
    tools = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]
    assert tools["mypy"]["python_version"] == PY
    assert tools["ruff"]["target-version"] == "py" + PY.replace(".", "")


def test_every_workflow_pins_the_same_uv():
    texts = {w.name: w.read_text(encoding="utf-8") for w in WORKFLOWS}
    pins = {name: set(re.findall(r'UV_VERSION:\s*"([^"]+)"', t)) for name, t in texts.items()}
    assert len(set().union(*pins.values())) == 1, f"uv versions differ between workflows: { {n: v for n, v in pins.items() if v} }"
    for name, t in texts.items():          # an install takes its version from UV_VERSION, never a literal
        assert not re.search(r"uv==\d", t), f"{name} installs a literal uv version"
        assert "uv==" not in t or pins[name], f"{name} installs uv without declaring UV_VERSION"
