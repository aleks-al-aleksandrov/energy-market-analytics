"""F5, translations both ways: every Bulgarian entry must still have English text that the app can produce.

test_dashboard_smoke fails on English text without a Bulgarian entry. This is the reverse: an entry whose English no longer
appears in the code (a reworded sentence leaves the old one behind) is dead weight that hides real gaps. An entry passes
when its literal pieces appear in a string of app/, src/ or api/ (an f-string's fields count as `{}`), when a string with
fields could produce it ("Gas is {} {}%" produces "Gas is up {}%"), or when it is listed in COMPOSED below.
"""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Entries the static check cannot see, each built at run time from pieces (a nested conditional, a sentence of a longer
# text translated on its own, a label joined from a list). Add with a reason; never to silence a reworded sentence.
COMPOSED: set[str] = {
    "walk-forward cv",                                   # the leaderboard's split label, lower-cased (leaderboard.py: split.lower())
    "Production ensemble MAE",                           # a model label joined with " MAE" in a chart; renders on Forecast
    # one sentence of the spike-risk text in app/signature.py, translated on its own when the whole text has no entry
    "The probability is the model's own estimate and is reasonably calibrated on the back-test; no hour is above 10%, "
    "so tomorrow looks calm.",
}


def _strings() -> list[str]:
    out = []
    for d in ("app", "src", "api"):
        for p in (ROOT / d).rglob("*.py"):
            if p.name == "i18n_bg.py":
                continue
            for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
                if isinstance(n, ast.JoinedStr):
                    parts = []
                    for v in n.values:
                        if isinstance(v, ast.Constant):
                            parts.append(v.value)
                        else:                       # a field: also keep the string constants inside it ('up' if x else 'down')
                            parts.append("\x01")
                            out += [c.value for c in ast.walk(v) if isinstance(c, ast.Constant) and isinstance(c.value, str)]
                    out.append("".join(parts))
                elif isinstance(n, ast.Constant) and isinstance(n.value, str):
                    out.append(re.sub(r"\{[^{}]*\}|%[sd]", "\x01", n.value) if "{" in n.value or "%" in n.value else n.value)
    for p in (ROOT / "reports").glob("*.json"):
        out.append(p.read_text(encoding="utf-8", errors="ignore"))
    return out


def test_every_bulgarian_entry_has_english_the_app_can_produce():
    sys.path.insert(0, str(ROOT / "app"))
    from i18n_bg import BG
    strings = _strings()
    blob = "\n".join(s.replace("\x01", "{}") for s in strings)
    patterns = [re.compile(".*?".join(re.escape(x) for x in s.split("\x01")), re.S)
                for s in strings if "\x01" in s and max(map(len, s.split("\x01"))) >= 3]
    words = {w for s in strings for w in re.findall(r"[A-Za-z][A-Za-z\-']+", s)}
    dead = []
    for k in BG:
        if k in COMPOSED:
            continue
        pieces = [x.strip() for x in k.split("{}") if x.strip()]
        if not pieces or max(map(len, pieces)) < 4 or all(p in blob for p in pieces):
            continue
        if any(rx.search(k) for rx in patterns):
            continue
        if " " not in k.strip() and k.strip() in words:          # a single word captured into a pattern ('rose', 'Hungary')
            continue
        dead.append(k)
    assert not dead, f"{len(dead)} Bulgarian entries with no English source (reworded or removed?):\n" + "\n".join(
        repr(k[:120]) for k in dead)
