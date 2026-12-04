"""Every text colour of both themes reads at WCAG AA (4.5:1) on every surface it can sit on."""
import pathlib
import sys

import pytest

pytest.importorskip("streamlit")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "app"))
import theme                                   # noqa: E402
from signature import ink_on                   # noqa: E402


def _lum(h: str) -> float:
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def ratio(a: str, b: str) -> float:
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


@pytest.mark.parametrize("mode", theme.MODES)
@pytest.mark.parametrize("ink", ["TEXT", "TEXT_2", "MUTED", "ACCENT_UI"])
def test_text_tokens_pass_aa_on_every_surface(mode, ink):
    p = theme.PALETTES[mode]
    for surface in ("BG", "SURFACE", "SURFACE_2"):
        assert ratio(p[ink], p[surface]) >= 4.5, (mode, ink, surface, round(ratio(p[ink], p[surface]), 2))


@pytest.mark.parametrize("mode", theme.MODES)
def test_ribbon_ink_passes_on_every_step_of_the_ramp(mode, monkeypatch):
    import signature
    monkeypatch.setattr(theme, "mode", lambda: mode)            # the ramp follows the session's theme
    assert signature.T.SEQ == theme.PALETTES[mode]["SEQ"]
    for x in [i / 20 for i in range(21)]:
        bg = signature.level_color(x)
        assert ratio(ink_on(bg), bg) >= 4.5, (mode, x, bg)
