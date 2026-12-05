"""One-off studies (ADR-0003 #1): each answers one question under a rule registered in docs/experiments/ before it ran.

Run them with `python -m src.experiments.<name>`. Production code and the dashboard never import from this package
(tests/test_boundaries.py); studies may import production modules.
"""
