"""Model Lab tabs (ADR-0003 #11): one module per tab, rendered by app/views/5_Model_Lab.py.

Only the open tab runs (st.tabs with on_change="rerun"). The tests open each tab in turn by setting st.session_state[KEY] to
its English label, so they import TABS from here: nothing in this file may import Streamlit.
"""
# English label (the translation key) -> the module that renders the tab
TABS = {"Leaderboard": "leaderboard", "Explainability": "explainability", "Probabilistic": "probabilistic",
        "Spike classifier": "spike", "Monitoring": "monitoring", "History": "history"}
KEY = "lab_tab"            # session-state key of the open tab's label, in the session's language
