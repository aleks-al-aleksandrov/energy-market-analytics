"""A6: the daily run asks for a retrain when the models are more than a week old."""
import pandas as pd

from src import model_age as M


def _nd(tmp_path, trained):
    p = tmp_path / "forecast_next_day.csv"
    pd.DataFrame({"forecast_eur_mwh": [100.0] * 3, "model_trained_until": [trained] * 3}).to_csv(p, index=False)
    return p


def test_a_week_old_model_is_fine_and_eight_days_is_due(tmp_path):
    p = _nd(tmp_path, "2026-12-07")
    assert M.retrain_due(pd.Timestamp("2026-12-14"), p)[0] is False        # 7 days: the Monday retrain may still come
    due, why = M.retrain_due(pd.Timestamp("2026-12-15 10:05", tz="Europe/Brussels"), p)
    assert due and "8 days" in why


def test_no_forecast_or_a_backup_forecast_is_not_a_reason(tmp_path):
    assert M.retrain_due(pd.Timestamp("2026-12-15"), tmp_path / "missing.csv")[0] is False
    assert M.retrain_due(pd.Timestamp("2026-12-15"), _nd(tmp_path, ""))[0] is False      # the naive backup has no training date
