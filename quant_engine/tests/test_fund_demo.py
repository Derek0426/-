import numpy as np
import pandas as pd
import pytest

from core.fund_demo import ALLOCATIONS, LEVERAGE, SEATS, STEP_UNITS, VALUATION_END, VALUATION_START, DemoTerms, simulate, synthetic_feed


@pytest.fixture(scope="module")
def feed():
    return synthetic_feed()


def test_shared_cash_attribution_and_controls(feed):
    weights = ALLOCATIONS["BALANCED_5050"]
    native = simulate(feed, weights)
    stress = simulate(feed, weights, pressure=True)
    assert sum(weights[:5]) == sum(weights[5:]) == 50
    assert list(native["contribution"]) == list(SEATS)
    assert sum(native["contribution"].values()) == pytest.approx(native["last_equity"] - 100_000)
    assert native["counts"]["limit_no_fill"] > 0
    assert native["counts"]["partial_fill"] > 0
    assert native["ledger"].query("event == 'volume_off_basket'").shape[0] > 0
    assert not native["ledger"].query("seat == 'ADH Gold' and event == 'session_close'").shape[0]
    assert np.isfinite(native["minute"]).all()
    for result in (native, stress):
        daily = result["daily"]
        assert daily.index[0] == pd.Timestamp(VALUATION_START, tz="UTC")
        assert daily.index[-1] == pd.Timestamp(VALUATION_END, tz="UTC")
        assert len(daily) == result["sessions"] + 1 == 783
        assert daily.index[0] + pd.DateOffset(years=3) == daily.index[-1]
        assert daily.iloc[0] == 100_000
        assert result["annual_return"] == pytest.approx(
            (daily.iloc[-1] / daily.iloc[0]) ** (365.2425 / (daily.index[-1] - daily.index[0]).days) - 1
        )


def test_total_loss_halt_stays_in_cash_to_end_of_three_year_window(feed):
    r = simulate(feed, ALLOCATIONS["BALANCED_5050"], DemoTerms(total_limit_pct=.5), pressure=True)
    stop = r["total_limit_time"]
    assert stop is not None and r["counts"]["total_limit_count"] == 1
    assert r["minute"].loc[stop:].nunique() == 1
    assert r["ledger"].time.max() <= stop
    assert not r["open_positions"] and not r["pending_orders"]
    assert r["daily"].index[-1] == pd.Timestamp(VALUATION_END, tz="UTC")


def test_rejections_and_basket_toggle(feed):
    weights = ALLOCATIONS["BALANCED_5050"]
    min_check = simulate(feed, weights, DemoTerms(starting_cash=1_000, risk_pct=.05))
    assert min_check["counts"]["small_order"] > 0
    assert min_check["last_equity"] == 1_000
    margin = simulate(feed, weights, DemoTerms(risk_pct=70., volume_enabled=False))
    assert margin["counts"]["insufficient_margin"] > 0
    assert not margin["ledger"].event.str.startswith("volume_off").any()
    assert min(STEP_UNITS) > 0 and min(LEVERAGE) > 0


def test_streamlit_fund_page_uses_synthetic_account():
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path(__file__).resolve().parents[2] / "app.py"), default_timeout=60).run()
    app.switch_page("pages/04_黃金納指十策略組合.py").run()
    assert not app.exception
    assert app.metric[0].value == "50%"
    assert app.metric[1].value == "50%"
    assert len(app.dataframe[0].value) == 2
    assert any("2021-12-31 至 2024-12-31" in line.value for line in app.caption)
    app.selectbox[0].set_value("FIVE_EACH_CASH50").run()
    assert not app.exception and app.metric[2].value == "50%"
