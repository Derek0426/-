import numpy as np
import pytest

from core.fund_demo import ALLOCATIONS, LEVERAGE, SEATS, STEP_UNITS, DemoTerms, simulate, synthetic_feed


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
    assert stress["last_equity"] < native["last_equity"]
    assert stress["counts"]["total_limit_count"] == 1
    assert native["counts"]["limit_no_fill"] > 0
    assert native["counts"]["partial_fill"] > 0
    assert native["ledger"].query("event == 'volume_off_basket'").shape[0] > 0
    assert not native["ledger"].query("seat == 'ADH Gold' and event == 'session_close'").shape[0]
    assert np.isfinite(native["minute"]).all()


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
    app.selectbox[0].set_value("FIVE_EACH_CASH50").run()
    assert not app.exception and app.metric[2].value == "50%"
