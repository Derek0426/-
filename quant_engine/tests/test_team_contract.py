import json
import os
import subprocess
import sys
from shutil import copyfile

import numpy as np
import pytest

from core.contract import validate
from core.portfolio_math import cov_from, port_stats
from quant_engine.alpha import Research
from quant_engine.team_export import HORIZON, IDS, ROOT, export, held_out, synthetic_prices


def test_handoff_respects_frontend_math_and_teammate_inputs(tmp_path):
    target = tmp_path / "data"
    target.mkdir()
    for name in ("scenarios.json", "user_profile.json"):
        copyfile(ROOT / "data" / name, target / name)
    before = {f.name: f.read_bytes() for f in target.iterdir()}
    model = json.loads(export(tmp_path).read_text(encoding="utf-8"))
    assert not any(validate(model))
    assert model["meta"]["is_mock"] and model["meta"]["data_label"] == "Synthetic Demo Data"
    assert [a["id"] for a in model["assets"]] == IDS
    assert len(model["frontier"]) >= 30
    np.testing.assert_array_equal([p["risk_aversion"] for p in model["utility_portfolios"]],
                                  np.arange(1., 12.01, .5))
    cov = cov_from([a["volatility"] for a in model["assets"]], model["correlation"])
    mu = np.array([a["exp_return"] for a in model["assets"]])
    for p in [model["max_sharpe"], *model["utility_portfolios"]]:
        weights = np.array([p["weights"][k] for k in IDS])
        assert weights.sum() == pytest.approx(1., abs=1e-7)
        assert min(weights) >= -1e-8 and max(weights) <= model["meta"]["max_weight"] + 1e-7
        stats = port_stats(weights, mu, cov, model["meta"]["risk_free_rate"])
        for k, value in stats.items():
            assert p[k] == pytest.approx(value)
    assert model["max_sharpe"]["weights"]["CASH"] == 0
    assert {f.name:f.read_bytes() for f in target.iterdir() if f.name in before} == before
    assert "taiwan_strait" in {s["id"] for s in json.loads(before["scenarios.json"])}
    # Running the teammate's normal setup command must preserve all three files.
    existing = {f.name:f.read_bytes() for f in target.iterdir()}
    copyfile(ROOT / "mock_data.py", tmp_path / "mock_data.py")
    subprocess.run([sys.executable, str(tmp_path / "mock_data.py")], check=True,
                   env={**os.environ, "PYTHONPATH":str(ROOT)})
    assert existing == {f.name:f.read_bytes() for f in target.iterdir()}


def test_monthly_nav_freezes_weights_before_holdout():
    prices = synthetic_prices()
    short = prices.loc[:"2023-12-31"]
    long_run = held_out(prices, Research(prices, HORIZON))
    early_run = held_out(short, Research(short, HORIZON))
    assert long_run["last_train_label_end"] < long_run["signal_date"] < long_run["fill_date"]
    assert long_run["dates"][0] == "2021-12" and long_run["dates"][-1] == "2024-12"
    assert len(set(long_run["dates"])) == len(long_run["dates"]) == 37
    for name, curve in long_run["series"].items():
        assert curve[0] == 1 and len(curve) == 37 and min(curve) > 0
        np.testing.assert_allclose(curve[:len(early_run["dates"])], early_run["series"][name])


def test_streamlit_reads_model_and_reacts_to_user_controls():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    assert not app.exception and all(e.value.startswith("**集中度警示**") for e in app.error)
    assert any("樣本外" in header.value for header in app.header)
    app.slider[0].set_value(100).run()
    app.selectbox[0].select("台海緊張（假設情境）").run()
    assert not app.exception and all(e.value.startswith("**集中度警示**") for e in app.error)
    assert app.slider[0].value == 100
    assert app.selectbox[0].value == "台海緊張（假設情境）"
