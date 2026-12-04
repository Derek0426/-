import numpy as np
import pandas as pd
import pytest
from quant_engine.alpha import Research
from quant_engine.data import DATA, QuantError, generate, load_prices


def test_reproducible_fixture_and_quality(tmp_path):
    file=tmp_path/"synthetic.csv"
    generate(file)
    assert file.read_bytes()==DATA.read_bytes()
    p,meta=load_prices(file)
    assert p.shape==(880,5)
    assert meta["label"]=="Synthetic Demo Data" and meta["missing_cells"]==0


def test_aligns_using_past_only_and_normalizes_to_utc(tmp_path):
    file=tmp_path/"q.csv"
    file.write_text("date,syn_a,SYN_B\n2024-01-02,20,10\n2024-01-01T23:00:00+02:00,10,\n2024-01-03,,20\n")
    p,meta=load_prices(file)
    assert list(p.iloc[-1])==[20,20] and meta["filled_cells"]==1 and meta["trimmed_sessions"]==1
    assert list(p.columns)==["SYN_A","SYN_B"]


@pytest.mark.parametrize("body",[
    "date,SYN_A,SYN_A\n2024-01-01,2,3",
    "date,SYN_A\n2024-01-01,1\n2024-01-01,2",
    "date,SYN_A\n2024-01-01,0\n2024-01-02,2",
    "date,SYN_A\n2024-01-01,2\n2024-01-02,\n2024-01-03,\n2024-01-04,",
    "date,SYN_A\n2024-01-01,inf\n2024-01-02,2"])
def test_bad_prices_rejected(tmp_path,body):
    file=tmp_path/"q.csv"
    file.write_text(body)
    with pytest.raises(QuantError):
        load_prices(file)


def test_alpha_formulas_and_toggle():
    p,_=load_prices()
    t=340
    r=Research(p,groups=["momentum"])
    sig=r.signals(t)
    assert sig["enabled_groups"]==["momentum"]
    for a,row in sig["assets"].items():
        assert set(row["features"])=={"mom20","mom60","mom120"}
        assert row["features"]["mom20"]==pytest.approx(p[a].iloc[t]/p[a].iloc[t-20]-1)
        assert row["score"]==row["signals"]["momentum"]
    full=Research(p)
    daily=p.iloc[t-20:t+1,0].pct_change().dropna()
    assert full.features["vol20"].iloc[t,0]==pytest.approx(daily.std()*np.sqrt(252))
    with pytest.raises(QuantError):
        Research(p,groups=[])


def test_purged_forecast_and_covariance_unchanged_after_future_mutation():
    p,_=load_prices()
    t=420
    changed=p.copy()
    changed.iloc[t+1:]*=np.linspace(10,100,len(p)-t-1)[:,None]
    r,s=Research(p),Research(changed)
    for model in (r,s):
        info=model.signals(t)
        assert info["fit"]["last_train_label_end"]<info["as_of"]
        folds=info["validation"]["folds"]
        assert len(folds)==8
        assert all(f["last_train_label_end"]<f["as_of"]<f["label_end"]<info["as_of"] for f in folds)
        assert all(folds[i+1]["label_end"]<=str((pd.Timestamp(folds[i]["as_of"])+pd.offsets.BDay(1)).date()) for i in range(len(folds)-1))
    np.testing.assert_allclose(r.forecast(t)[0],s.forecast(t)[0],rtol=0,atol=0)
    assert r.signals(t)==s.signals(t)
    np.testing.assert_allclose(r.covariance(t)[0],s.covariance(t)[0])
    assert np.linalg.eigvalsh(r.covariance(t)[0]).min()>0
    with pytest.raises(QuantError):
        r.forecast(150)


def test_collinear_constituents_covariance_stable():
    p,_=load_prices()
    p["SYN_COPY"]=p.iloc[:,0]
    C,diag=Research(p).covariance(300)
    assert np.linalg.eigvalsh(C).min()>0 and diag["condition_number"]<1e8+1


def test_standalone_factor_model_before_ridge_warmup():
    p,_=load_prices()
    model=Research(p,21,["trend"],"factor_score")
    signal=model.signals(90)
    assert signal["fit"]["train_dates"]==0 and signal["alpha"] is None
    for row in signal["assets"].values():
        expected=.25*row["score"]*row["annual_volatility"]*np.sqrt(21/252)
        assert row["expected_return"]==pytest.approx(expected)
