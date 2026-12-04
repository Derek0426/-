import json
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from quant_engine.api import app
from quant_engine.tests.http_transport import HTTPProtocolTransport


@pytest.fixture(scope="module")
def client():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",0))
        port=listener.getsockname()[1]
        listener.listen(5)
        with socket.socket() as probe:
            probe.settimeout(2)
            denied=probe.connect_ex(listener.getsockname())
        if denied:
            # Only the transport changes. HTTP bytes still pass through Uvicorn and FastAPI.
            with httpx.Client(transport=HTTPProtocolTransport(app),base_url="http://quant.test") as http:
                yield http
            return
        accepted,_=listener.accept()
        accepted.close()
        server=uvicorn.Server(uvicorn.Config(app,log_level="error",access_log=False))
        thread=threading.Thread(target=server.run,kwargs={"sockets":[listener]},daemon=True)
        thread.start()
        try:
            deadline=time.monotonic()+15
            while not server.started and time.monotonic()<deadline:
                time.sleep(.02)
            assert server.started
            with httpx.Client(base_url=f"http://127.0.0.1:{port}",timeout=50,trust_env=False) as http:
                yield http
        finally:
            server.should_exit=True
            thread.join(timeout=10)


def value(response):
    assert response.status_code==200,response.text[:500]
    return json.loads(response.content,parse_constant=lambda v:pytest.fail("Nonfinite JSON "+v))


def test_all_six_endpoints_via_http(client):
    schema=value(client.get("/openapi.json"))
    assert len(schema["paths"])==6
    assets=value(client.get("/api/quant/assets"))
    a=assets["assets"][0]
    sig=value(client.get("/api/quant/signals",params=[("enabled_groups","trend")]))
    assert set(sig["assets"][a]["signals"])=={"trend"}
    q=value(client.post("/api/portfolio/optimize",json={"include_frontier":True}))
    assert sum(q["weights"].values())==pytest.approx(1) and q["frontier"]
    risk=value(client.post("/api/portfolio/risk",json={"weights":q["weights"],"current_weights":{"CASH":1}}))
    assert risk["risk"]==q["risk"] and risk["turnover"]==pytest.approx(q["turnover"])
    b=value(client.post("/api/portfolio/backtest",json={}))
    d=value(client.get("/api/portfolio/demo"))
    assert d["backtest"]==b and d["allocation"]["weights"]==q["weights"]
    for s in b["strategies"].values():
        i,o=s["in_sample"],s["out_of_sample"]
        assert i["curve"][-1]["date"]<b["split_date"]==o["curve"][0]["date"]
        assert o["cost_sensitivity_annual_return"]["0"]>=o["metrics"]["annual_return"]
        assert o["cost_sensitivity_annual_return"]["5"]==pytest.approx(o["metrics"]["annual_return"])


@pytest.mark.parametrize("path,body",[
    ("/api/portfolio/risk",{"weights":{"CASH":.4}}),
    ("/api/portfolio/optimize",{"assets":["MISSING"]}),
    ("/api/portfolio/optimize",{"as_of":"2022-02-01"}),
    ("/api/portfolio/optimize",{"risk_budgets":{"SYN_BOND":1}}),
    ("/api/portfolio/optimize",{"current_weights":{"SYN_EQUITY":1},"min_cash":.8,"turnover_limit":.05}),
    ("/api/portfolio/backtest",{"rebalance_sessions":0})])
def test_safe_errors(client,path,body):
    assert client.post(path,json=body).status_code==422


def test_nonfinite_input_returns_json_validation_error(client):
    response=client.post("/api/portfolio/optimize",content=b'{"fee_bps":NaN}',headers={"Content-Type":"application/json"})
    assert response.status_code==422 and response.json()["detail"]
