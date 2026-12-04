from datetime import date
from functools import lru_cache
from typing import Annotated
from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.routing import APIRoute
from fastapi.exceptions import RequestValidationError
from .alpha import Research
from .contracts import (AssetsResponse, BacktestRequest, BacktestResponse, DemoResponse, ErrorResponse, ForecastModel, Group,
                        OptimizeRequest, OptimizeResponse, Profile, RiskRequest, RiskResponse, SignalResponse)
from .data import QuantError
from .portfolio import turnover
from .risk import risk_report
from .service import backtest, mapped, market, optimize, universe, weight_vector


class QuantRoute(APIRoute):
    """Keep domain errors portable when a teammate mounts only this router."""
    def get_route_handler(self):
        handler=super().get_route_handler()
        async def checked(request):
            try:
                return await handler(request)
            except QuantError as exc:
                raise HTTPException(status_code=422,detail={"code":"quant_input_or_solver","message":str(exc),"fields":[]}) from exc
            except RequestValidationError as exc:
                errors=[{"loc":item["loc"],"msg":item["msg"],"type":item["type"]} for item in exc.errors()]
                raise HTTPException(status_code=422,detail={"code":"validation_error","message":"Invalid request.","fields":errors}) from exc
        return checked


router=APIRouter(prefix="/api",tags=["quant"],route_class=QuantRoute,
                 responses={422:{"model":ErrorResponse,"description":"Invalid input or infeasible portfolio"}})


@router.get("/quant/assets",response_model=AssetsResponse)
def list_assets():
    prices,meta=market()
    return dict(assets=list(prices),data=meta,cash="CASH")


@router.get("/quant/signals",response_model=SignalResponse)
def signals(assets: Annotated[list[str] | None,Query()]=None,as_of: date | None=None,
            horizon_sessions: Annotated[int,Query(ge=1,le=126)]=21,
            forecast_model: ForecastModel="ridge",
            enabled_groups: Annotated[list[Group] | None,Query()]=None):
    prices,meta=universe(assets,as_of)
    r=Research(prices,horizon_sessions,enabled_groups,forecast_model)
    return dict(data_label=meta["label"],data_sha256=meta["sha256"],**r.signals(len(prices)-1))


@router.post("/portfolio/optimize",response_model=OptimizeResponse,response_model_exclude_unset=True)
def allocation(args: OptimizeRequest):
    return optimize(args,args.include_frontier)


@router.post("/portfolio/risk",response_model=RiskResponse)
def risk(args: RiskRequest):
    prices,meta=universe(args.assets,args.as_of)
    names=list(prices)
    w=weight_vector(names,args.weights)
    prev=weight_vector(names,args.current_weights) if args.current_weights is not None else None
    r=Research(prices)
    t=len(prices)-1
    cov,diag=r.covariance(t)
    return dict(data_label=meta["label"],data_sha256=meta["sha256"],as_of=r.date(t),weights=mapped(names+["CASH"],w),
                turnover=turnover(w,prev) if prev is not None else None,covariance=diag,
                risk=risk_report(names,w,cov,r.returns.iloc[-diag["daily_observations"]:].to_numpy()))


@router.post("/portfolio/backtest",response_model=BacktestResponse)
def historical(args: BacktestRequest):
    return backtest(args)


@lru_cache(maxsize=3)
def demo_result(profile,dataset_hash):
    return dict(allocation=optimize(OptimizeRequest(profile=profile),True),
                backtest=backtest(BacktestRequest(profile=profile)))


@router.get("/portfolio/demo",response_model=DemoResponse)
def demo(profile: Profile="balanced"):
    return demo_result(profile,market()[1]["sha256"])


app=FastAPI(title="Quantitative Portfolio Intelligence Engine",version="1.0.0",
            description="Synthetic Demo Data. Returns, risk and weights are decimal fractions. No orders.")
app.include_router(router)
