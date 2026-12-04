from datetime import date
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field

Profile = Literal["conservative","balanced","aggressive"]
Method = Literal["equal_weight","min_variance","risk_parity","mean_variance"]
Group = Literal["momentum","volatility","mean_reversion","trend","risk_adjusted"]
ForecastModel = Literal["ridge","factor_score"]
Fraction = Annotated[float, Field(ge=0,le=1)]
WeightMap = dict[str,Fraction]


class InputIssue(BaseModel):
    loc: list[str | int]
    msg: str
    type: str


class ErrorDetail(BaseModel):
    code: str
    message: str
    fields: list[InputIssue] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    detail: ErrorDetail


class Request(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)
    assets: list[str] | None = None
    as_of: date | None = None


class PortfolioRequest(Request):
    profile: Profile = "balanced"
    forecast_model: ForecastModel = "ridge"
    horizon_sessions: int = Field(21,ge=1,le=126,description="Forecast holding period in trading sessions after fill.")
    enabled_groups: list[Group] | None = None
    current_weights: WeightMap | None = Field(None,description="Include CASH. Omitted symbols have zero weight; default is all cash.")
    max_weight: Fraction | None = None
    min_cash: Fraction | None = None
    target_vol: Fraction | None = Field(None,description="Annual volatility ceiling; null uses the preset.")
    risk_preference: float | None = Field(None,ge=0,le=50)
    risk_budgets: dict[str,Annotated[float,Field(gt=0)]] | None = None
    turnover_limit: Fraction | None = None
    turnover_penalty: float | None = Field(None,ge=0,le=1)
    fee_bps: float = Field(5,ge=0,le=500,description="Fee in basis points per unit of one-way turnover.")


class OptimizeRequest(PortfolioRequest):
    method: Method = "mean_variance"
    include_frontier: bool = False


class BacktestRequest(PortfolioRequest):
    rebalance_sessions: int = Field(21,ge=1,le=126)
    split_fraction: float = Field(.65,ge=.2,le=.85)


class RiskRequest(Request):
    weights: WeightMap
    current_weights: WeightMap | None = None


class AssetSignal(BaseModel):
    features: dict[str,float]
    signals: dict[str,float]
    score: float
    expected_return: float
    annual_volatility: float
    oof_rmse: float | None


class Fit(BaseModel):
    train_dates: int
    last_train_feature: date | None
    last_train_label_end: date | None


class Fold(Fit):
    as_of: date
    label_end: date


class Validation(BaseModel):
    folds: list[Fold]
    observations: int
    mae: float | None
    rmse: float | None


class SignalResponse(BaseModel):
    data_label: str
    data_sha256: str
    as_of: date
    horizon_sessions: int
    model: str
    alpha: float | None
    enabled_groups: list[Group]
    assets: dict[str,AssetSignal]
    fit: Fit
    validation: Validation


class Metrics(BaseModel):
    annual_return: float
    volatility: float
    sharpe: float | None
    sortino: float | None
    max_drawdown: float
    historical_var_95: float
    historical_cvar_95: float
    sessions: int
    turnover: float | None


class Scenario(BaseModel):
    estimated_loss: float
    component_losses: dict[str,float]
    largest_risk_source: str | None
    volatility_multiplier: float
    correlation_blend: float


class Risk(BaseModel):
    annual_volatility: float
    concentration_hhi: float
    risk_contribution: dict[str,float]
    correlation_matrix: dict[str,dict[str,float]]
    historical_constant_mix: Metrics
    historical_observations: int
    scenarios: dict[str,Scenario]
    scenario_measure: str


class Covariance(BaseModel):
    estimator: str
    daily_observations: int
    shrinkage: float
    min_eigenvalue: float
    condition_number: float


class PolicyView(BaseModel):
    min_cash: float
    max_weight: float
    risk_preference: float
    target_vol: float | None
    turnover_limit: float | None
    turnover_penalty: float


class Assumptions(PolicyView):
    fee_bps: float
    horizon_sessions: int
    forecast_model: str
    ridge_alpha: float | None
    enabled_groups: list[Group]
    risk_budgets: dict[str,float]
    cash_daily_return: float
    covariance: Covariance


class Point(BaseModel):
    weights: dict[str,float]
    expected_horizon_return: float
    annual_volatility: float


class Benchmark(Point):
    method: Method
    active_weights: dict[str,float]


class Solver(BaseModel):
    status: str
    algorithm: str
    risky_exposure: float


class Attribution(BaseModel):
    objective: str
    at_asset_cap: list[str]
    at_cash_floor: bool
    largest_risk_source: str | None
    realized_risk_budget_gap: dict[str,float]


class OptimizeResponse(BaseModel):
    data_label: str
    data_sha256: str
    as_of: date
    method: Method
    profile: Profile
    assets: dict[str,AssetSignal]
    model_validation: Validation
    model_fit: Fit
    weights: dict[str,float]
    expected_horizon_return: float
    risk: Risk
    turnover: float
    estimated_fee_fraction: float
    assumptions: Assumptions
    solver: Solver
    attribution: Attribution
    benchmark: Benchmark
    frontier: list[Point] | None = None


class RiskResponse(BaseModel):
    data_label: str
    data_sha256: str
    as_of: date
    weights: dict[str,float]
    turnover: float | None
    covariance: Covariance
    risk: Risk


class CurvePoint(BaseModel):
    date: date
    equity: float
    drawdown: float


class Segment(BaseModel):
    metrics: Metrics
    curve: list[CurvePoint]
    cost_sensitivity_annual_return: dict[str,float]


class Rebalance(BaseModel):
    signal_date: date
    execution_date: date
    effective_from: date | None
    status: str
    weights: dict[str,float]
    target: dict[str,float]
    turnover: float
    fee_fraction: float


class Strategy(BaseModel):
    in_sample: Segment
    out_of_sample: Segment
    rebalances: list[Rebalance]


class BacktestResponse(BaseModel):
    data_label: str
    data_sha256: str
    profile: Profile
    forecast_model: ForecastModel
    enabled_groups: list[Group]
    horizon_sessions: int
    policy: PolicyView
    split_date: date
    first_execution: date
    last_date: date
    initial_weights: dict[str,float]
    fee_bps: float
    rebalance_sessions: int
    split_fraction: float
    strategies: dict[str,Strategy]
    execution: str


class DemoResponse(BaseModel):
    allocation: OptimizeResponse
    backtest: BacktestResponse


class ExtremeMove(BaseModel):
    date: date
    asset: str
    simple_return: float


class Provenance(BaseModel):
    label: str
    source: str
    sha256: str
    first: date
    last: date
    sessions: int
    timezone: str
    missing_cells: int
    filled_cells: int
    trimmed_sessions: int
    extreme_daily_moves: list[ExtremeMove]


class AssetsResponse(BaseModel):
    assets: list[str]
    data: Provenance
    cash: str
