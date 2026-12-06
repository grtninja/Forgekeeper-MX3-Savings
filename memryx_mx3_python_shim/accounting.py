"""Authoritative MX3 accounting and telemetry provenance helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence


_DEFAULT_ACCOUNTING_VERSION = "mx3-accounting-v1"
_DEFAULT_PRICE_BOOK_VERSION = "unconfigured"
_DEFAULT_ENERGY_RATE_PER_KWH = 0.12
_DEFAULT_HARDWARE_COST = 0.0
_DEFAULT_AMORTIZATION_MONTHS = 36
_DEFAULT_EXPECTED_LIFETIME_HOURS = 18000.0
_DEFAULT_UTILIZATION_SHARE = 1.0
_DEFAULT_FIXED_HOST_COST_PER_HOUR = 0.0
_DEFAULT_REQUEST_RECORD_LIMIT = 2000
_DEFAULT_PRICE_BOOK_PATH = (
    Path(__file__).resolve().parents[1] / "config" / "provider_price_book.json"
)
_DEFAULT_BENCHMARK_DEFAULTS: tuple[dict[str, str], ...] = (
    {
        "route_type": "chat",
        "provider_id": "openai",
        "model": "gpt-4o-mini",
        "pricing_mode": "prompt_completion",
    },
    {
        "route_type": "vision",
        "provider_id": "openai",
        "model": "gpt-4o-mini",
        "pricing_mode": "prompt_completion",
    },
    {
        "route_type": "perception",
        "provider_id": "openai",
        "model": "gpt-4o-mini",
        "pricing_mode": "output_only",
    },
    {
        "route_type": "tokenlane",
        "provider_id": "openai",
        "model": "gpt-4o-mini",
        "pricing_mode": "output_only",
    },
    {
        "route_type": "inference",
        "provider_id": "openai",
        "model": "gpt-4o-mini",
        "pricing_mode": "output_only",
    },
    {
        "route_type": "embedding",
        "provider_id": "openai",
        "model": "text-embedding-3-small",
        "pricing_mode": "prompt_only",
    },
)


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = str(os.getenv(name, "") or "").strip()
    if not raw:
        return float(default)
    try:
        parsed = float(raw)
    except ValueError:
        return float(default)
    return max(float(parsed), float(minimum))


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = str(os.getenv(name, "") or "").strip()
    if not raw:
        return int(default)
    try:
        parsed = int(float(raw))
    except ValueError:
        return int(default)
    return max(int(parsed), int(minimum))


def _coerce_float(value: Any) -> Optional[float]:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if parsed < 0:
        return None
    return float(parsed)


def _coerce_int(value: Any) -> Optional[int]:
    try:
        parsed = int(float(value))
    except (TypeError, ValueError):
        return None
    if parsed < 0:
        return None
    return int(parsed)


def _truthy(value: Any) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True, frozen=True)
class ComparatorPriceEntry:
    """Versioned cloud-equivalent replacement-value pricing row."""

    provider_id: str = "*"
    model: str = "*"
    route_type: str = "*"
    input_per_million_tokens: float = 0.0
    output_per_million_tokens: float = 0.0
    total_per_million_tokens: float = 0.0

    def matches(self, *, provider_id: str, model: str, route_type: str) -> bool:
        provider_ok = self.provider_id in {"*", provider_id}
        model_ok = self.model in {"*", model}
        route_ok = self.route_type in {"*", route_type}
        return provider_ok and model_ok and route_ok

    def specificity(self) -> tuple[int, int, int]:
        return (
            0 if self.provider_id == "*" else 1,
            0 if self.model == "*" else 1,
            0 if self.route_type == "*" else 1,
        )


@dataclass(slots=True, frozen=True)
class BenchmarkDefaultEntry:
    """Default benchmark target for displacement-value previews."""

    route_type: str = "*"
    provider_id: str = "openai"
    model: str = ""
    pricing_mode: str = "prompt_completion"

    def matches(self, route_type: str) -> bool:
        route_key = str(route_type or "").strip().lower()
        return self.route_type in {"*", route_key}

    def specificity(self) -> int:
        return 0 if self.route_type == "*" else 1


@dataclass(slots=True, frozen=True)
class AccountingConfig:
    """Versioned dual-ledger accounting inputs."""

    version: str = _DEFAULT_ACCOUNTING_VERSION
    price_book_version: str = _DEFAULT_PRICE_BOOK_VERSION
    local_energy_rate_per_kwh: float = _DEFAULT_ENERGY_RATE_PER_KWH
    hardware_acquisition_cost: float = _DEFAULT_HARDWARE_COST
    amortization_window_months: int = _DEFAULT_AMORTIZATION_MONTHS
    expected_lifetime_hours: float = _DEFAULT_EXPECTED_LIFETIME_HOURS
    utilization_share: float = _DEFAULT_UTILIZATION_SHARE
    fixed_host_cost_per_hour: float = _DEFAULT_FIXED_HOST_COST_PER_HOUR
    request_record_limit: int = _DEFAULT_REQUEST_RECORD_LIMIT
    price_book_path: str = ""
    price_book_source: str = ""
    comparator_entries: tuple[ComparatorPriceEntry, ...] = ()
    benchmark_defaults: tuple[BenchmarkDefaultEntry, ...] = ()

    def as_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "price_book_version": self.price_book_version,
            "local_energy_rate_per_kwh": self.local_energy_rate_per_kwh,
            "hardware_acquisition_cost": self.hardware_acquisition_cost,
            "amortization_window_months": self.amortization_window_months,
            "expected_lifetime_hours": self.expected_lifetime_hours,
            "utilization_share": self.utilization_share,
            "fixed_host_cost_per_hour": self.fixed_host_cost_per_hour,
            "request_record_limit": self.request_record_limit,
            "price_book_path": self.price_book_path,
            "price_book_source": self.price_book_source,
            "comparator_entries": [asdict(entry) for entry in self.comparator_entries],
            "benchmark_defaults": [asdict(entry) for entry in self.benchmark_defaults],
        }


@dataclass(slots=True, frozen=True)
class TokenUsage:
    """Strict token accounting payload."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    unmetered_workload: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": int(self.prompt_tokens),
            "completion_tokens": int(self.completion_tokens),
            "total_tokens": int(self.total_tokens),
            "unmetered_workload": bool(self.unmetered_workload),
        }


@dataclass(slots=True, frozen=True)
class RequestTiming:
    """Serving-request timing and throughput metrics."""

    queue_ms: float = 0.0
    preprocess_ms: float = 0.0
    model_load_ms: float = 0.0
    ttft_ms: Optional[float] = None
    total_response_ms: float = 0.0
    output_tokens_per_second: Optional[float] = None
    token_generation_ms: Optional[float] = None
    postprocess_ms: float = 0.0
    transport_ms: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "queue_ms": float(self.queue_ms),
            "preprocess_ms": float(self.preprocess_ms),
            "model_load_ms": float(self.model_load_ms),
            "total_response_ms": float(self.total_response_ms),
            "postprocess_ms": float(self.postprocess_ms),
            "transport_ms": float(self.transport_ms),
        }
        if self.ttft_ms is not None:
            payload["ttft_ms"] = float(self.ttft_ms)
        if self.output_tokens_per_second is not None:
            payload["output_tokens_per_second"] = float(self.output_tokens_per_second)
        if self.token_generation_ms is not None:
            payload["token_generation_ms"] = float(self.token_generation_ms)
        return payload


@dataclass(slots=True, frozen=True)
class TelemetryProvenance:
    """Measurement provenance for request telemetry and accounting."""

    measurement_state: str
    token_count_state: str
    cost_state: str

    def as_dict(self) -> Dict[str, str]:
        return {
            "measurement_state": self.measurement_state,
            "token_count_state": self.token_count_state,
            "cost_state": self.cost_state,
        }


@dataclass(slots=True, frozen=True)
class AccountingSnapshot:
    """Authoritative dual-ledger accounting result for one request."""

    version: str
    price_book_version: str
    authoritative_cost_state: str
    preview_cost_state: str
    local_marginal_cost: Optional[float]
    local_fully_loaded_cost: Optional[float]
    cloud_equivalent_cost: Optional[float]
    displacement_value_preview: Optional[float]
    displacement_value_preview_per_token: Optional[float]
    savings_vs_cloud_marginal: Optional[float]
    savings_vs_cloud_fully_loaded: Optional[float]
    local_marginal_cost_per_token: Optional[float]
    local_fully_loaded_cost_per_token: Optional[float]
    cloud_equivalent_cost_per_token: Optional[float]
    benchmark_api_equivalent_cost: Optional[float]
    energy_kwh: float
    measured_power_watts: Optional[float]
    energy_rate_per_kwh: float
    amortized_hardware_cost: Optional[float]
    fixed_host_allocation_cost: Optional[float]
    comparator: Optional[Dict[str, Any]]
    displacement_reference: Optional[Dict[str, Any]]
    preview_token_count_state: str
    preview_energy_state: str
    preview_mode: str
    benchmark_displacement: Optional[Dict[str, Any]]
    provenance: Dict[str, str]

    def as_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["provenance"] = dict(self.provenance)
        return payload


@dataclass(slots=True, frozen=True)
class RequestAccountingRecord:
    """Full request accounting record stored for summaries and benchmarks."""

    recorded_at: float
    provider: str
    model: str
    route_type: str
    lane: str
    lane_state: str
    local_execution: bool
    token_usage: Dict[str, Any]
    serving_request: Dict[str, Any]
    runtime_step: Dict[str, Any]
    accounting: Dict[str, Any]
    provenance: Dict[str, str]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "recorded_at": float(self.recorded_at),
            "provider": self.provider,
            "model": self.model,
            "route_type": self.route_type,
            "lane": self.lane,
            "lane_state": self.lane_state,
            "local_execution": bool(self.local_execution),
            "token_usage": dict(self.token_usage),
            "serving_request": dict(self.serving_request),
            "runtime_step": dict(self.runtime_step),
            "accounting": dict(self.accounting),
            "provenance": dict(self.provenance),
        }


def load_accounting_config_from_env() -> AccountingConfig:
    """Load versioned accounting config and optional comparator price book."""

    version = str(
        os.getenv("MX3_ACCOUNTING_VERSION", _DEFAULT_ACCOUNTING_VERSION) or ""
    ).strip()
    price_book_payload = _load_price_book_payload()
    price_book_version = str(
        price_book_payload.get("version")
        or os.getenv("MX3_COMPARATOR_PRICEBOOK_VERSION", _DEFAULT_PRICE_BOOK_VERSION)
        or ""
    ).strip()
    entries = _load_price_book_entries(price_book_payload)
    benchmark_defaults = _load_benchmark_defaults(price_book_payload)
    return AccountingConfig(
        version=version or _DEFAULT_ACCOUNTING_VERSION,
        price_book_version=price_book_version or _DEFAULT_PRICE_BOOK_VERSION,
        local_energy_rate_per_kwh=_env_float(
            "MX3_ACCOUNTING_LOCAL_ENERGY_PER_KWH",
            _DEFAULT_ENERGY_RATE_PER_KWH,
        ),
        hardware_acquisition_cost=_env_float(
            "MX3_ACCOUNTING_HARDWARE_ACQUISITION_COST",
            _DEFAULT_HARDWARE_COST,
        ),
        amortization_window_months=_env_int(
            "MX3_ACCOUNTING_AMORTIZATION_MONTHS",
            _DEFAULT_AMORTIZATION_MONTHS,
            minimum=1,
        ),
        expected_lifetime_hours=_env_float(
            "MX3_ACCOUNTING_EXPECTED_LIFETIME_HOURS",
            _DEFAULT_EXPECTED_LIFETIME_HOURS,
            minimum=1.0,
        ),
        utilization_share=_env_float(
            "MX3_ACCOUNTING_UTILIZATION_SHARE",
            _DEFAULT_UTILIZATION_SHARE,
            minimum=0.0,
        ),
        fixed_host_cost_per_hour=_env_float(
            "MX3_ACCOUNTING_FIXED_HOST_COST_PER_HOUR",
            _DEFAULT_FIXED_HOST_COST_PER_HOUR,
        ),
        request_record_limit=_env_int(
            "MX3_ACCOUNTING_REQUEST_RECORD_LIMIT",
            _DEFAULT_REQUEST_RECORD_LIMIT,
            minimum=100,
        ),
        price_book_path=str(price_book_payload.get("path") or ""),
        price_book_source=str(price_book_payload.get("source_url") or ""),
        comparator_entries=tuple(entries),
        benchmark_defaults=tuple(benchmark_defaults),
    )


def _load_price_book_payload() -> Dict[str, Any]:
    raw_json = str(os.getenv("MX3_COMPARATOR_PRICEBOOK_JSON", "") or "").strip()
    if raw_json:
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError:
            payload = {}
        if isinstance(payload, Mapping):
            merged = dict(payload)
            merged.setdefault("path", "")
            return merged
        if isinstance(payload, list):
            return {"entries": payload, "path": ""}

    path_value = str(
        os.getenv("MX3_COMPARATOR_PRICEBOOK_PATH", str(_DEFAULT_PRICE_BOOK_PATH)) or ""
    ).strip()
    candidate = (
        Path(path_value).expanduser() if path_value else _DEFAULT_PRICE_BOOK_PATH
    )
    if not candidate.is_file():
        return {"entries": [], "path": str(candidate)}
    try:
        payload = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"entries": [], "path": str(candidate)}
    if isinstance(payload, Mapping):
        merged = dict(payload)
        merged["path"] = str(candidate)
        return merged
    if isinstance(payload, list):
        return {"entries": payload, "path": str(candidate)}
    return {"entries": [], "path": str(candidate)}


def _load_price_book_entries(payload: Mapping[str, Any]) -> list[ComparatorPriceEntry]:
    rows: Sequence[Any]
    entries = payload.get("entries")
    if isinstance(entries, list):
        rows = entries
    elif isinstance(payload, list):
        rows = payload
    else:
        rows = []

    parsed: list[ComparatorPriceEntry] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        parsed.append(
            ComparatorPriceEntry(
                provider_id=str(row.get("provider_id") or "*").strip().lower() or "*",
                model=str(row.get("model") or "*").strip().lower() or "*",
                route_type=str(row.get("route_type") or "*").strip().lower() or "*",
                input_per_million_tokens=float(
                    _coerce_float(row.get("input_per_million_tokens")) or 0.0
                ),
                output_per_million_tokens=float(
                    _coerce_float(row.get("output_per_million_tokens")) or 0.0
                ),
                total_per_million_tokens=float(
                    _coerce_float(row.get("total_per_million_tokens")) or 0.0
                ),
            )
        )
    return parsed


def _load_benchmark_defaults(payload: Mapping[str, Any]) -> list[BenchmarkDefaultEntry]:
    rows = payload.get("benchmark_defaults")
    if not isinstance(rows, list) or not rows:
        rows = list(_DEFAULT_BENCHMARK_DEFAULTS)
    parsed: list[BenchmarkDefaultEntry] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        route_type = str(row.get("route_type") or "*").strip().lower() or "*"
        provider_id = (
            str(row.get("provider_id") or "openai").strip().lower() or "openai"
        )
        model = str(row.get("model") or "").strip().lower()
        pricing_mode = (
            str(row.get("pricing_mode") or "prompt_completion").strip().lower()
        )
        if not model:
            continue
        parsed.append(
            BenchmarkDefaultEntry(
                route_type=route_type,
                provider_id=provider_id,
                model=model,
                pricing_mode=pricing_mode or "prompt_completion",
            )
        )
    return parsed


def build_provenance(
    *,
    total_response_ms: float,
    token_usage: TokenUsage,
    energy_kwh: float,
    energy_inferred: Optional[bool],
    legacy_preview: bool = False,
) -> TelemetryProvenance:
    """Build request provenance states."""

    measurement_state = "measured" if total_response_ms > 0.0 else "unverified"
    if token_usage.unmetered_workload:
        token_count_state = "unverified"
    elif token_usage.total_tokens > 0:
        token_count_state = "measured"
    else:
        token_count_state = "unverified"

    if legacy_preview:
        cost_state = "legacy_preview"
    elif token_count_state == "measured" and energy_kwh > 0.0:
        cost_state = "derived" if energy_inferred else "verified"
    else:
        cost_state = "suppressed"
    return TelemetryProvenance(
        measurement_state=measurement_state,
        token_count_state=token_count_state,
        cost_state=cost_state,
    )


def compute_accounting_snapshot(
    *,
    config: AccountingConfig,
    provider: str,
    model: str,
    route_type: str,
    token_usage: TokenUsage,
    total_response_ms: float,
    energy_kwh: float,
    energy_inferred: Optional[bool],
    measured_power_watts: Optional[float] = None,
    comparator_provider: Optional[str] = None,
    comparator_model: Optional[str] = None,
    raw_output_units_hint: Optional[int] = None,
    legacy_preview: bool = False,
) -> AccountingSnapshot:
    """Compute the authoritative dual-ledger accounting payload."""

    provenance = build_provenance(
        total_response_ms=total_response_ms,
        token_usage=token_usage,
        energy_kwh=energy_kwh,
        energy_inferred=energy_inferred,
        legacy_preview=legacy_preview,
    )
    duration_hours = max(float(total_response_ms), 0.0) / 1000.0 / 3600.0
    reportable_local_cost = (
        provenance.cost_state in {"verified", "derived"}
        and duration_hours > 0.0
        and token_usage.total_tokens > 0
    )

    local_marginal_cost: Optional[float] = None
    amortized_hardware_cost: Optional[float] = None
    fixed_host_allocation_cost: Optional[float] = None
    local_fully_loaded_cost: Optional[float] = None
    if reportable_local_cost:
        local_marginal_cost = max(energy_kwh, 0.0) * config.local_energy_rate_per_kwh
        amortized_hardware_cost = (
            (
                config.hardware_acquisition_cost
                / max(config.expected_lifetime_hours, 1.0)
            )
            * duration_hours
            * max(config.utilization_share, 0.0)
        )
        fixed_host_allocation_cost = (
            config.fixed_host_cost_per_hour
            * duration_hours
            * max(config.utilization_share, 0.0)
        )
        local_fully_loaded_cost = (
            local_marginal_cost + amortized_hardware_cost + fixed_host_allocation_cost
        )

    comparator = lookup_comparator_cost(
        config=config,
        provider=comparator_provider or provider,
        model=comparator_model or model,
        route_type=route_type,
        token_usage=token_usage,
    )
    cloud_equivalent_cost = comparator.get("cost") if comparator else None
    savings_vs_cloud_marginal = (
        cloud_equivalent_cost - local_marginal_cost
        if cloud_equivalent_cost is not None and local_marginal_cost is not None
        else None
    )
    savings_vs_cloud_fully_loaded = (
        cloud_equivalent_cost - local_fully_loaded_cost
        if cloud_equivalent_cost is not None and local_fully_loaded_cost is not None
        else None
    )
    benchmark_displacement = compute_benchmark_displacement(
        config=config,
        provider=provider,
        model=model,
        route_type=route_type,
        token_usage=token_usage,
        raw_output_units_hint=raw_output_units_hint,
        comparator_provider=comparator_provider,
        comparator_model=comparator_model,
        local_marginal_cost=local_marginal_cost,
        local_fully_loaded_cost=local_fully_loaded_cost,
    )
    authoritative_cost_state = provenance.cost_state
    preview_cost_state = "suppressed"
    displacement_value_preview: Optional[float] = None
    displacement_value_preview_per_token: Optional[float] = None
    benchmark_api_equivalent_cost: Optional[float] = None
    preview_token_count_state = "unverified"
    preview_mode = "suppressed"
    displacement_reference: Optional[Dict[str, Any]] = None
    if benchmark_displacement is not None:
        benchmark_api_equivalent_cost = _coerce_float(
            benchmark_displacement.get("api_equivalent_cost")
        )
        displacement_value_preview = benchmark_api_equivalent_cost
        displacement_value_preview_per_token = _coerce_float(
            benchmark_displacement.get("api_equivalent_cost_per_token")
        )
        preview_token_count_state = (
            str(benchmark_displacement.get("token_count_state") or "unverified")
            .strip()
            .lower()
            or "unverified"
        )
        if benchmark_api_equivalent_cost is not None:
            preview_cost_state = (
                "hinted" if preview_token_count_state == "hinted" else "priced"
            )
        preview_mode = (
            str(benchmark_displacement.get("kind") or "suppressed").strip()
            or "suppressed"
        )
        displacement_reference = {
            "basis": str(benchmark_displacement.get("basis") or "").strip(),
            "price_book_version": str(
                benchmark_displacement.get("price_book_version")
                or config.price_book_version
            ).strip(),
            "price_book_source": str(
                benchmark_displacement.get("price_book_source")
                or config.price_book_source
            ).strip(),
            "target_source": str(
                benchmark_displacement.get("target_source") or ""
            ).strip(),
            "provider_id": str(benchmark_displacement.get("provider_id") or "").strip(),
            "model": str(benchmark_displacement.get("model") or "").strip(),
            "route_type": str(
                benchmark_displacement.get("route_type") or route_type
            ).strip(),
            "pricing_mode": str(
                benchmark_displacement.get("pricing_mode") or ""
            ).strip(),
        }
        displacement_reference = {
            key: value for key, value in displacement_reference.items() if value
        } or None
    preview_energy_state = "unverified"
    measurement_state = str(provenance.measurement_state or "").strip().lower()
    if energy_kwh > 0.0 and bool(energy_inferred):
        preview_energy_state = "derived"
    elif measurement_state == "measured" and energy_kwh > 0.0:
        preview_energy_state = "measured"
    elif authoritative_cost_state == "derived":
        preview_energy_state = "derived"
    elif authoritative_cost_state == "legacy_preview":
        preview_energy_state = "legacy_preview"

    per_token_divisor = (
        float(token_usage.total_tokens) if token_usage.total_tokens > 0 else 0.0
    )
    return AccountingSnapshot(
        version=config.version,
        price_book_version=config.price_book_version,
        authoritative_cost_state=authoritative_cost_state,
        preview_cost_state=preview_cost_state,
        local_marginal_cost=local_marginal_cost,
        local_fully_loaded_cost=local_fully_loaded_cost,
        cloud_equivalent_cost=cloud_equivalent_cost,
        displacement_value_preview=displacement_value_preview,
        displacement_value_preview_per_token=displacement_value_preview_per_token,
        savings_vs_cloud_marginal=savings_vs_cloud_marginal,
        savings_vs_cloud_fully_loaded=savings_vs_cloud_fully_loaded,
        local_marginal_cost_per_token=(
            local_marginal_cost / per_token_divisor
            if local_marginal_cost is not None and per_token_divisor
            else None
        ),
        local_fully_loaded_cost_per_token=(
            local_fully_loaded_cost / per_token_divisor
            if local_fully_loaded_cost is not None and per_token_divisor
            else None
        ),
        cloud_equivalent_cost_per_token=(
            cloud_equivalent_cost / per_token_divisor
            if cloud_equivalent_cost is not None and per_token_divisor
            else None
        ),
        benchmark_api_equivalent_cost=benchmark_api_equivalent_cost,
        energy_kwh=max(energy_kwh, 0.0),
        measured_power_watts=measured_power_watts,
        energy_rate_per_kwh=config.local_energy_rate_per_kwh,
        amortized_hardware_cost=amortized_hardware_cost,
        fixed_host_allocation_cost=fixed_host_allocation_cost,
        comparator=comparator,
        displacement_reference=displacement_reference,
        preview_token_count_state=preview_token_count_state,
        preview_energy_state=preview_energy_state,
        preview_mode=preview_mode,
        benchmark_displacement=benchmark_displacement,
        provenance=provenance.as_dict(),
    )


def _find_comparator_entry(
    *,
    config: AccountingConfig,
    provider: str,
    model: str,
    route_type: str,
) -> Optional[ComparatorPriceEntry]:
    provider_key = str(provider or "").strip().lower()
    model_key = str(model or "").strip().lower()
    route_key = str(route_type or "").strip().lower()
    candidates = [
        entry
        for entry in config.comparator_entries
        if entry.matches(
            provider_id=provider_key, model=model_key, route_type=route_key
        )
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda candidate: candidate.specificity())


def _resolve_benchmark_default(
    config: AccountingConfig,
    *,
    route_type: str,
) -> Optional[BenchmarkDefaultEntry]:
    route_key = str(route_type or "").strip().lower()
    candidates = [
        entry for entry in config.benchmark_defaults if entry.matches(route_key)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda candidate: candidate.specificity())


def compute_benchmark_displacement(
    *,
    config: AccountingConfig,
    provider: str,
    model: str,
    route_type: str,
    token_usage: TokenUsage,
    raw_output_units_hint: Optional[int] = None,
    comparator_provider: Optional[str] = None,
    comparator_model: Optional[str] = None,
    local_marginal_cost: Optional[float] = None,
    local_fully_loaded_cost: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Return a non-billing API-benchmark displacement preview."""

    route_key = str(route_type or "").strip().lower()
    raw_output_units = int(max(raw_output_units_hint or 0, 0))
    prompt_tokens = int(max(token_usage.prompt_tokens or 0, 0))
    completion_tokens = int(max(token_usage.completion_tokens or 0, 0))
    total_tokens = int(max(token_usage.total_tokens or 0, 0))

    target_source = "exact_match"
    target_provider = str(comparator_provider or provider or "").strip().lower()
    target_model = str(comparator_model or model or "").strip().lower()
    target_pricing_mode = "prompt_completion"

    entry = _find_comparator_entry(
        config=config,
        provider=target_provider,
        model=target_model,
        route_type=route_key,
    )
    if entry is None:
        default_entry = _resolve_benchmark_default(config, route_type=route_key)
        if default_entry is None:
            return None
        target_source = "route_default"
        target_provider = default_entry.provider_id
        target_model = default_entry.model
        target_pricing_mode = default_entry.pricing_mode
        entry = _find_comparator_entry(
            config=config,
            provider=target_provider,
            model=target_model,
            route_type=route_key,
        )
        if entry is None:
            entry = _find_comparator_entry(
                config=config,
                provider=target_provider,
                model=target_model,
                route_type=default_entry.route_type,
            )
        if entry is None:
            return None
    elif route_key == "embedding":
        target_pricing_mode = "prompt_only"

    token_basis = ""
    token_count_state = "unverified"
    pricing_mode = target_pricing_mode
    api_equivalent_cost: Optional[float] = None
    token_count = 0

    if pricing_mode == "prompt_only":
        prompt_like_tokens = prompt_tokens or total_tokens
        if prompt_like_tokens <= 0 or entry.input_per_million_tokens <= 0.0:
            return None
        token_count = int(prompt_like_tokens)
        token_basis = "prompt_tokens" if prompt_tokens > 0 else "total_tokens"
        token_count_state = "measured"
        api_equivalent_cost = (
            float(token_count) / 1_000_000.0
        ) * entry.input_per_million_tokens
    elif pricing_mode == "output_only":
        output_like_tokens = raw_output_units or completion_tokens or total_tokens
        if output_like_tokens <= 0 or entry.output_per_million_tokens <= 0.0:
            return None
        token_count = int(output_like_tokens)
        if raw_output_units > 0:
            token_basis = "raw_output_units_hint"
            token_count_state = "hinted"
        elif completion_tokens > 0:
            token_basis = "completion_tokens"
            token_count_state = "measured"
        else:
            token_basis = "total_tokens"
            token_count_state = "measured"
        api_equivalent_cost = (
            float(token_count) / 1_000_000.0
        ) * entry.output_per_million_tokens
    elif prompt_tokens > 0 or completion_tokens > 0:
        token_count = int(prompt_tokens + completion_tokens)
        token_basis = "prompt_completion_tokens"
        token_count_state = "measured"
        api_equivalent_cost = (
            float(prompt_tokens) / 1_000_000.0
        ) * entry.input_per_million_tokens + (
            float(completion_tokens) / 1_000_000.0
        ) * entry.output_per_million_tokens
        pricing_mode = "prompt_completion"
    elif total_tokens > 0 and entry.total_per_million_tokens > 0.0:
        token_count = int(total_tokens)
        token_basis = "total_tokens"
        token_count_state = "measured"
        api_equivalent_cost = (
            float(token_count) / 1_000_000.0
        ) * entry.total_per_million_tokens
        pricing_mode = "total_tokens"
    elif raw_output_units > 0 and entry.output_per_million_tokens > 0.0:
        token_count = int(raw_output_units)
        token_basis = "raw_output_units_hint"
        token_count_state = "hinted"
        api_equivalent_cost = (
            float(token_count) / 1_000_000.0
        ) * entry.output_per_million_tokens
        pricing_mode = "output_only"
    else:
        return None

    if api_equivalent_cost is None or token_count <= 0:
        return None

    return {
        "kind": "api_displacement_preview",
        "non_billing": True,
        "basis": "openai_api_price_book",
        "price_book_version": config.price_book_version,
        "price_book_source": config.price_book_source,
        "target_source": target_source,
        "provider_id": entry.provider_id,
        "model": entry.model,
        "route_type": route_key,
        "pricing_mode": pricing_mode,
        "token_basis": token_basis,
        "token_count_state": token_count_state,
        "token_count": int(token_count),
        "api_equivalent_cost": float(api_equivalent_cost),
        "api_equivalent_cost_per_token": float(api_equivalent_cost)
        / float(token_count),
        "input_per_million_tokens": entry.input_per_million_tokens,
        "output_per_million_tokens": entry.output_per_million_tokens,
        "total_per_million_tokens": entry.total_per_million_tokens,
        "savings_vs_local_marginal": (
            float(api_equivalent_cost) - float(local_marginal_cost)
            if local_marginal_cost is not None
            else None
        ),
        "savings_vs_local_fully_loaded": (
            float(api_equivalent_cost) - float(local_fully_loaded_cost)
            if local_fully_loaded_cost is not None
            else None
        ),
    }


def lookup_comparator_cost(
    *,
    config: AccountingConfig,
    provider: str,
    model: str,
    route_type: str,
    token_usage: TokenUsage,
) -> Optional[Dict[str, Any]]:
    """Return cloud-equivalent replacement cost when a price-book row exists."""

    route_key = str(route_type or "").strip().lower()
    entry = _find_comparator_entry(
        config=config,
        provider=provider,
        model=model,
        route_type=route_key,
    )
    if entry is None:
        return None

    cost: Optional[float]
    if route_key == "embedding":
        if token_usage.prompt_tokens <= 0:
            return None
        cost = (
            float(token_usage.prompt_tokens) / 1_000_000.0
        ) * entry.input_per_million_tokens
    elif token_usage.prompt_tokens > 0 or token_usage.completion_tokens > 0:
        cost = (
            float(token_usage.prompt_tokens) / 1_000_000.0
        ) * entry.input_per_million_tokens + (
            float(token_usage.completion_tokens) / 1_000_000.0
        ) * entry.output_per_million_tokens
    elif token_usage.total_tokens > 0 and entry.total_per_million_tokens > 0.0:
        cost = (
            float(token_usage.total_tokens) / 1_000_000.0
        ) * entry.total_per_million_tokens
    else:
        return None

    return {
        "provider_id": entry.provider_id,
        "model": entry.model,
        "route_type": entry.route_type,
        "input_per_million_tokens": entry.input_per_million_tokens,
        "output_per_million_tokens": entry.output_per_million_tokens,
        "total_per_million_tokens": entry.total_per_million_tokens,
        "cost": float(cost),
    }


def summarize_accounting_records(
    records: Iterable[Mapping[str, Any]],
    *,
    window_seconds: Optional[float] = None,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Group request records by provider/model/route/lane for operator and UI use."""

    cutoff = None
    if window_seconds is not None:
        effective_now = float(now if now is not None else 0.0)
        if effective_now > 0.0:
            cutoff = effective_now - max(float(window_seconds), 0.0)

    grouped: Dict[tuple[str, str, str, str], Dict[str, Any]] = {}
    for record in records:
        recorded_at = _coerce_float(record.get("recorded_at"))
        if cutoff is not None and recorded_at is not None and recorded_at < cutoff:
            continue
        key = (
            str(record.get("provider") or "unknown"),
            str(record.get("model") or ""),
            str(record.get("route_type") or ""),
            str(record.get("lane") or ""),
        )
        bucket = grouped.setdefault(
            key,
            {
                "provider": key[0],
                "model": key[1],
                "route_type": key[2],
                "lane": key[3],
                "lane_state": str(record.get("lane_state") or "unknown"),
                "requests": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "verified_local_marginal_cost": 0.0,
                "verified_local_fully_loaded_cost": 0.0,
                "cloud_equivalent_cost": 0.0,
                "displacement_value_preview": 0.0,
                "savings_vs_cloud_marginal": 0.0,
                "savings_vs_cloud_fully_loaded": 0.0,
                "benchmark_api_equivalent_cost": 0.0,
                "benchmark_priced_requests": 0,
                "benchmark_hinted_requests": 0,
                "saved_compute_requests": 0,
                "saved_compute_tokens": 0,
                "saved_compute_api_equivalent_cost": 0.0,
                "saved_compute_token_count_state": "unverified",
                "saved_compute_cost_state": "suppressed",
                "suppressed_cost_requests": 0,
                "verified_cost_requests": 0,
                "derived_cost_requests": 0,
                "output_tokens_per_second_samples": 0,
                "average_output_tokens_per_second": None,
                "max_output_tokens_per_second": None,
                "last_output_tokens_per_second": None,
                "last_recorded_at": None,
                "_output_tokens_per_second_total": 0.0,
                "_connectors": set(),
                "_base_urls": set(),
                "_endpoints": set(),
                "_worker_lanes": set(),
                "_worker_devices": set(),
                "_worker_gpus": set(),
            },
        )
        bucket["requests"] += 1
        token_usage = record.get("token_usage")
        if isinstance(token_usage, Mapping):
            bucket["prompt_tokens"] += int(token_usage.get("prompt_tokens") or 0)
            bucket["completion_tokens"] += int(
                token_usage.get("completion_tokens") or 0
            )
            bucket["total_tokens"] += int(token_usage.get("total_tokens") or 0)
        serving_request = record.get("serving_request")
        if isinstance(serving_request, Mapping):
            output_tps = _coerce_float(
                serving_request.get("output_tokens_per_second")
                or serving_request.get("tokens_per_second")
            )
            if output_tps is not None:
                bucket["output_tokens_per_second_samples"] += 1
                bucket["_output_tokens_per_second_total"] += output_tps
                current_max = bucket.get("max_output_tokens_per_second")
                if current_max is None or output_tps > float(current_max):
                    bucket["max_output_tokens_per_second"] = output_tps
                if (
                    recorded_at is None
                    or bucket.get("last_recorded_at") is None
                    or recorded_at >= float(bucket["last_recorded_at"])
                ):
                    bucket["last_output_tokens_per_second"] = output_tps
        if recorded_at is not None and (
            bucket.get("last_recorded_at") is None
            or recorded_at >= float(bucket["last_recorded_at"])
        ):
            bucket["last_recorded_at"] = recorded_at
        runtime_step = record.get("runtime_step")
        if isinstance(runtime_step, Mapping):
            collect_fields = (
                ("connector", "_connectors"),
                ("base_url", "_base_urls"),
                ("endpoint", "_endpoints"),
                ("qwen9b_worker_lane", "_worker_lanes"),
                ("worker_lane", "_worker_lanes"),
                ("qwen9b_worker_device", "_worker_devices"),
                ("worker_device", "_worker_devices"),
                ("qwen9b_worker_gpu", "_worker_gpus"),
                ("worker_gpu", "_worker_gpus"),
            )
            for source_key, target_key in collect_fields:
                value = str(runtime_step.get(source_key) or "").strip()
                if value:
                    bucket[target_key].add(value)
        accounting = record.get("accounting")
        provenance = record.get("provenance")
        cost_state = ""
        if isinstance(provenance, Mapping):
            cost_state = str(provenance.get("cost_state") or "")
        if cost_state == "verified":
            bucket["verified_cost_requests"] += 1
        elif cost_state == "derived":
            bucket["derived_cost_requests"] += 1
        else:
            bucket["suppressed_cost_requests"] += 1
        if isinstance(accounting, Mapping):
            bucket["verified_local_marginal_cost"] += float(
                accounting.get("local_marginal_cost") or 0.0
            )
            bucket["verified_local_fully_loaded_cost"] += float(
                accounting.get("local_fully_loaded_cost") or 0.0
            )
            bucket["cloud_equivalent_cost"] += float(
                accounting.get("cloud_equivalent_cost") or 0.0
            )
            bucket["displacement_value_preview"] += float(
                accounting.get("displacement_value_preview") or 0.0
            )
            bucket["savings_vs_cloud_marginal"] += float(
                accounting.get("savings_vs_cloud_marginal") or 0.0
            )
            bucket["savings_vs_cloud_fully_loaded"] += float(
                accounting.get("savings_vs_cloud_fully_loaded") or 0.0
            )
            benchmark = accounting.get("benchmark_displacement")
            if isinstance(benchmark, Mapping):
                bucket["benchmark_api_equivalent_cost"] += float(
                    benchmark.get("api_equivalent_cost") or 0.0
                )
                if float(benchmark.get("api_equivalent_cost") or 0.0) > 0.0:
                    bucket["benchmark_priced_requests"] += 1
                if str(benchmark.get("token_count_state") or "") == "hinted":
                    bucket["benchmark_hinted_requests"] += 1
                measured_benchmark_cost = (
                    float(benchmark.get("api_equivalent_cost") or 0.0)
                    if str(benchmark.get("token_count_state") or "") == "measured"
                    else 0.0
                )
            else:
                measured_benchmark_cost = 0.0
        else:
            measured_benchmark_cost = 0.0
        measured_total_tokens = 0
        if isinstance(token_usage, Mapping):
            measured_total_tokens = int(token_usage.get("total_tokens") or 0)
            if measured_total_tokens <= 0:
                measured_total_tokens = int(
                    token_usage.get("prompt_tokens") or 0
                ) + int(token_usage.get("completion_tokens") or 0)
        token_count_state = ""
        if isinstance(provenance, Mapping):
            token_count_state = str(provenance.get("token_count_state") or "")
        if (
            bool(record.get("local_execution"))
            and token_count_state == "measured"
            and measured_total_tokens > 0
        ):
            bucket["saved_compute_requests"] += 1
            bucket["saved_compute_tokens"] += measured_total_tokens
            bucket["saved_compute_api_equivalent_cost"] += measured_benchmark_cost
            bucket["saved_compute_token_count_state"] = "measured"
            if measured_benchmark_cost > 0.0:
                bucket["saved_compute_cost_state"] = "priced"
    finalized_groups: list[Dict[str, Any]] = []
    for bucket in grouped.values():
        samples = int(bucket.get("output_tokens_per_second_samples") or 0)
        if samples > 0:
            bucket["average_output_tokens_per_second"] = round(
                float(bucket.get("_output_tokens_per_second_total") or 0.0) / samples,
                6,
            )
            if bucket.get("max_output_tokens_per_second") is not None:
                bucket["max_output_tokens_per_second"] = round(
                    float(bucket["max_output_tokens_per_second"]), 6
                )
            if bucket.get("last_output_tokens_per_second") is not None:
                bucket["last_output_tokens_per_second"] = round(
                    float(bucket["last_output_tokens_per_second"]), 6
                )
        for internal_key, public_key in (
            ("_connectors", "connectors"),
            ("_base_urls", "base_urls"),
            ("_endpoints", "endpoints"),
            ("_worker_lanes", "worker_lanes"),
            ("_worker_devices", "worker_devices"),
            ("_worker_gpus", "worker_gpus"),
        ):
            values = bucket.pop(internal_key, set())
            bucket[public_key] = sorted(
                str(value) for value in values if str(value).strip()
            )
        bucket.pop("_output_tokens_per_second_total", None)
        finalized_groups.append(bucket)
    groups = sorted(
        finalized_groups,
        key=lambda row: (row["provider"], row["model"], row["route_type"], row["lane"]),
    )
    throughput_samples = sum(
        int(row.get("output_tokens_per_second_samples") or 0) for row in groups
    )
    throughput_total = sum(
        float(row.get("average_output_tokens_per_second") or 0.0)
        * int(row.get("output_tokens_per_second_samples") or 0)
        for row in groups
    )
    totals = {
        "requests": sum(int(row["requests"]) for row in groups),
        "prompt_tokens": sum(int(row["prompt_tokens"]) for row in groups),
        "completion_tokens": sum(int(row["completion_tokens"]) for row in groups),
        "total_tokens": sum(int(row["total_tokens"]) for row in groups),
        "saved_compute_requests": sum(
            int(row["saved_compute_requests"]) for row in groups
        ),
        "saved_compute_tokens": sum(int(row["saved_compute_tokens"]) for row in groups),
        "saved_compute_api_equivalent_cost": sum(
            float(row["saved_compute_api_equivalent_cost"]) for row in groups
        ),
        "saved_compute_token_count_state": (
            "measured"
            if any(int(row["saved_compute_tokens"]) > 0 for row in groups)
            else "unverified"
        ),
        "saved_compute_cost_state": (
            "priced"
            if any(
                float(row["saved_compute_api_equivalent_cost"]) > 0.0 for row in groups
            )
            else "suppressed"
        ),
        "benchmark_api_equivalent_cost": sum(
            float(row["benchmark_api_equivalent_cost"]) for row in groups
        ),
        "benchmark_hinted_requests": sum(
            int(row["benchmark_hinted_requests"]) for row in groups
        ),
        "output_tokens_per_second_samples": throughput_samples,
        "average_output_tokens_per_second": (
            round(throughput_total / throughput_samples, 6)
            if throughput_samples > 0
            else None
        ),
        "max_output_tokens_per_second": (
            max(
                float(row["max_output_tokens_per_second"])
                for row in groups
                if row.get("max_output_tokens_per_second") is not None
            )
            if any(
                row.get("max_output_tokens_per_second") is not None for row in groups
            )
            else None
        ),
        "savings_vs_cloud_marginal": sum(
            float(row["savings_vs_cloud_marginal"]) for row in groups
        ),
        "savings_vs_cloud_fully_loaded": sum(
            float(row["savings_vs_cloud_fully_loaded"]) for row in groups
        ),
    }
    return {
        "window_seconds": window_seconds,
        "group_count": len(groups),
        "totals": totals,
        "groups": groups,
    }


__all__ = [
    "AccountingConfig",
    "AccountingSnapshot",
    "BenchmarkDefaultEntry",
    "RequestAccountingRecord",
    "RequestTiming",
    "TelemetryProvenance",
    "TokenUsage",
    "build_provenance",
    "compute_benchmark_displacement",
    "compute_accounting_snapshot",
    "load_accounting_config_from_env",
    "lookup_comparator_cost",
    "summarize_accounting_records",
]
