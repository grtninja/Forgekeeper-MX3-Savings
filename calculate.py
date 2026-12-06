"""Calculate local inference cost against an operator-supplied cloud comparison."""
import argparse
import json
import math

from memryx_mx3_python_shim.accounting import (
    AccountingConfig, ComparatorPriceEntry, TokenUsage, compute_accounting_snapshot,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prompt-tokens", "completion-tokens"):
        parser.add_argument("--" + name, type=int, required=True)
    for name in ("duration-ms", "energy-kwh", "electricity-per-kwh", "cloud-input-per-million", "cloud-output-per-million", "hardware-cost", "lifetime-hours", "host-cost-per-hour"):
        parser.add_argument("--" + name, type=float, required=True)
    parser.add_argument("--energy-estimated", action="store_true")
    args = parser.parse_args()
    for name, value in vars(args).items():
        if not math.isfinite(value) or value < 0:
            parser.error(name.replace("_", "-") + " must be finite and nonnegative")
    total = args.prompt_tokens + args.completion_tokens
    if total == 0 or args.duration_ms == 0 or args.lifetime_hours == 0:
        parser.error("token total, duration and hardware lifetime must be positive")
    config = AccountingConfig(
        price_book_version="user-supplied",
        local_energy_rate_per_kwh=args.electricity_per_kwh,
        hardware_acquisition_cost=args.hardware_cost,
        expected_lifetime_hours=args.lifetime_hours,
        utilization_share=1.0,
        fixed_host_cost_per_hour=args.host_cost_per_hour,
        comparator_entries=(ComparatorPriceEntry(
            provider_id="comparison", model="comparison", route_type="chat",
            input_per_million_tokens=args.cloud_input_per_million,
            output_per_million_tokens=args.cloud_output_per_million,
        ),),
    )
    snapshot = compute_accounting_snapshot(
        config=config, provider="mx3", model="local", route_type="chat",
        token_usage=TokenUsage(args.prompt_tokens, args.completion_tokens, total),
        total_response_ms=args.duration_ms, energy_kwh=args.energy_kwh,
        energy_inferred=args.energy_estimated,
        comparator_provider="comparison", comparator_model="comparison",
    )
    print(json.dumps(snapshot.as_dict(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
