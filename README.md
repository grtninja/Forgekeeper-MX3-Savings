# Forgekeeper MX3 Savings Calculator

Standalone estimation and accounting code extracted from Forgekeeper's MX3 inference
work. It compares supplied local energy and amortization against a cloud-token
counterfactual. It does not measure electricity, run models, call an API, or establish
equivalent model quality. Supply inputs in a single currency. The bundled March 2026
price-book snapshot is historical, not a current price quote; the CLI does not use it.

## Try it without an MX3

Python 3.10 or newer is enough. Use the synthetic inputs below to see the JSON
breakdown. Replace them with your own token counts, energy, hardware lifetime,
and comparison prices before using the result for a decision.

```text
python calculate.py --prompt-tokens 1000 --completion-tokens 500 --duration-ms 2000 --energy-kwh 0.00002 --electricity-per-kwh 0.25 --cloud-input-per-million 1 --cloud-output-per-million 4 --hardware-cost 300 --lifetime-hours 10000 --host-cost-per-hour 0.01
```

Add `--energy-estimated` for a modeled rather than measured energy input.
The result reports marginal and fully loaded costs separately. Negative savings
mean the comparison is cheaper. To run the included regression tests:
`python -m pytest -q` (requires pytest).

The example is not a performance claim for MX3 or a bill from any vendor.
No proprietary SDK, host identifiers, or real request records are shipped.
