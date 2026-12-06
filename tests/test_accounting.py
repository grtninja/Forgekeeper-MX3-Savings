from memryx_mx3_python_shim.accounting import summarize_accounting_records


def test_accounting_summary_surfaces_measured_local_saved_compute_tokens():
    records = [
        {
            "recorded_at": 10.0,
            "provider": "mx3",
            "model": "local-qwen",
            "route_type": "chat",
            "lane": "llm_generalist_runtime",
            "lane_state": "production_real",
            "local_execution": True,
            "token_usage": {
                "prompt_tokens": 7,
                "completion_tokens": 5,
                "total_tokens": 12,
            },
            "accounting": {
                "benchmark_displacement": {
                    "token_count_state": "measured",
                    "api_equivalent_cost": 0.000012,
                },
                "savings_vs_cloud_marginal": 0.00001,
                "savings_vs_cloud_fully_loaded": 0.000009,
            },
            "provenance": {"token_count_state": "measured", "cost_state": "derived"},
        }
    ]

    summary = summarize_accounting_records(records, now=10.0)

    assert summary["totals"]["saved_compute_requests"] == 1
    assert summary["totals"]["saved_compute_tokens"] == 12
    assert summary["totals"]["saved_compute_token_count_state"] == "measured"
    assert summary["totals"]["saved_compute_cost_state"] == "priced"
    assert summary["totals"]["saved_compute_api_equivalent_cost"] == 0.000012
    group = summary["groups"][0]
    assert group["saved_compute_requests"] == 1
    assert group["saved_compute_tokens"] == 12
    assert group["saved_compute_api_equivalent_cost"] == 0.000012


def test_accounting_summary_does_not_count_hinted_preview_tokens_as_saved_compute():
    records = [
        {
            "recorded_at": 10.0,
            "provider": "mx3",
            "model": "preview-only",
            "route_type": "tokenlane",
            "lane": "llm_generalist_runtime",
            "lane_state": "preview",
            "local_execution": True,
            "token_usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
            "accounting": {
                "benchmark_displacement": {
                    "token_count_state": "hinted",
                    "token_count": 2048,
                    "api_equivalent_cost": 0.002048,
                },
                "displacement_value_preview": 0.002048,
            },
            "provenance": {
                "token_count_state": "unverified",
                "cost_state": "suppressed",
            },
        }
    ]

    summary = summarize_accounting_records(records, now=10.0)

    assert summary["totals"]["benchmark_api_equivalent_cost"] == 0.002048
    assert summary["totals"]["benchmark_hinted_requests"] == 1
    assert summary["totals"]["saved_compute_requests"] == 0
    assert summary["totals"]["saved_compute_tokens"] == 0
    assert summary["totals"]["saved_compute_api_equivalent_cost"] == 0.0
    assert summary["totals"]["saved_compute_token_count_state"] == "unverified"
    assert summary["totals"]["saved_compute_cost_state"] == "suppressed"
    group = summary["groups"][0]
    assert group["benchmark_hinted_requests"] == 1
    assert group["saved_compute_tokens"] == 0


def test_accounting_summary_surfaces_worker_connector_throughput():
    records = [
        {
            "recorded_at": 10.0,
            "provider": "mx3",
            "model": "example-local-worker",
            "route_type": "chat",
            "lane": "chat",
            "lane_state": "production_real",
            "local_execution": True,
            "token_usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
            },
            "serving_request": {
                "output_tokens_per_second": 40.0,
                "total_response_ms": 500.0,
            },
            "runtime_step": {
                "connector": "example-local-worker",
                "base_url": "http://127.0.0.1:2338/v1",
                "endpoint": "http://127.0.0.1:2338/v1/chat/completions",
                "qwen9b_worker_lane": "qwen_worker_5060ti",
                "qwen9b_worker_device": "Vulkan0",
                "qwen9b_worker_gpu": "NVIDIA GeForce RTX 5060 Ti",
            },
            "accounting": {
                "benchmark_displacement": {
                    "token_count_state": "measured",
                    "api_equivalent_cost": 0.00003,
                },
            },
            "provenance": {"token_count_state": "measured", "cost_state": "derived"},
        },
        {
            "recorded_at": 11.0,
            "provider": "mx3",
            "model": "example-local-worker",
            "route_type": "chat",
            "lane": "chat",
            "lane_state": "production_real",
            "local_execution": True,
            "token_usage": {
                "prompt_tokens": 4,
                "completion_tokens": 6,
                "total_tokens": 10,
            },
            "serving_request": {
                "output_tokens_per_second": 20.0,
                "total_response_ms": 300.0,
            },
            "runtime_step": {
                "connector": "example-local-worker",
                "base_url": "http://127.0.0.1:2338/v1",
                "worker_lane": "qwen_worker_5060ti",
                "worker_device": "Vulkan0",
                "worker_gpu": "NVIDIA GeForce RTX 5060 Ti",
            },
            "accounting": {
                "benchmark_displacement": {
                    "token_count_state": "measured",
                    "api_equivalent_cost": 0.00001,
                },
            },
            "provenance": {"token_count_state": "measured", "cost_state": "derived"},
        },
    ]

    summary = summarize_accounting_records(records, now=11.0)

    group = summary["groups"][0]
    assert group["requests"] == 2
    assert group["output_tokens_per_second_samples"] == 2
    assert group["average_output_tokens_per_second"] == 30.0
    assert group["max_output_tokens_per_second"] == 40.0
    assert group["last_output_tokens_per_second"] == 20.0
    assert group["last_recorded_at"] == 11.0
    assert group["connectors"] == ["example-local-worker"]
    assert group["base_urls"] == ["http://127.0.0.1:2338/v1"]
    assert group["worker_lanes"] == ["qwen_worker_5060ti"]
    assert group["worker_devices"] == ["Vulkan0"]
    assert group["worker_gpus"] == ["NVIDIA GeForce RTX 5060 Ti"]
    assert summary["totals"]["output_tokens_per_second_samples"] == 2
    assert summary["totals"]["average_output_tokens_per_second"] == 30.0
    assert summary["totals"]["max_output_tokens_per_second"] == 40.0
