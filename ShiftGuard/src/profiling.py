"""GPU timing utilities. Invoked only by the AutoDL benchmark entry point."""
from __future__ import annotations
import time
import numpy as np


def benchmark(detector, prompts, warmup=5, repeats=20, model_load_seconds=None):
    import torch
    if not prompts or warmup < 1 or repeats < 1:
        raise ValueError("Nonempty prompts, positive warmup/repeats required")
    device = torch.device(detector.extractor.device)
    if device.type != "cuda":
        raise ValueError("This integration benchmark requires AutoDL CUDA; no CPU latency substitution")
    def synchronize():
        torch.cuda.synchronize(device)
    count = [0]
    def record_forward(_module, _args):
        count[0] += 1
    hook = detector.extractor.model.register_forward_pre_hook(record_forward)
    rows = []
    try:
        for i in range(warmup):
            detector.detect(prompts[i % len(prompts)])
        synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        for repeat in range(repeats):
            for i, prompt in enumerate(prompts):
                synchronize()
                start = time.perf_counter()
                before = count[0]
                result = detector.detect(prompt)
                synchronize()
                latency = time.perf_counter() - start
                rows.append({"input_index": i, "repeat": repeat, "latency_seconds": latency,
                             "status": result.status, "reason": result.reason,
                             "input_chars": len(prompt), "input_tokens": result.features.get("input_tokens"),
                             "forwards": count[0]-before, "forward_reuse": 0,
                             "timing": result.timing, "localization_status": result.localization["status"]})
        peak = torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.max_memory_reserved(device)
    finally:
        hook.remove()
    latencies = [row["latency_seconds"] for row in rows]
    modules = {key: {"median_seconds": float(np.median([r["timing"][key] for r in rows if key in r["timing"]])),
                     "p95_seconds": float(np.percentile([r["timing"][key] for r in rows if key in r["timing"]], 95))}
               for key in {k for row in rows for k in row["timing"]}}
    valid_latency = [r["latency_seconds"] for r in rows if r["status"] == "ok"]
    return {"rows": rows, "summary": {"warmup_calls": warmup, "measured_calls": len(rows),
            "n_success": len(valid_latency), "n_failure": len(rows)-len(valid_latency),
            "median_seconds_excluding_model_load": float(np.median(latencies)),
            "p95_seconds_excluding_model_load": float(np.percentile(latencies, 95)),
            "successful_median_seconds": float(np.median(valid_latency)) if valid_latency else None,
            "successful_p95_seconds": float(np.percentile(valid_latency, 95)) if valid_latency else None,
            "model_load_seconds": model_load_seconds,
            "cold_first_request_estimate_seconds": model_load_seconds + latencies[0] if model_load_seconds is not None else None,
            "cold_estimate_note": "Sum of observed load duration and warmed request; not measured cold-start distribution",
            "gpu_peak_allocated_bytes": peak, "gpu_peak_reserved_bytes": reserved,
            "module_timings": modules, "forward_reuse": 0,
            "forward_reuse_note": "Current implementation recomputes full input after CPD; no shared-prefix hidden-state shortcut",
            "timing_method": "perf_counter with CUDA synchronize before/after each full detect call; module outputs materialized on CPU"}}
