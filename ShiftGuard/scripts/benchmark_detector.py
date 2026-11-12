"""AutoDL ONLY: synchronized end-to-end GPU benchmark, including failure coverage."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classifier import load_detector
from src.concepts import load_concepts
from src.cpd_adapter import CPDAdapter, verify_official_bridge
from src.detector import Detector
from src.feature_extractor import load_samples
from src.hidden_state import HiddenStateExtractor
from src.model_loader import load_config, load_from_config
from src.profiling import benchmark
from src.provenance import digest, fresh_directory
from src.experiment import extraction_config
from src.safety_shift import save_json_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/model.yaml")
    parser.add_argument("--classifier", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg["experiment"]["feature_mode"] != "cpd":
        raise ValueError("Need separately trained automatic artifact")
    if cfg["cpd"]["backend"] == "official":
        verify_official_bridge(cfg["cpd"])
    bundle = load_detector(args.classifier, {"feature_mode": "cpd", "extraction_config_hash": digest(extraction_config(cfg))})
    out = fresh_directory(args.output_dir)
    started = time.perf_counter()
    model, tokenizer = load_from_config(cfg)
    import torch
    torch.cuda.synchronize(cfg["model"]["device"])
    loading = time.perf_counter()-started
    ec = cfg["extraction"]
    extractor = HiddenStateExtractor(model, tokenizer, max_input_tokens=ec["max_input_tokens"],
        use_chat_template=ec["use_chat_template"], system_prompt=ec["system_prompt"],
        add_generation_prompt=ec["add_generation_prompt"], raw_add_special_tokens=ec["raw_add_special_tokens"])
    concepts = load_concepts(cfg["concepts"]["path"], extractor.extraction_spec(ec["selected_layer"])) if cfg["concepts"].get("path") else None
    if concepts and concepts.metadata != bundle["metadata"]["concepts"]:
        raise ValueError("Detector and concept artifact mismatch")
    detector = Detector(extractor, CPDAdapter(extractor, cfg["cpd"]), bundle, concepts,
                        failure_policy=cfg["experiment"]["failure_policy"])
    prompts = [r["full_prompt"] for r in load_samples(args.input)]
    report = benchmark(detector, prompts, cfg["profiling"]["warmup"], cfg["profiling"]["repeats"], loading)
    save_json_report(report, out / "benchmark.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
