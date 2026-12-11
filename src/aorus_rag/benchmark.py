"""Locally reproducible latency and resource sampling, without high-level RAG frameworks."""
from __future__ import annotations
import hashlib
import json
import platform
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .data import load_evidence
from .generation import GGUFGenerator, missing_evidence, refusal
from .retrieval import Retriever
from .spec_answer import direct_answer


@dataclass
class Sample:
    question: str
    answer: str
    status: str
    retrieval_ms: float
    ttft_ms: float | None
    response_ms: float
    visible_tokens_estimate: int
    visible_tps_estimate: float | None
    evidence_ids: list[str]


class ResourceSampler:
    """Sample process RSS and whole-GPU used memory (not per-process VRAM).

    Polling can miss brief spikes; background GPU use also contributes.
    """
    def __init__(self, interval: float = 0.20):
        self.interval = interval
        self.running = threading.Event()
        self.worker = None
        self.max_rss_mib = None
        self.max_gpu_used_mib = None
        self.gpu_samples = 0
        self.gpu_available = shutil.which("nvidia-smi") is not None
        try:
            import psutil
            self.proc = psutil.Process()
        except ImportError:
            self.proc = None

    def _poll(self):
        while self.running.is_set():
            if self.proc is not None:
                try:
                    value = self.proc.memory_info().rss / 1024**2
                    self.max_rss_mib = max(self.max_rss_mib or 0, value)
                except Exception:
                    pass
            if self.gpu_available:
                try:
                    result = subprocess.run(
                        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=3,
                    )
                    if result.returncode == 0:
                        readings = [float(x.strip()) for x in result.stdout.splitlines() if x.strip()]
                        if readings:
                            self.max_gpu_used_mib = max(self.max_gpu_used_mib or 0, max(readings))
                            self.gpu_samples += 1
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    pass
            time.sleep(self.interval)

    def __enter__(self):
        self.running.set()
        self.worker = threading.Thread(target=self._poll, daemon=True)
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.running.clear()
        if self.worker is not None:
            self.worker.join(timeout=4)


def run_benchmark(model_path: str, data_path: str, questions: list[str],
                  gpu_layers: int = 0, context_size: int = 2048,
                  warmup: int = 1, repeat: int = 1, top_k: int = 4) -> dict:
    model_file = Path(model_path)
    if not model_file.is_file():
        raise FileNotFoundError(model_path)
    sha = hashlib.sha256()
    with model_file.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    retriever = Retriever(load_evidence(data_path))
    with ResourceSampler() as resource:
        start_load = time.perf_counter()
        generator = GGUFGenerator(model_path, context_size, gpu_layers)
        model_load_ms = (time.perf_counter() - start_load) * 1000
        # Warmups are recorded separately from measured runs.
        warmup_q = questions[0]
        for _ in range(warmup):
            hits = retriever.search(warmup_q, top_k=top_k)
            if not missing_evidence(warmup_q, hits):
                for _ in generator.stream(warmup_q, hits):
                    pass
        samples: list[Sample] = []
        for _ in range(repeat):
            for question in questions:
                start = time.perf_counter()
                hits = retriever.search(question, top_k=top_k)
                retrieved = time.perf_counter()
                if missing_evidence(question, hits):
                    answer = refusal(question)
                    samples.append(Sample(question, answer, "precheck_refusal",
                        (retrieved-start)*1000, None, (time.perf_counter()-start)*1000,
                        0, None, [hit.doc.eid for hit in hits]))
                    continue
                direct = direct_answer(question, hits)
                if direct is not None:
                    samples.append(Sample(question, direct, "direct_spec",
                        (retrieved-start)*1000, None, (time.perf_counter()-start)*1000,
                        0, None, [hit.doc.eid for hit in hits]))
                    continue
                gen_start = time.perf_counter()
                first = None
                parts = []
                for token in generator.stream(question, hits):
                    if token:
                        if first is None:
                            first = time.perf_counter()
                        parts.append(token)
                end = time.perf_counter()
                answer = "".join(parts)
                n = generator.count_visible_tokens(answer)
                duration_after_first = (end-first) if first is not None else None
                tps = (n-1)/duration_after_first if n > 1 and duration_after_first and duration_after_first > 0 else None
                samples.append(Sample(question, answer, "generated", (retrieved-start)*1000,
                    (first-gen_start)*1000 if first is not None else None,
                    (end-start)*1000, n, tps, [hit.doc.eid for hit in hits]))
    return {
        "methodology": {
            "ttft": "generation-call start to first VISIBLE emitted text; excludes retrieval and model loading",
            "tps": "(estimated visible answer tokens - 1) / time from first visible text to stream end; approximate, not engine token telemetry",
            "gpu_memory": "maximum nvidia-smi whole-GPU memory.used during periodic sampling; may miss spikes and includes other processes",
            "ram": "peak Python process resident set size (RSS) sampled periodically, not total system RAM",
            "model_load": "separately measured wall time; may be affected by disk cache",
            "direct_spec": "deterministic evidence answer; no LLM generation; TTFT and TPS not applicable",
            "not_4gb_proof": "results on a 6GB GPU do NOT establish deployment on an actual 4GB GPU",
        },
        "environment": {
            "os": platform.platform(), "python": platform.python_version(),
            "model_filename": model_file.name, "model_sha256": sha.hexdigest(),
            "gpu_layers_requested": gpu_layers, "context_size": context_size,
            "top_k": top_k, "warmup_runs": warmup, "repeats": repeat,
            "resource_sample_interval_s": resource.interval,
            "gpu_query_available": resource.gpu_available,
        },
        "model_load_ms": round(model_load_ms, 2),
        "resource": {
            "peak_process_rss_mib_sampled": resource.max_rss_mib,
            "peak_whole_gpu_used_mib_sampled": resource.max_gpu_used_mib,
            "gpu_sample_count": resource.gpu_samples,
        },
        "samples": [asdict(sample) for sample in samples],
    }


def write_markdown(results: dict, output: Path):
    env = results["environment"]
    rows = ["# Local RAG inference benchmark", "", "## Reproduction", "",
            f"- Model: `{env['model_filename']}`", f"- Model SHA256: `{env['model_sha256']}`",
            f"- Requested GPU layers: {env['gpu_layers_requested']}",
            f"- Context length: {env['context_size']}",
            f"- Warmup runs: {env['warmup_runs']}; repeats: {env['repeats']}",
            f"- Model load: {results['model_load_ms']} ms", "", "## Resource observations", ""]
    for k, v in results["resource"].items():
        rows.append(f"- {k}: {v if v is not None else 'not measured'}")
    rows += ["", "## Per-question results", "",
             "| Question | Status | Retrieval ms | TTFT ms | Visible TPS estimate | Evidence |",
             "|---|---|---:|---:|---:|---|"]
    for s in results["samples"]:
        safeq = s["question"].replace("|", "\\|").replace("\n", " ")
        ttft = f"{s['ttft_ms']:.1f}" if s['ttft_ms'] is not None else "N/A"
        tps = f"{s['visible_tps_estimate']:.1f}" if s['visible_tps_estimate'] is not None else "N/A"
        rows.append(f"| {safeq} | {s['status']} | {s['retrieval_ms']:.1f} | "
                    f"{ttft} | {tps} | {', '.join(s['evidence_ids'])} |")
    rows += ["", "## Measurement caveats", ""]
    for value in results["methodology"].values():
        rows.append(f"- {value}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(rows) + "\n", encoding="utf-8")
