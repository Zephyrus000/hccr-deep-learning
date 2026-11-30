"""Continuous batch-one CPU session on preloaded ICDAR images.

Run from the repository root (Windows requires psutil for CPU affinity):
    python scripts/benchmark_cpu_session.py --core 2 --manifest PATH/manifest.csv \
        --output results/session-01 --runs PATH/to/run-a PATH/to/run-b

Place images.lmdb beside the manifest. Each run directory needs checkpoint.pt,
checkpoint_metadata.json and labels.json. Supply compatible FP32 checkpoints
from the same dataset protocol. The order rotates across training seeds.
"""

import argparse
import json
import os
import platform
import random
from collections import defaultdict, deque
from pathlib import Path
from time import perf_counter, perf_counter_ns


def pin_cpu(core):
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {core})
        actual = os.sched_getaffinity(0)
    else:
        try:
            import psutil
        except ImportError as exc:
            raise SystemExit(
                "Install psutil for Windows CPU affinity: pip install psutil"
            ) from exc
        process = psutil.Process()
        process.cpu_affinity([core])
        actual = process.cpu_affinity()
    if set(actual) != {core}:
        raise RuntimeError(f"CPU affinity mismatch: {actual}")


def execution_order(runs):
    by_seed = defaultdict(list)
    for path, meta in runs:
        by_seed[meta["training"]["seed"]].append((path, meta))
    order = []
    for index, seed in enumerate(sorted(by_seed)):
        group = deque(
            sorted(
                by_seed[seed],
                key=lambda item: (
                    item[1]["model"]["name"],
                    item[1]["model"]["classification_head"],
                    str(item[0]),
                ),
            )
        )
        group.rotate(-index)
        order.extend(group)
    return order


def save_json(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--core", type=int, required=True, help="Allowed logical CPU ID"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New session directory"
    )
    parser.add_argument("--session-warmup-seconds", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--block-size", type=int, default=500)
    args = parser.parse_args()
    if (
        min(args.session_warmup_seconds, args.warmup, args.iterations, args.block_size)
        < 1
    ):
        parser.error("Warm-up and measurement counts must be positive")
    paths = [p.resolve() for p in args.runs]
    if len(paths) != len(set(paths)):
        parser.error("Duplicate checkpoint directories")
    if args.output.exists():
        parser.error("Use a new output directory for each session")
    pin_cpu(args.core)
    import torch

    from hccr.artifacts.checkpoints import file_digest
    from hccr.benchmarking import summarize_timings
    from hccr.evaluation.hog_fusion import OFFICIAL_COUNTS, HoldoutImages
    from hccr.models import load_model_from_run, read_checkpoint_metadata

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    runs = execution_order([(p, read_checkpoint_metadata(p)) for p in paths])
    first, meta = runs[0]
    digest = file_digest(args.manifest)
    labels = json.loads((first / "labels.json").read_text(encoding="utf-8"))["labels"]
    checksums = {}
    for path, info in runs:
        if (
            info["manifest_digest"] != digest
            or info["preprocess"] != meta["preprocess"]
            or info["labels_digest"] != meta["labels_digest"]
        ):
            parser.error(f"Incompatible manifest, preprocessing or vocabulary: {path}")
        checksums[path] = file_digest(path / "checkpoint.pt")
    data = HoldoutImages(
        args.manifest,
        "icdar",
        labels,
        meta["preprocess"],
        digest,
        OFFICIAL_COUNTS["icdar"],
    )
    indices = random.Random(7).sample(range(len(data)), args.warmup + args.iterations)
    images = [data[i][0].unsqueeze(0) for i in indices]
    data.store.close()
    warmup = images[: args.warmup]
    measured = images[args.warmup :]
    args.output.mkdir(parents=True)
    save_json(
        args.output / "session.json",
        {
            "core": args.core,
            "intra_op_threads": 1,
            "inter_op_threads": 1,
            "torch": str(torch.__version__),
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "manifest_sha256": digest,
            "scope": "model_forward",
            "split": "icdar",
            "batch_size": 1,
            "precision": "float32",
            "session_warmup_seconds": args.session_warmup_seconds,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "block_size": args.block_size,
            "execution_order": [str(p) for p, _ in runs],
            "warmup_sample_ids": [data.ids[i] for i in indices[: args.warmup]],
            "timed_sample_ids": [data.ids[i] for i in indices[args.warmup :]],
        },
    )
    for position, (path, info) in enumerate(runs):
        model = load_model_from_run(path).eval()
        with torch.inference_mode():
            if position == 0:
                deadline = perf_counter() + args.session_warmup_seconds
                i = 0
                while perf_counter() < deadline:
                    model(warmup[i % len(warmup)])
                    i += 1
            for image in warmup:
                logits = model(image)
            if logits.shape != (1, len(labels)) or not torch.isfinite(logits).all():
                raise ValueError(f"Invalid warm-up output: {path}")
            timings = []
            for image in measured:
                start = perf_counter_ns()
                model(image)
                timings.append((perf_counter_ns() - start) / 1_000_000)
            blocks = []
            for offset in range(0, len(timings), args.block_size):
                block = timings[offset : offset + args.block_size]
                blocks.append(
                    {"offset": offset, "count": len(block), **summarize_timings(block)}
                )
            save_json(
                args.output / f"run-{position + 1:03}.json",
                {
                    "run": str(path),
                    "checkpoint_sha256": checksums[path],
                    "model": info["model"],
                    "seed": info["training"]["seed"],
                    **summarize_timings(timings),
                    "blocks": blocks,
                    "timings_ms": timings,
                },
            )
            print(f"Measured {position + 1}/{len(runs)}: {path}", flush=True)
            del model


if __name__ == "__main__":
    main()
