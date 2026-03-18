"""CLI entry point for mlx-model-eval."""

from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import sys
import time
from typing import Any


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="mlx-model-eval",
        description="Evaluate MLX models on Apple Silicon performance and response quality",
    )
    from mlx_model_eval import __version__
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ── serve command (default - starts web UI) ──────────────────────
    serve_parser = subparsers.add_parser("serve", help="Start the web UI server")
    serve_parser.add_argument("--host", default="127.0.0.1", help="Host to bind to (default: 127.0.0.1)")
    serve_parser.add_argument("--port", type=int, default=8000, help="Port to bind to (default: 8000)")
    serve_parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")

    # ── benchmark command ────────────────────────────────────────────
    bench_parser = subparsers.add_parser("benchmark", help="Run a benchmark from the command line")
    bench_parser.add_argument(
        "--model", required=True,
        help="Model name (HuggingFace repo ID, e.g., mlx-community/Llama-3.2-3B-Instruct-4bit)",
    )
    bench_parser.add_argument(
        "--suite", default="quick",
        help="Test suite preset name (quick, standard, reasoning, coding, etc.)",
    )
    bench_parser.add_argument("--output", "-o", help="Output file path (JSON)")
    bench_parser.add_argument("--max-tokens", type=int, default=512, help="Max tokens per response")
    bench_parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    bench_parser.add_argument("--num-ctx", type=int, default=4096, help="Context window size")
    bench_parser.add_argument("--timeout", type=int, default=120, help="Per-prompt timeout in seconds")
    bench_parser.add_argument("--verbose", "-v", action="store_true", help="Show detailed progress per prompt")
    bench_parser.add_argument("--quiet", "-q", action="store_true", help="Only show final results")

    # ── list command ─────────────────────────────────────────────────
    list_parser = subparsers.add_parser("list", help="List available models, suites, or past runs")
    list_parser.add_argument("what", choices=["models", "suites", "runs"], help="What to list")

    # ── results command ──────────────────────────────────────────────
    results_parser = subparsers.add_parser("results", help="View or export results for a benchmark run")
    results_parser.add_argument("run_id", type=int, help="Benchmark run ID")
    results_parser.add_argument(
        "--format", choices=["json", "csv", "markdown", "summary"], default="summary",
        help="Output format (default: summary)",
    )
    results_parser.add_argument("--output", "-o", help="Output file path")

    # ── compare command ──────────────────────────────────────────────
    compare_parser = subparsers.add_parser("compare", help="Compare two or more benchmark runs")
    compare_parser.add_argument("run_ids", nargs="+", type=int, help="Run IDs to compare")
    compare_parser.add_argument(
        "--format", choices=["json", "summary"], default="summary",
        help="Output format (default: summary)",
    )

    # ── hardware command ─────────────────────────────────────────────
    hw_parser = subparsers.add_parser("hardware", help="Show current hardware info")
    hw_parser.add_argument("--json", action="store_true", dest="as_json", help="Output as JSON")

    args = parser.parse_args()

    if args.command is None or args.command == "serve":
        _serve(args)
    elif args.command == "benchmark":
        asyncio.run(_benchmark(args))
    elif args.command == "list":
        asyncio.run(_list_cmd(args))
    elif args.command == "results":
        asyncio.run(_results(args))
    elif args.command == "compare":
        asyncio.run(_compare(args))
    elif args.command == "hardware":
        _hardware(args)


# =====================================================================
# serve
# =====================================================================

def _find_free_port(host: str, preferred: int) -> int:
    """Return *preferred* if available, otherwise find a free port."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, preferred))
            return preferred
        except OSError:
            pass
    # Preferred port taken — let the OS pick one
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def _serve(args: argparse.Namespace) -> None:
    """Start the FastAPI web server."""
    import uvicorn

    host = getattr(args, "host", "127.0.0.1")
    preferred_port = getattr(args, "port", 8000)
    reload = getattr(args, "reload", False)

    port = _find_free_port(host, preferred_port)
    if port != preferred_port:
        print(f"Port {preferred_port} is in use, using port {port} instead")

    uvicorn.run(
        "mlx_model_eval.app:create_app",
        factory=True,
        host=host,
        port=port,
        reload=reload,
    )


# =====================================================================
# benchmark
# =====================================================================

async def _benchmark(args: argparse.Namespace) -> None:
    """Run a benchmark from the CLI with real-time progress."""
    from .config import Settings
    from .database import open_db, run_migrations
    from .models.benchmark import BenchmarkConfig
    from .routes.suites import load_all_presets
    from .services.benchmark_service import BenchmarkService
    from .services.mlx_service import MLXService
    from .services.results_service import ResultsService
    from .services.scoring_service import ScoringService

    settings = Settings()

    # ── Initialise database ──────────────────────────────────────────
    async with open_db(settings.db_path) as db:
        await run_migrations(db)

    # ── Check MLX availability ───────────────────────────────────────
    mlx_svc = MLXService(model_cache_dir=settings.mlx_model_cache_dir)
    if not await mlx_svc.health_check():
        print(
            "Error: MLX Metal backend is not available.",
            file=sys.stderr,
        )
        print("Make sure you're running on Apple Silicon with mlx-lm installed.", file=sys.stderr)
        print("Install with: pip install mlx-lm mlx-vlm", file=sys.stderr)
        sys.exit(1)

    # ── Verify the model is available locally ────────────────────────
    models = await mlx_svc.list_models()
    model_names = [str(m.get("name", "")) for m in models]
    model_match = _find_model(args.model, model_names)
    if model_match is None:
        print(f"Error: Model '{args.model}' not found locally.", file=sys.stderr)
        if model_names:
            print("Available models:", file=sys.stderr)
            for name in model_names:
                print(f"  - {name}", file=sys.stderr)
        else:
            print("No MLX models found in cache.", file=sys.stderr)
            print("Download a model with: huggingface-cli download mlx-community/Llama-3.2-3B-Instruct-4bit", file=sys.stderr)
        sys.exit(1)

    # ── Load suite preset ────────────────────────────────────────────
    presets = load_all_presets()
    preset = _resolve_preset(args.suite, presets)
    if preset is None:
        print(f"Error: Suite '{args.suite}' not found.", file=sys.stderr)
        print("Available suites:", file=sys.stderr)
        for name in sorted(presets.keys()):
            meta = presets[name].meta
            print(f"  - {name:25s} ({len(presets[name].tests)} tests) {meta.description}")
        sys.exit(1)

    if not args.quiet:
        print(f"Starting benchmark: {model_match}")
        print(f"  Suite:       {preset.meta.name} ({len(preset.tests)} tests)")
        print(f"  Max tokens:  {args.max_tokens}")
        print(f"  Temperature: {args.temperature}")
        print(f"  Num ctx:     {args.num_ctx}")
        print(f"  Timeout:     {args.timeout}s per prompt")
        print()

    # ── Build config & services ──────────────────────────────────────
    config = BenchmarkConfig(
        model=model_match,
        suite=preset.meta.name,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        num_ctx=args.num_ctx,
        prompt_timeout=args.timeout,
    )

    results_svc = ResultsService(str(settings.db_path))
    scoring_svc = ScoringService()
    benchmark_svc = BenchmarkService(
        settings, results_svc, scoring_svc, mlx_service=mlx_svc,
    )

    # ── Start benchmark ──────────────────────────────────────────────
    try:
        run_id = await benchmark_svc.start_benchmark(config, preset)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    if not args.quiet:
        print(f"Run ID: {run_id}")

    # ── Stream progress ──────────────────────────────────────────────
    start_time = time.monotonic()
    last_line_len = 0

    try:
        if args.quiet:
            # Just wait silently
            while benchmark_svc.is_running:
                await asyncio.sleep(1.0)
        else:
            async for progress in benchmark_svc.get_progress():
                if progress is None:
                    # Heartbeat -- print elapsed time
                    elapsed = time.monotonic() - start_time
                    _overwrite_line(f"  Running... {elapsed:.0f}s elapsed", last_line_len)
                    continue

                if progress.status in ("scored", "timeout", "error", "skipped"):
                    if args.verbose:
                        status_icon = {
                            "scored": "+",
                            "timeout": "!",
                            "error": "x",
                            "skipped": "-",
                        }.get(progress.status, "?")
                        score_str = (
                            f"score={progress.score:.2f}" if progress.status == "scored" else progress.status
                        )
                        tps_str = (
                            f", {progress.tokens_per_sec:.1f} tok/s" if progress.tokens_per_sec else ""
                        )
                        print(
                            f"  [{status_icon}] [{progress.prompt_index + 1}/{progress.total_prompts}] "
                            f"{progress.prompt_id}: {score_str}{tps_str}"
                        )
                    else:
                        pct = (progress.prompt_index + 1) / max(progress.total_prompts, 1) * 100
                        bar_filled = int(pct / 2)
                        bar = "\u2588" * bar_filled + "\u2591" * (50 - bar_filled)
                        elapsed = time.monotonic() - start_time
                        eta_str = ""
                        if progress.estimated_remaining > 0:
                            eta_str = f" ETA {progress.estimated_remaining:.0f}s"
                        line = f"  [{bar}] {pct:5.1f}%  ({progress.prompt_index + 1}/{progress.total_prompts}){eta_str}"
                        _overwrite_line(line, last_line_len)
                        last_line_len = len(line)

            # Newline after progress bar
            if not args.verbose:
                print()
    except KeyboardInterrupt:
        print("\n\nInterrupted! Requesting cancellation...")
        await benchmark_svc.cancel()
        # Give it a moment to clean up
        for _ in range(10):
            if not benchmark_svc.is_running:
                break
            await asyncio.sleep(0.5)
        print("Benchmark cancelled.")
        sys.exit(130)

    # ── Fetch and display results ────────────────────────────────────
    elapsed_total = time.monotonic() - start_time
    run_data = await results_svc.export_run(run_id)

    if "error" in run_data and not run_data.get("run"):
        print(f"Error retrieving results: {run_data['error']}", file=sys.stderr)
        sys.exit(1)

    if not args.quiet:
        _print_summary(run_data, elapsed_total)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(run_data, f, indent=2, default=str)
        if not args.quiet:
            print(f"Full results saved to {args.output}")


# =====================================================================
# list
# =====================================================================

async def _list_cmd(args: argparse.Namespace) -> None:
    """List models, suites, or past runs."""
    from .config import Settings

    settings = Settings()

    if args.what == "models":
        await _list_models(settings)
    elif args.what == "suites":
        _list_suites()
    elif args.what == "runs":
        await _list_runs(settings)


async def _list_models(settings: Any) -> None:
    """List locally available MLX models from HuggingFace cache."""
    from .services.mlx_service import MLXService

    mlx_svc = MLXService(model_cache_dir=settings.mlx_model_cache_dir)
    if not await mlx_svc.health_check():
        print("Warning: MLX Metal backend is not available.", file=sys.stderr)

    models = await mlx_svc.list_models()
    if not models:
        print("No MLX models found in cache.")
        print("Download a model with: huggingface-cli download mlx-community/Llama-3.2-3B-Instruct-4bit")
        return

    print(f"{'Model':<55s} {'Size':>10s}")
    print("-" * 67)
    for m in models:
        name = str(m.get("name", ""))
        size_bytes = m.get("size", 0)
        if isinstance(size_bytes, (int, float)) and size_bytes > 0:
            size_str = _format_bytes(size_bytes)
        else:
            size_str = "?"
        print(f"{name:<55s} {size_str:>10s}")


def _list_suites() -> None:
    """List available test suites."""
    from .routes.suites import load_all_presets

    presets = load_all_presets()
    if not presets:
        print("No test suites found.")
        return

    print(f"{'Suite':<25s} {'Category':<20s} {'Tests':>6s}  Description")
    print("-" * 90)
    for name in sorted(presets.keys()):
        p = presets[name]
        print(f"{name:<25s} {p.meta.category:<20s} {len(p.tests):>6d}  {p.meta.description}")


async def _list_runs(settings: Any) -> None:
    """List past benchmark runs."""
    from .database import open_db, run_migrations
    from .services.results_service import ResultsService

    async with open_db(settings.db_path) as db:
        await run_migrations(db)

    results_svc = ResultsService(str(settings.db_path))
    runs = await results_svc.get_runs(limit=50)

    if not runs:
        print("No benchmark runs found.")
        return

    print(f"{'ID':>5s}  {'Model':<30s} {'Suite':<15s} {'Status':<12s} {'Created':<20s}")
    print("-" * 85)
    for run in runs:
        run_id = run.get("id", "?")
        model = str(run.get("model", ""))[:30]
        suite = str(run.get("suite", ""))[:15]
        status = str(run.get("status", ""))[:12]
        created = str(run.get("created_at", ""))[:19]
        print(f"{run_id:>5}  {model:<30s} {suite:<15s} {status:<12s} {created:<20s}")


# =====================================================================
# results
# =====================================================================

async def _results(args: argparse.Namespace) -> None:
    """View or export results for a benchmark run."""
    from .config import Settings
    from .database import open_db, run_migrations
    from .services.results_service import ResultsService

    settings = Settings()

    async with open_db(settings.db_path) as db:
        await run_migrations(db)

    results_svc = ResultsService(str(settings.db_path))
    run_data = await results_svc.export_run(args.run_id)

    if "error" in run_data and not run_data.get("run"):
        print(f"Error: {run_data['error']}", file=sys.stderr)
        sys.exit(1)

    fmt = getattr(args, "format", "summary")
    output_path = getattr(args, "output", None)

    if fmt == "json":
        text = json.dumps(run_data, indent=2, default=str)
    elif fmt == "csv":
        text = _results_to_csv(run_data)
    elif fmt == "markdown":
        text = _results_to_markdown(run_data)
    else:
        _print_summary(run_data)
        if output_path:
            # Also save JSON when summary is printed to stdout
            with open(output_path, "w") as f:
                json.dump(run_data, f, indent=2, default=str)
            print(f"Full results saved to {output_path}")
        return

    if output_path:
        with open(output_path, "w") as f:
            f.write(text)
        print(f"Results saved to {output_path}")
    else:
        print(text)


# =====================================================================
# compare
# =====================================================================

async def _compare(args: argparse.Namespace) -> None:
    """Compare two or more benchmark runs side by side."""
    from .config import Settings
    from .database import open_db, run_migrations
    from .services.results_service import ResultsService

    settings = Settings()

    async with open_db(settings.db_path) as db:
        await run_migrations(db)

    results_svc = ResultsService(str(settings.db_path))

    # Fetch all requested runs
    runs: list[dict[str, Any]] = []
    for rid in args.run_ids:
        run_data = await results_svc.export_run(rid)
        if "error" in run_data and not run_data.get("run"):
            print(f"Warning: Run {rid} not found, skipping.", file=sys.stderr)
            continue
        runs.append(run_data)

    if len(runs) < 2:
        print("Error: Need at least 2 valid runs to compare.", file=sys.stderr)
        sys.exit(1)

    fmt = getattr(args, "format", "summary")

    if fmt == "json":
        print(json.dumps(runs, indent=2, default=str))
        return

    # Summary comparison
    _print_comparison(runs)


# =====================================================================
# hardware
# =====================================================================

def _hardware(args: argparse.Namespace) -> None:
    """Show current hardware information."""
    from .services.hardware_service import detect_hardware

    snapshot = detect_hardware()

    if getattr(args, "as_json", False):
        print(json.dumps(snapshot.model_dump(), indent=2, default=str))
        return

    print("Hardware Information")
    print("=" * 50)
    print(f"  CPU:   {snapshot.cpu_name}")
    print(f"         {snapshot.cpu_cores} cores @ {snapshot.cpu_freq_mhz:.0f} MHz")
    print(f"         Usage: {snapshot.cpu_percent:.1f}%")
    print()
    print(f"  RAM:   {snapshot.ram_total / (1024**3):.1f} GB total")
    print(f"         {snapshot.ram_available / (1024**3):.1f} GB available")
    print(f"         {snapshot.ram_used / (1024**3):.1f} GB used ({snapshot.ram_percent:.0f}%)")
    print()
    print(f"  Disk:  {snapshot.disk_total / (1024**3):.0f} GB total, {snapshot.disk_free / (1024**3):.0f} GB free")

    if snapshot.gpu:
        print()
        print(f"  GPU:   {snapshot.gpu.name}")
        print(f"         Vendor: {snapshot.gpu.vendor}")
        if snapshot.gpu.is_unified:
            print("         Unified Memory (shared with CPU)")
        else:
            if snapshot.gpu.memory_total > 0:
                print(f"         VRAM: {snapshot.gpu.memory_total / (1024**3):.1f} GB total")
                print(f"               {snapshot.gpu.memory_free / (1024**3):.1f} GB free")
            if snapshot.gpu.utilization > 0:
                print(f"         Utilization: {snapshot.gpu.utilization:.0f}%")

    print()


# =====================================================================
# Output formatting helpers
# =====================================================================

def _print_summary(run_data: dict[str, Any], elapsed_seconds: float | None = None) -> None:
    """Print a human-readable summary of benchmark results."""
    run = run_data.get("run", {})
    model = run.get("model", "Unknown")
    suite = run.get("suite", "Unknown")
    status = run.get("status", "Unknown")

    print()
    print("=" * 64)
    print(f"  Benchmark Results: {model}")
    print(f"  Suite:  {suite}")
    print(f"  Status: {status}")
    if elapsed_seconds is not None:
        print(f"  Time:   {elapsed_seconds:.1f}s")
    print("=" * 64)

    # Category scores
    run_scores = run_data.get("run_scores", [])
    if run_scores:
        print()
        print(f"  {'Category':<25s} {'Score':>6s} {'CI':>16s} {'N':>4s}  Grade")
        print("  " + "-" * 58)
        for score in run_scores:
            cat = score.get("category", "")
            val = score.get("score", 0)
            ci_l = score.get("ci_lower")
            ci_u = score.get("ci_upper")
            n = score.get("sample_count", 0)
            grade = _score_to_grade(val)

            ci_str = ""
            if ci_l is not None and ci_u is not None:
                ci_str = f"[{ci_l:.1f}, {ci_u:.1f}]"

            print(f"  {cat:<25s} {val:>6.1f} {ci_str:>16s} {n:>4d}  {grade}")

    # Performance metrics from individual results
    results = run_data.get("results", [])
    if results:
        tps_values = [r.get("tokens_per_sec", 0) for r in results if r.get("tokens_per_sec")]
        ttft_values = [r.get("ttft", 0) for r in results if r.get("ttft")]
        timeout_count = sum(1 for r in results if r.get("timeout_flag"))
        refusal_count = sum(1 for r in results if r.get("refusal_flag"))

        print()
        print("  Performance")
        print("  " + "-" * 40)
        if tps_values:
            avg_tps = sum(tps_values) / len(tps_values)
            min_tps = min(tps_values)
            max_tps = max(tps_values)
            print(f"  Tokens/sec:  avg {avg_tps:.1f}, min {min_tps:.1f}, max {max_tps:.1f}")
        if ttft_values:
            avg_ttft = sum(ttft_values) / len(ttft_values)
            print(f"  Avg TTFT:    {avg_ttft:.2f}s")
        print(f"  Total prompts: {len(results)}")
        if timeout_count:
            print(f"  Timeouts:      {timeout_count}")
        if refusal_count:
            print(f"  Refusals:      {refusal_count}")

    print()


def _print_comparison(runs: list[dict[str, Any]]) -> None:
    """Print a side-by-side comparison of benchmark runs."""
    print()
    print("=" * 70)
    print("  Benchmark Comparison")
    print("=" * 70)

    # Header row
    labels = []
    for rd in runs:
        run = rd.get("run", {})
        rid = run.get("id", "?")
        model = str(run.get("model", "?"))
        label = f"#{rid} {model}"
        if len(label) > 20:
            label = label[:20]
        labels.append(label)

    header = f"  {'Category':<25s}"
    for label in labels:
        header += f" {label:>20s}"
    print(header)
    print("  " + "-" * (25 + 21 * len(labels)))

    # Collect all categories
    all_categories: set[str] = set()
    for rd in runs:
        for score in rd.get("run_scores", []):
            all_categories.add(score.get("category", ""))

    for cat in sorted(all_categories):
        row = f"  {cat:<25s}"
        for rd in runs:
            val = None
            for score in rd.get("run_scores", []):
                if score.get("category") == cat:
                    val = score.get("score", 0)
                    break
            if val is not None:
                grade = _score_to_grade(val)
                row += f" {val:>14.1f} ({grade})"
            else:
                row += f" {'---':>20s}"
        print(row)

    # Performance comparison
    print()
    row = f"  {'Avg tokens/sec':<25s}"
    for rd in runs:
        results = rd.get("results", [])
        tps_values = [r.get("tokens_per_sec", 0) for r in results if r.get("tokens_per_sec")]
        if tps_values:
            avg_tps = sum(tps_values) / len(tps_values)
            row += f" {avg_tps:>20.1f}"
        else:
            row += f" {'---':>20s}"
    print(row)

    row = f"  {'Total prompts':<25s}"
    for rd in runs:
        n = len(rd.get("results", []))
        row += f" {n:>20d}"
    print(row)

    print()


def _results_to_csv(run_data: dict[str, Any]) -> str:
    """Convert results to CSV string."""
    output = io.StringIO()
    writer = csv.writer(output)

    # Header
    writer.writerow([
        "prompt_id", "category", "prompt_text", "response",
        "tokens_per_sec", "ttft", "eval_count", "total_duration",
        "timeout_flag", "refusal_flag", "quality_score",
    ])

    for result in run_data.get("results", []):
        # Get best quality score
        q_scores = result.get("quality_scores", [])
        quality_score = q_scores[0].get("score", "") if q_scores else ""

        writer.writerow([
            result.get("prompt_id", ""),
            result.get("category", ""),
            result.get("prompt_text", ""),
            result.get("response", ""),
            result.get("tokens_per_sec", 0),
            result.get("ttft", 0),
            result.get("eval_count", 0),
            result.get("total_duration", 0),
            result.get("timeout_flag", False),
            result.get("refusal_flag", False),
            quality_score,
        ])

    return output.getvalue()


def _results_to_markdown(run_data: dict[str, Any]) -> str:
    """Convert results to a markdown report."""
    run = run_data.get("run", {})
    lines: list[str] = []

    lines.append(f"# Benchmark Results: {run.get('model', 'Unknown')}")
    lines.append("")
    lines.append(f"- **Suite:** {run.get('suite', 'Unknown')}")
    lines.append(f"- **Status:** {run.get('status', 'Unknown')}")
    lines.append(f"- **Created:** {run.get('created_at', '')}")
    lines.append("")

    # Scores table
    run_scores = run_data.get("run_scores", [])
    if run_scores:
        lines.append("## Scores")
        lines.append("")
        lines.append("| Category | Score | CI | N | Grade |")
        lines.append("|----------|------:|---:|--:|-------|")
        for score in run_scores:
            cat = score.get("category", "")
            val = score.get("score", 0)
            ci_l = score.get("ci_lower")
            ci_u = score.get("ci_upper")
            n = score.get("sample_count", 0)
            grade = _score_to_grade(val)
            ci_str = f"[{ci_l:.1f}, {ci_u:.1f}]" if ci_l is not None and ci_u is not None else ""
            lines.append(f"| {cat} | {val:.1f} | {ci_str} | {n} | {grade} |")
        lines.append("")

    # Results table
    results = run_data.get("results", [])
    if results:
        tps_values = [r.get("tokens_per_sec", 0) for r in results if r.get("tokens_per_sec")]
        lines.append("## Performance")
        lines.append("")
        if tps_values:
            lines.append(f"- **Avg tokens/sec:** {sum(tps_values) / len(tps_values):.1f}")
        lines.append(f"- **Total prompts:** {len(results)}")
        lines.append("")

        lines.append("## Detailed Results")
        lines.append("")
        lines.append("| # | Prompt ID | Category | Score | tok/s | Timeout |")
        lines.append("|--:|-----------|----------|------:|------:|:-------:|")
        for i, result in enumerate(results, 1):
            pid = result.get("prompt_id", "")
            cat = result.get("category", "")
            tps = result.get("tokens_per_sec", 0)
            timeout = "Yes" if result.get("timeout_flag") else ""
            q_scores = result.get("quality_scores", [])
            q_val = f"{q_scores[0].get('score', 0):.2f}" if q_scores else "-"
            lines.append(f"| {i} | {pid} | {cat} | {q_val} | {tps:.1f} | {timeout} |")
        lines.append("")

    return "\n".join(lines)


def _score_to_grade(score: float) -> str:
    """Convert a 0-100 score to a letter grade."""
    if score >= 95:
        return "A+"
    if score >= 90:
        return "A"
    if score >= 85:
        return "A-"
    if score >= 80:
        return "B+"
    if score >= 75:
        return "B"
    if score >= 70:
        return "B-"
    if score >= 65:
        return "C+"
    if score >= 60:
        return "C"
    if score >= 55:
        return "C-"
    if score >= 50:
        return "D+"
    if score >= 45:
        return "D"
    if score >= 40:
        return "D-"
    return "F"


def _overwrite_line(text: str, prev_len: int = 0) -> None:
    """Overwrite the current terminal line with *text*."""
    padding = max(prev_len - len(text), 0)
    print(f"\r{text}{' ' * padding}", end="", flush=True)


def _format_bytes(n: int | float) -> str:
    """Human-readable byte count (e.g., '4.7 GB')."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def _find_model(requested: str, available: list[str]) -> str | None:
    """Flexible model name matching for HuggingFace repo IDs.

    Matches exactly, or as a suffix (e.g., "Llama-3.2-3B" matches
    "mlx-community/Llama-3.2-3B-Instruct-4bit").
    """
    req_lower = requested.lower()
    for name in available:
        if name.lower() == req_lower:
            return name
    # Try matching without org prefix
    for name in available:
        n = name.lower()
        # Strip org prefix for matching
        short_name = n.split("/")[-1] if "/" in n else n
        req_short = req_lower.split("/")[-1] if "/" in req_lower else req_lower
        if short_name == req_short:
            return name
    # Substring match
    for name in available:
        if req_lower in name.lower():
            return name
    return None


def _resolve_preset(suite_name: str, presets: dict) -> Any:
    """Find a preset by name or TOML filename stem (case-insensitive)."""
    # Direct match
    if suite_name in presets:
        return presets[suite_name]
    # Case-insensitive match
    for key, preset in presets.items():
        if key.lower() == suite_name.lower():
            return preset
        if preset.meta.name.lower() == suite_name.lower():
            return preset
    return None


if __name__ == "__main__":
    main()
