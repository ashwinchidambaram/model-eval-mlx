# CLAUDE.md

## Project Overview

MLX Model Eval -- a web GUI + CLI for evaluating MLX models on Apple Silicon performance and response quality. Uses mlx-lm and mlx-vlm for native Metal inference. 397 test cases across 12 preset suites (reasoning, coding, writing, vision, tool calling, safety, instruction following, multilingual, consistency, conversation, quick, standard).

## Tech Stack

FastAPI + HTMX + SQLite + Chart.js. No build system. Jinja2 templates with HTMX partials. Pico CSS for styling. All frontend deps vendored in `src/mlx_model_eval/static/vendor/`. MLX-based inference via mlx-lm (text) and mlx-vlm (vision). Models from HuggingFace (mlx-community org).

## Key Commands

- `pip install -e ".[dev]"` -- Install with dev deps
- `mlx-model-eval serve --reload` -- Dev server with auto-reload
- `mlx-model-eval benchmark --model mlx-community/Llama-3.2-3B-Instruct-4bit --suite quick` -- Run benchmark from CLI
- `pytest` -- Run tests
- `pytest -v` -- Run tests with verbose output
- `ruff check src/` -- Lint
- `ruff format src/` -- Format
- `pyright src/` -- Type check

## Project Structure

- `src/mlx_model_eval/` -- Main package
- `src/mlx_model_eval/app.py` -- FastAPI application factory
- `src/mlx_model_eval/config.py` -- Pydantic Settings (env vars / .env)
- `src/mlx_model_eval/database.py` -- SQLite via aiosqlite, migrations
- `src/mlx_model_eval/deps.py` -- FastAPI dependency injection
- `src/mlx_model_eval/__main__.py` -- CLI entry point (argparse)
- `src/mlx_model_eval/models/` -- Pydantic data models (benchmark, mlx, presets, scoring, statistics, system)
- `src/mlx_model_eval/services/` -- Business logic (benchmark, contamination, hardware, mlx, monitor, results, scoring, statistics)
- `src/mlx_model_eval/routes/` -- FastAPI routers (benchmarks, hardware, models, pages, results, settings, suites, system)
- `src/mlx_model_eval/templates/` -- Jinja2 HTML templates
- `src/mlx_model_eval/static/` -- CSS, JS, vendored libs (htmx, pico.css, chart.js)
- `src/mlx_model_eval/presets/` -- TOML test suite definitions (12 files, 397 tests)
- `tests/` -- Pytest test suite (pytest-asyncio, asyncio_mode=auto)

## Important Patterns

- All MLX durations measured with `time.perf_counter_ns()` -- values in **nanoseconds**, convert with `/1e9`
- MLXService wraps mlx-lm `stream_generate()` for text and mlx-vlm `generate()` for vision
- Models identified by HuggingFace repo ID (e.g., `mlx-community/Llama-3.2-3B-Instruct-4bit`)
- Model discovery: scan HuggingFace cache (`scan_cache_dir()`) for local models
- Sync MLX calls wrapped in `asyncio.to_thread()` for async FastAPI
- `asyncio.Lock` around inference calls for thread safety
- Parameterized SQL only (`?` placeholders, never f-strings)
- Explicit `db.commit()` after each write
- SSE uses `StreamingResponse` with `text/event-stream`
- Model loaded before benchmark, unloaded after (via `load_model()`/`unload_model()`)
- Scoring methods return `ScoreResult` with score 0.0--1.0
- Category aggregation uses trimmed mean (10%), overall uses weighted geometric mean
- Confidence intervals: Wilson score for pass-rate, bootstrap BCa for score distribution
- Configuration via pydantic-settings: reads env vars and `.env` file
- Test presets require `[tests.contamination]` metadata on every test case

## Code Style

- Ruff: line-length 100, target Python 3.11, rules E/F/I/N/W/UP
- Pyright: basic mode, Python 3.11
- pytest-asyncio: `asyncio_mode = "auto"` (no decorators needed for async tests)
