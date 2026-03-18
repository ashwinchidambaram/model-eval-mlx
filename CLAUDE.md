# CLAUDE.md

## Project Overview

Ollama Model Eval -- a web GUI + CLI for evaluating Ollama models on hardware performance and response quality. 397 test cases across 12 preset suites (reasoning, coding, writing, vision, tool calling, safety, instruction following, multilingual, consistency, conversation, quick, standard).

## Tech Stack

FastAPI + HTMX + SQLite + Chart.js. No build system. Jinja2 templates with HTMX partials. Pico CSS for styling. All frontend deps vendored in `src/ollama_model_eval/static/vendor/`.

## Key Commands

- `pip install -e ".[dev]"` -- Install with dev deps
- `ollama-model-eval serve --reload` -- Dev server with auto-reload
- `ollama-model-eval benchmark --model llama3.1:8b --suite quick` -- Run benchmark from CLI
- `pytest` -- Run tests
- `pytest -v` -- Run tests with verbose output
- `ruff check src/` -- Lint
- `ruff format src/` -- Format
- `pyright src/` -- Type check

## Project Structure

- `src/ollama_model_eval/` -- Main package
- `src/ollama_model_eval/app.py` -- FastAPI application factory
- `src/ollama_model_eval/config.py` -- Pydantic Settings (env vars / .env)
- `src/ollama_model_eval/database.py` -- SQLite via aiosqlite, migrations
- `src/ollama_model_eval/deps.py` -- FastAPI dependency injection
- `src/ollama_model_eval/__main__.py` -- CLI entry point (argparse)
- `src/ollama_model_eval/models/` -- Pydantic data models (benchmark, ollama, presets, scoring, statistics, system)
- `src/ollama_model_eval/services/` -- Business logic (benchmark, contamination, hardware, monitor, ollama, results, scoring, statistics)
- `src/ollama_model_eval/routes/` -- FastAPI routers (benchmarks, hardware, models, pages, results, settings, suites, system)
- `src/ollama_model_eval/templates/` -- Jinja2 HTML templates
- `src/ollama_model_eval/static/` -- CSS, JS, vendored libs (htmx, pico.css, chart.js)
- `src/ollama_model_eval/presets/` -- TOML test suite definitions (12 files, 397 tests)
- `tests/` -- Pytest test suite (pytest-asyncio, asyncio_mode=auto)

## Important Patterns

- All Ollama durations are in **nanoseconds** -- convert with `/1e9`
- Use `ollama.chat()` for ALL inference (not `generate()`)
- Model digest comes from `list()` not `show()`
- Parameterized SQL only (`?` placeholders, never f-strings)
- Explicit `db.commit()` after each write
- SSE uses `StreamingResponse` with `text/event-stream`
- `keep_alive=-1` during benchmarks, `0` after
- Scoring methods return `ScoreResult` with score 0.0--1.0
- Category aggregation uses trimmed mean (10%), overall uses weighted geometric mean
- Confidence intervals: Wilson score for pass-rate, bootstrap BCa for score distribution
- Configuration via pydantic-settings: reads env vars and `.env` file
- Test presets require `[tests.contamination]` metadata on every test case

## Code Style

- Ruff: line-length 100, target Python 3.11, rules E/F/I/N/W/UP
- Pyright: basic mode, Python 3.11
- pytest-asyncio: `asyncio_mode = "auto"` (no decorators needed for async tests)
