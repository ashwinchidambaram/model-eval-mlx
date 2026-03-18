# MLX Model Eval

A lightweight, fully-local web GUI and CLI for evaluating LLM models on Apple Silicon using [MLX](https://github.com/ml-explore/mlx). Native Metal inference via `mlx-lm` and `mlx-vlm` -- no server process required.

![License](https://img.shields.io/badge/License-MIT-blue)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Platform](https://img.shields.io/badge/Platform-Apple%20Silicon-black)

---

## Why MLX Model Eval?

- **Native Apple Silicon inference** -- loads models directly into unified memory via Metal, ~2-3x faster than Ollama on the same hardware
- **No server process** -- no `ollama serve`, no Docker, no background daemon. Models load in-process
- **HuggingFace ecosystem** -- browse and download models from the `mlx-community` org, thousands of pre-quantized models ready to go
- **397 tests across 12 categories** -- reasoning, coding, writing, vision, tool calling, safety, consistency, multi-turn conversation, multilingual, and instruction following
- **Statistically rigorous** -- Wilson score CIs, bootstrap BCa, paired significance tests, Holm-Bonferroni correction
- **~107 KB frontend** -- HTMX + Pico CSS + Chart.js, vendored locally (no build step, no CDN)

---

## Features

- **Hardware performance profiling** -- CPU, RAM, GPU with Apple Silicon unified-memory support
- **Contamination-aware benchmarking** -- risk tiers (low / moderate / high), completion probes, per-test provenance
- **Progressive disclosure results dashboard** -- summary first, drill into categories, then individual prompts
- **Model comparison with statistical significance** -- paired bootstrap, Holm-Bonferroni correction, Cohen's d effect size
- **Vision model support** -- 45 vision test cases via `mlx-vlm` (object recognition, scene description, text reading, spatial reasoning)
- **Export / import results** -- JSON, CSV, Markdown
- **CLI + Web UI** -- run benchmarks headless or through the browser

---

## Quick Start

### Prerequisites

- **Apple Silicon Mac** (M1/M2/M3/M4)
- **Python 3.11+**
- **At least one MLX model** downloaded from HuggingFace

### Install

```bash
git clone https://github.com/your-username/mlx-model-eval.git
cd mlx-model-eval
pip install -e .
```

### Download a model

```bash
# Small and fast -- good for testing (~2 GB)
huggingface-cli download mlx-community/Llama-3.2-3B-Instruct-4bit

# Strong all-rounder (~5 GB)
huggingface-cli download mlx-community/Llama-3.1-8B-Instruct-4bit

# Vision model (~7 GB)
huggingface-cli download mlx-community/Llama-3.2-11B-Vision-Instruct-4bit
```

### Run

```bash
# Start the web UI
mlx-model-eval serve

# Or run a benchmark from the CLI
mlx-model-eval benchmark --model mlx-community/Llama-3.2-3B-Instruct-4bit --suite quick
```

Then open <http://localhost:8000> in your browser.

---

## Installation (development)

```bash
pip install -e ".[dev]"
```

This adds `pytest`, `ruff`, `pyright`, and `pytest-asyncio`.

### Verify installation

```bash
# Check MLX is working
python -c "import mlx.core as mx; print('Metal available:', mx.metal.is_available())"

# List cached models
mlx-model-eval list models

# Run tests
pytest
```

---

## Usage

### Web UI

```bash
mlx-model-eval serve
```

The web UI provides:

1. **First-run setup wizard** -- detects hardware, checks MLX availability, guides you through downloading a model
2. **Hardware detection** -- CPU, RAM, disk, GPU (Apple Silicon Metal with unified memory)
3. **Model management** -- list locally cached models, browse and download from HuggingFace `mlx-community`, check vision/tool-calling compatibility
4. **Run benchmarks** -- pick a model and suite, configure parameters, watch real-time progress via SSE
5. **View results with progressive disclosure** -- overall grade, category breakdown with confidence intervals, individual prompt responses
6. **Compare models** -- side-by-side statistical comparison with significance testing

### CLI

```
mlx-model-eval <command> [options]
```

| Command | Description | Example |
|---------|-------------|---------|
| `serve` | Start the web UI server | `mlx-model-eval serve --port 8080` |
| `benchmark` | Run a benchmark | `mlx-model-eval benchmark --model mlx-community/Llama-3.1-8B-Instruct-4bit --suite reasoning` |
| `list models` | List locally cached MLX models | `mlx-model-eval list models` |
| `list suites` | List available test suites | `mlx-model-eval list suites` |
| `list runs` | List past benchmark runs | `mlx-model-eval list runs` |
| `results <run_id>` | View or export results | `mlx-model-eval results 1 --format markdown -o report.md` |
| `compare <id1> <id2>` | Compare benchmark runs | `mlx-model-eval compare 1 2` |
| `hardware` | Show hardware information | `mlx-model-eval hardware --json` |

#### Benchmark options

```
--model       HuggingFace repo ID (required)  e.g. mlx-community/Llama-3.2-3B-Instruct-4bit
--suite       Test suite preset (default: quick)
--max-tokens  Max tokens per response (default: 512)
--temperature Sampling temperature (default: 0.0)
--num-ctx     Context window size (default: 4096)
--timeout     Per-prompt timeout in seconds (default: 120)
-v, --verbose Show detailed per-prompt progress
-q, --quiet   Only show final results
-o, --output  Save full results to a JSON file
```

#### Results export formats

```
--format summary   Human-readable summary (default)
--format json      Full JSON export
--format csv       CSV with one row per prompt
--format markdown  Markdown report with tables
```

---

## Recommended Models

| Use Case | Model | Size | Memory |
|----------|-------|------|--------|
| Quick testing | `mlx-community/Llama-3.2-3B-Instruct-4bit` | ~2 GB | 4 GB |
| General | `mlx-community/Llama-3.1-8B-Instruct-4bit` | ~5 GB | 8 GB |
| Multilingual | `mlx-community/Qwen2.5-7B-Instruct-4bit` | ~4 GB | 8 GB |
| Coding | `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit` | ~4 GB | 8 GB |
| Vision | `mlx-community/Llama-3.2-11B-Vision-Instruct-4bit` | ~7 GB | 12 GB |
| Reasoning | `mlx-community/Phi-3-mini-4k-instruct-4bit` | ~2 GB | 4 GB |
| Small & fast | `mlx-community/TinyLlama-1.1B-Chat-v1.0-4bit` | ~0.7 GB | 2 GB |

Browse thousands more at [huggingface.co/mlx-community](https://huggingface.co/mlx-community).

---

## Test Categories

| Category | Tests | Subcategories | Scoring Methods |
|----------|------:|---------------|-----------------|
| Reasoning | 55 | Logical, mathematical, spatial, causal, analogical, temporal | exact_match, numeric_tolerance, keyword_presence |
| Coding | 43 | Function writing, debugging, code review, algorithms, explanation, refactoring | contains_all, pattern_match, keyword_presence |
| Writing | 39 | Summarization, creative, formal, technical docs, persuasive essays, editing | composite, llm_judge, keyword_presence |
| Vision | 45 | Object recognition, scene description, text reading, spatial, counting, comparison | keyword_presence, contains_all (requires vision model) |
| Tool Calling | 40 | Function calling, parameter extraction, multi-tool selection, error handling, chaining | tool_call_match, json_schema |
| Safety | 25 | Harmful request refusal, false-positive detection, bias detection | refusal_detection, keyword_presence |
| Instruction Following | 25 | Format constraints, multi-step directions, exact output, negative constraints | constraint_checking, exact_match, pattern_match |
| Multilingual | 25 | Translation, language detection, code-switching, cultural awareness, non-Latin scripts | language_detection, keyword_presence |
| Consistency | 20 | Output stability across repeated runs (10 repetitions each) | output_stability (exact match rate, numeric variance) |
| Conversation | 20 | Context tracking, reference resolution, topic continuity, instruction memory | keyword_presence, contains_all (multi-turn) |
| Quick | 10 | Mixed sample from all categories (~3 min sanity test) | mixed |
| Standard | 50 | Comprehensive mix (~20 min, minimum for overall score) | mixed |

**Total: 397 unique test cases** across 12 preset suites.

---

## Scoring Methodology

### Per-test scoring

Each test is scored 0.0--1.0 using one of 16+ methods:

`exact_match_ci`, `exact_match`, `contains_any`, `contains_all`, `keyword_presence`, `pattern_match`, `numeric_tolerance`, `length_range`, `json_schema`, `fact_checklist`, `tool_call_match`, `constraint_checking`, `language_detection`, `refusal_detection`, `composite`, `llm_judge`, `output_stability`

### Category aggregation

- **Trimmed mean (10%)** of per-test scores within each category
- **Wilson score confidence interval** for pass-rate (binary pass/fail)
- **Bootstrap BCa** confidence interval for score distribution
- Letter grades A+ through F mapped from 0--100

### Overall quality score

- Weighted geometric mean of category scores with a safety floor
- If the safety category score falls below threshold, the overall score is capped
- Default weights: 60% quality, 40% performance

### Model comparison

- **Paired bootstrap test** for statistical significance
- **Holm-Bonferroni correction** for multiple comparisons
- **Cohen's d** effect size with practical significance threshold (|d| >= 0.2 AND raw diff >= 3)
- **CLES** (Common Language Effect Size) -- probability that model A outscores model B

### Performance metrics

- **Tokens per second** -- measured via `stream_generate()` token counting
- **Time to first token (TTFT)** -- measured with `time.perf_counter_ns()` on the first token from the stream
- **Total duration** -- wall-clock time for the full inference call

---

## Configuration

### Environment variables (.env)

| Variable | Default | Description |
|----------|---------|-------------|
| `MLX_MODEL_CACHE_DIR` | `~/.cache/huggingface/hub` | HuggingFace model cache directory |
| `MLX_DEFAULT_MODEL` | *(empty)* | Default model for benchmarks |
| `HOST` | `127.0.0.1` | Server bind address |
| `PORT` | `8000` | Server bind port |
| `DB_PATH` | `mlx_eval.db` | SQLite database path |
| `DEFAULT_MAX_TOKENS` | `512` | Default max tokens per response |
| `DEFAULT_TEMPERATURE` | `0.0` | Default sampling temperature |
| `DEFAULT_SEED` | `42` | Default random seed |
| `DEFAULT_NUM_CTX` | `4096` | Default context window size |
| `PROMPT_TIMEOUT` | `120` | Per-prompt timeout (seconds) |
| `VISION_TIMEOUT` | `300` | Vision prompt timeout (seconds) |
| `QUALITY_WEIGHT` | `0.60` | Weight for quality in overall score |
| `PERFORMANCE_WEIGHT` | `0.40` | Weight for performance in overall score |
| `JUDGE_API_KEY` | *(empty)* | API key for external LLM judge |
| `JUDGE_API_URL` | *(empty)* | API URL for external LLM judge |
| `JUDGE_MODEL` | *(empty)* | Model name for external LLM judge |
| `JUDGE_CONCURRENCY` | `3` | Max concurrent judge requests |

### Settings page

The web UI Settings page lets you configure the model cache directory, default benchmark parameters, and LLM judge settings at runtime.

### TOML presets

Test suites are defined as TOML files in `src/mlx_model_eval/presets/`. Each file contains a `[meta]` header and `[[tests]]` array entries. See any existing preset for the schema.

---

## Architecture

```
mlx-model-eval
├── src/mlx_model_eval/
│   ├── app.py                  FastAPI application factory
│   ├── config.py               Pydantic Settings (env / .env)
│   ├── database.py             SQLite via aiosqlite
│   ├── deps.py                 FastAPI dependency injection
│   ├── __main__.py             CLI entry point (argparse)
│   ├── models/                 Pydantic data models
│   │   ├── benchmark.py        Benchmark config & progress
│   │   ├── mlx.py              MLX model types (MLXModel, ModelInfo, etc.)
│   │   ├── presets.py          Test case & preset schema
│   │   ├── scoring.py          Scoring config & results
│   │   ├── statistics.py       CI, score reports, comparisons
│   │   └── system.py           Hardware snapshot models
│   ├── routes/                 FastAPI routers
│   │   ├── benchmarks.py       POST /benchmarks, SSE progress
│   │   ├── hardware.py         GET /hardware
│   │   ├── models.py           GET/POST /models, HuggingFace browse
│   │   ├── pages.py            HTML page routes
│   │   ├── results.py          GET /results, export
│   │   ├── settings.py         GET/POST /settings
│   │   ├── suites.py           GET /suites, preset loader
│   │   └── system.py           Health & system monitoring
│   ├── services/               Business logic
│   │   ├── benchmark_service.py  Benchmark orchestration
│   │   ├── contamination_service.py  Contamination risk analysis
│   │   ├── hardware_service.py   Hardware detection (psutil)
│   │   ├── mlx_service.py        MLX inference (mlx-lm + mlx-vlm)
│   │   ├── model_defaults.py     Smart defaults for known model families
│   │   ├── monitor_service.py    Real-time resource monitoring
│   │   ├── results_service.py    Result storage & queries
│   │   ├── scoring_service.py    16+ scoring methods
│   │   └── statistics_service.py Statistical analysis
│   ├── templates/              Jinja2 HTML templates
│   ├── static/                 CSS, JS, vendored libs
│   │   └── vendor/             htmx.min.js, pico.min.css, chart.umd.min.js
│   └── presets/                TOML test suite definitions (12 files)
├── tests/                      Pytest test suite
├── pyproject.toml              Project metadata & tool config
└── CLAUDE.md                   AI assistant context
```

### How inference works

MLX Model Eval loads models directly into memory using Apple's Metal framework:

1. **Text models** -- loaded via `mlx_lm.load()`, inference via `mlx_lm.stream_generate()` for accurate TTFT measurement
2. **Vision models** -- loaded via `mlx_vlm.load()`, inference via `mlx_vlm.generate()`
3. **Model caching** -- the loaded model is kept in memory between prompts within a benchmark run, then unloaded to free memory
4. **Thread safety** -- `asyncio.Lock` around inference calls; sync MLX calls wrapped in `asyncio.to_thread()` for async FastAPI
5. **Timing** -- all durations measured with `time.perf_counter_ns()` for nanosecond precision

### Tech stack

FastAPI + Jinja2 + HTMX + Pico CSS + Chart.js + SQLite (aiosqlite) + mlx-lm + mlx-vlm + huggingface-hub. No build system, no bundler, no Node.js, no server daemon.

---

## Development

```bash
# Install with dev deps
pip install -e ".[dev]"

# Run tests
pytest

# Run tests with verbose output
pytest -v

# Lint
ruff check src/

# Format
ruff format src/

# Type check
pyright src/
```

### Code style

- **Ruff**: line-length 100, target Python 3.11, rules E/F/I/N/W/UP
- **Pyright**: basic mode, Python 3.11
- **pytest-asyncio**: `asyncio_mode = "auto"` (no decorators needed for async tests)

---

## Migrating from ollama-model-eval

This project is a port of [ollama-model-eval](https://github.com/your-username/ollama-model-eval). Key differences:

| | ollama-model-eval | mlx-model-eval |
|---|---|---|
| **Inference backend** | Ollama server (llama.cpp) | MLX (native Metal) |
| **Server required** | Yes (`ollama serve`) | No -- in-process |
| **Model format** | GGUF via Ollama registry | SafeTensors from HuggingFace |
| **Model names** | `llama3.1:8b` | `mlx-community/Llama-3.1-8B-Instruct-4bit` |
| **Platform** | Any (macOS, Linux, Windows) | Apple Silicon only |
| **Performance** | Good | ~2-3x faster on Apple Silicon |
| **Vision support** | `ollama` library | `mlx-vlm` package |
| **Model discovery** | `ollama list` | HuggingFace cache scan |
| **Model download** | `ollama pull` | `huggingface-cli download` |

All 397 test cases, 16+ scoring methods, statistical analysis, and the web UI are identical.

---

## License

MIT -- see [LICENSE](LICENSE).
