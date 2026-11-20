# r3al.ai preparation

Everything I did while preparing for r3al.ai, one folder per week.

| Week | Topic | Notes |
|------|-------|-------|
| [week-0](week-0/README.md) | WSL2 + CUDA setup, first GPU measurements (number formats, compute vs memory bound) | RTX 3060, 12 GB |
| week-1 | | |
| week-2 | | |
| week-3 | | |
| week-4 | | |

## Setup

One shared Python environment for all weeks, managed with [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                   # create .venv from uv.lock
uv run python week-0/hello_gpu.py         # run any week's script from the repo root
```

## Layout

```
pyproject.toml, uv.lock   shared dependencies (add new ones with `uv add <pkg>`)
src/r3al_prep/            reusable code shared between weeks (import r3al_prep)
week-N/                   that week's scripts + README.md with results and notes
```

Each week's README follows the same shape: Done, Results, What I learned,
Open questions / next, AI tool use.
