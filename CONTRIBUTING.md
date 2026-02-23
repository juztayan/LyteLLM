# Contributing to ALVe

Thank you for your interest in contributing to ALVe!

## Development Setup

```bash
git clone https://github.com/juzyan/LyteLLM.git
cd LyteLLM
pip install -e ".[dev]"
```

## Code Quality

```bash
# Lint
ruff check alve/ tests/

# Type check
mypy alve/

# Tests
pytest tests/ -v
```

## Guidelines

1. **All optimizations must be toggleable** — never force a behavior
2. **Benchmark before and after** — no optimization without measurement
3. **Modular design** — subsystems must not have hard dependencies on each other
4. **Graceful fallback** — features must degrade safely when disabled
5. **Deterministic mode** — always support reproducible execution

## Pull Request Process

1. Fork the repo and create a feature branch
2. Write tests for new functionality
3. Ensure all tests pass
4. Update documentation if needed
5. Submit PR with clear description

## Architecture

See [docs/architecture.md](docs/architecture.md) for system design overview.
