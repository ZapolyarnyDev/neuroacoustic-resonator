set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

[private]
default:
    just --list

[group('environment')]
sync:
    uv sync --locked --dev

[group('environment')]
check:
    uv run ruff check .
    uv run ruff format --check .
    uv run mypy
    uv run pytest

[group('environment')]
fmt:
    uv run ruff check . --fix
    uv run ruff format .

[group('research')]
causal-run manifest="outputs/stimuli/dev/manifest.json":
    uv run neuroacoustic causal --stimuli-manifest "{{manifest}}"

[group('field')]
preview:
    uv run neuroacoustic preview
