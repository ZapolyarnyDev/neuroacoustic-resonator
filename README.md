# 🎛️ Neuroacoustic Resonator

English · [Русский](README.ru.md)

An experiment with a two-dimensional grid of coupled phase oscillators. The
goal is to find out whether sound applied at one edge can leave a stable,
recognizable pattern at the other edge and produce a distinguishable audio
response without a preset vocabulary or pretrained weights.

## ⚙️ How it works

The audio input shifts the phases of oscillators in the input region. The
oscillators influence their neighbors as the grid evolves. Sound Protocol
records measurements from the grid, and a synthesizer turns measurements
from the output region into sound.

## 🧪 Experimental result

In the paired test on a 32 × 32 grid at [471e6f7](https://github.com/ZapolyarnyDev/neuroacoustic-resonator/commit/471e6f76af7c675afdc8b4bd7937de21d3712648), four synthetic sounds were distinguishable
at the input. The output measurements matched the corresponding silence control
in all 24 comparisons. The earlier pilot scored 0.542 balanced accuracy
(chance: 0.25) while the audio directly drove the middle region. Whether the
field can learn stable acoustic patterns remains open.
[Paired test](https://github.com/ZapolyarnyDev/neuroacoustic-resonator/blob/471e6f76af7c675afdc8b4bd7937de21d3712648/experiments/reports/2026-11-06-9748330.md) ·
[Earlier pilot](https://github.com/ZapolyarnyDev/neuroacoustic-resonator/blob/471e6f76af7c675afdc8b4bd7937de21d3712648/experiments/reports/2026-11-06-8e0a8d9.md)

## ▶️ Run locally

Requires Python 3.13, [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/).
Run these commands from the repository root.

```sh
just sync
just preview
uv run neuroacoustic generate-stimuli --output outputs/stimuli/dev
just causal-run
```

The preview shows the grid state. The paired test applies sound only to the
input edge and compares the output with silence from the same starting state.
