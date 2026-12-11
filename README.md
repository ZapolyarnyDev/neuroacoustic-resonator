# 🎛️ Neuroacoustic Resonator

English · [Русский](README.ru.md) · [العربية](README.ar.md) · [עברית](README.he.md)

Can a grid of coupled oscillators learn to recognize new examples of sounds
it has heard before? Sound goes in at one edge. We look for a recognizable
pattern at the other edge after a pause.

## ⚙️ How it works

Sound shifts the phase of oscillators along the input edge. The oscillators
affect their neighbors. At the output, the synthesizer uses their average
frequency and how closely their phases line up to generate a tone.

## 🧪 Experimental result

On a 32 × 32 grid at [471e6f7](https://github.com/ZapolyarnyDev/neuroacoustic-resonator/commit/471e6f76af7c675afdc8b4bd7937de21d3712648), four synthetic sounds were distinguishable
at the input. In all 24 comparisons, the output measurements matched the
runs with silence. An earlier pilot reached 0.542 balanced accuracy (0.25 by
chance) when sound drove the middle of the grid directly.

[Paired test](experiments/reports/2026-11-06-9748330.md) · [Earlier pilot](experiments/reports/2026-11-06-8e0a8d9.md)

## ▶️ Run locally

Requires Python 3.13, [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/).
Run these commands from the repository root.

```sh
just sync
just preview
uv run neuroacoustic generate-stimuli --output outputs/stimuli/dev
just causal-run
```

Once you've generated the WAV files, run `just causal-run`
[Use another stimulus set](experiments/README.md).
