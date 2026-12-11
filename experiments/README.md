# Experiments

```sh
uv run neuroacoustic generate-stimuli --output outputs/stimuli/dev
just causal-run
```

Generate each stimulus set in an empty directory. To use a different set, run
`just causal-run path/to/manifest.json`.

Results are saved in `experiments/controlled_equilibration/dev/`.
Published reports are in [reports/](reports/).
