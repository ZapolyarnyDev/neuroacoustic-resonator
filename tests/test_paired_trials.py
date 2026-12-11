from pathlib import Path

import numpy as np
import pytest
import yaml

from neuroacoustic_resonator.analysis.controlled_equilibration import (
    ControlledEquilibrationCorpusConfig,
    assign_stimuli,
)
from neuroacoustic_resonator.analysis.stimuli import (
    SOUND_CLASSES,
    GeneratorConfig,
    draw_parameters,
    generate_stimuli,
    read_stimulus_manifest,
    synthetic_audio,
)

CONFIG = Path("configs/stimuli-dev.yaml")
CORPUS = Path("configs/controlled_equilibration.yaml")


def test_synthetic_stimulus_audio_generates_bounded_signal() -> None:
    audio = synthetic_audio("chirp", draw_parameters("chirp", 7), 800, 8_000)

    assert audio.shape == (800,)
    assert np.max(np.abs(audio)) <= 1.0


def test_stimulus_sets_are_reproducible_and_assign_unique_clips(tmp_path: Path) -> None:
    config = GeneratorConfig.model_validate(yaml.safe_load(CONFIG.read_text("utf-8")))
    first = generate_stimuli(config, tmp_path / "first")
    second = generate_stimuli(config, tmp_path / "second")
    assert first.read_bytes() == second.read_bytes()
    corpus = ControlledEquilibrationCorpusConfig.from_file(CORPUS)
    by_root = assign_stimuli(corpus, second)
    assert set(by_root) == set(corpus.seed_roots)
    assert all(
        tuple(item.label for item in group) == ("silence", *SOUND_CLASSES)
        for group in by_root.values()
    )
    assert len({item.sha256 for group in by_root.values() for item in group[1:]}) == 128


def test_manifest_rejects_modified_wav(tmp_path: Path) -> None:
    config = GeneratorConfig(
        seed=7,
        sample_rate=8_000,
        duration_seconds=0.1,
        examples_per_class={"train": 1, "validation": 1, "test": 1},
    )
    manifest = generate_stimuli(config, tmp_path)
    (tmp_path / "train-tone-01.wav").write_bytes(b"modified")
    with pytest.raises(ValueError, match="hash mismatch"):
        read_stimulus_manifest(manifest, sample_rate=8_000)
