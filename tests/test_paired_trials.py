import numpy as np

from neuroacoustic_resonator.analysis.paired_trials import (
    SyntheticStimulusSpec,
    synthetic_stimulus_audio,
)


def test_synthetic_stimulus_audio_generates_bounded_signal() -> None:
    audio = synthetic_stimulus_audio(
        SyntheticStimulusSpec(
            label="chirp",
            kind="chirp",
            duration_seconds=0.1,
            sample_rate=1_000,
        )
    )

    assert audio.shape == (100,)
    assert np.max(np.abs(audio)) <= 1.0
