from __future__ import annotations

from dataclasses import replace

import numpy as np

from neuroacoustic_resonator.audio.output import ProtocolReferenceRenderer
from neuroacoustic_resonator.protocol import (
    ActivePattern,
    FieldSnapshot,
    PatternSnapshot,
    PatternTransition,
    RegionSnapshot,
    SoundProtocolFrame,
    read_protocol_jsonl,
    write_protocol_jsonl,
)


def _region(name: str) -> RegionSnapshot:
    return RegionSnapshot(
        name=name,  # type: ignore[arg-type]
        phase_coherence=0.65,
        mean_local_synchrony=0.6,
        mean_metabolite=0.8,
        min_metabolite=0.5,
        mean_trace=0.3,
        max_trace=0.7,
        mean_frequency=1.0,
        frequency_spread=0.2,
        mean_coupling=0.25,
        coupling_spread=0.05,
    )


def _pattern(**changes: float) -> PatternSnapshot:
    values = {
        "phase_order_1": 0.65,
        "phase_order_2": 0.3,
        "phase_order_3": 0.2,
        "trace_mean": 0.3,
        "trace_contrast": 0.2,
        "metabolite_stress": 0.2,
        "metabolite_contrast": 0.15,
        "trace_phase_lock": 0.4,
        "metabolite_phase_lock": 0.35,
        "frequency_mean": 1.0,
        "frequency_spread": 0.2,
    }
    values.update(changes)
    return PatternSnapshot(**values)


def _frame(
    *,
    sequence: int = 0,
    pattern: PatternSnapshot | None = None,
    active_pattern: ActivePattern | None = None,
    transition: PatternTransition | None = None,
) -> SoundProtocolFrame:
    return SoundProtocolFrame(
        sequence=sequence,
        step=sequence,
        time_seconds=sequence * 0.05,
        field=FieldSnapshot(
            global_synchrony=0.5,
            mean_local_synchrony=0.55,
            mean_metabolite=0.75,
            min_metabolite=0.45,
            mean_trace=0.25,
            max_trace=0.7,
        ),
        input_region=_region("input"),
        assoc_region=_region("assoc"),
        output_region=_region("output"),
        pattern=pattern or _pattern(),
        active_pattern=active_pattern,
        transition=transition,
    )


def test_replay_preserves_old_labels_without_using_them_for_audio(tmp_path) -> None:
    plain = _frame()
    legacy = replace(
        plain,
        input_region=replace(plain.input_region, mean_frequency=2.0),
        active_pattern=ActivePattern("coherent", 0.8, 0.5, 0.1, False, 1),
        transition=PatternTransition("started", None, "coherent"),
    )
    recording = write_protocol_jsonl(tmp_path / "legacy.jsonl", [legacy])
    replay = read_protocol_jsonl(recording)[0]
    assert replay.active_pattern == legacy.active_pattern
    assert replay.transition == legacy.transition

    renderer = ProtocolReferenceRenderer(sample_rate=8_000, frame_size=128)
    expected = np.concatenate([renderer.render_frame(plain) for _ in range(2)])
    renderer.reset()
    actual = np.concatenate([renderer.render_frame(replay) for _ in range(2)])
    np.testing.assert_array_equal(actual, expected)
    assert np.any(actual != 0.0)


def test_audio_amplitude_tracks_output_coherence() -> None:
    frame = _frame()
    silent = replace(
        frame, output_region=replace(frame.output_region, phase_coherence=0.0)
    )
    renderer = ProtocolReferenceRenderer(sample_rate=8_000, frame_size=128)
    assert np.any(renderer.render_frame(frame) != 0.0)
    assert not np.any(renderer.render_frame(silent))
