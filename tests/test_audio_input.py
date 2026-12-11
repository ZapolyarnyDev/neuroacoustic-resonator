from __future__ import annotations

import numpy as np
import pytest
from scipy.io import wavfile  # type: ignore[import-untyped]

from neuroacoustic_resonator import FieldConfig, OscillatorField, RegionMasks
from neuroacoustic_resonator.audio.input import (
    WavInputDrive,
    extract_audio_input_features,
    extract_channel_audio_array_features,
    main,
    write_audio_input_features_csv,
)
from neuroacoustic_resonator.core.field import TAU


def test_extract_audio_input_features_from_wav(tmp_path) -> None:
    wav_path = tmp_path / "voice.wav"
    sample_rate = 8_000
    time = np.arange(sample_rate // 2) / sample_rate
    audio = np.sin(2.0 * np.pi * 440.0 * time) * np.linspace(0.0, 1.0, time.size)
    wavfile.write(wav_path, sample_rate, audio.astype(np.float32))

    features = extract_audio_input_features(
        wav_path,
        frame_size=256,
        hop_size=128,
        drive_strength=0.5,
    )

    assert features.sample_rate == sample_rate
    assert features.frame_count > 1
    assert features.rms.shape == features.drive.shape
    assert np.max(features.drive) <= 0.5
    assert np.max(features.rms) > 0.0
    assert np.max(features.spectral_centroid) > 0.0


def test_channel_features_preserve_relative_stereo_level_and_duration() -> None:
    rate = 8_000
    time = np.arange(800) / rate
    tone = np.sin(2.0 * np.pi * 440.0 * time)
    stereo = np.column_stack((tone, tone * 0.25)).astype(np.float32)
    features = extract_channel_audio_array_features(
        stereo, sample_rate=rate, frame_size=256, hop_size=128, bands=8
    )

    assert features.channel_count == 2
    assert features.duration_seconds == pytest.approx(0.1)
    left = float(np.linalg.norm(features.band_energy[0, 0]))
    right = float(np.linalg.norm(features.band_energy[0, 1]))
    assert right / left == pytest.approx(0.25)
    assert np.allclose(features.energy_at_time(0.1), 0.0)


def test_integer_stereo_mono_reduction_uses_dtype_scale() -> None:
    from neuroacoustic_resonator.audio.input import _to_mono_float

    samples = np.full((16, 2), 8_192, dtype=np.int16)
    assert np.allclose(_to_mono_float(samples), 8_192 / 32_768)


def test_wav_input_drive_applies_features_to_input_region(tmp_path) -> None:
    wav_path = tmp_path / "impulse.wav"
    samples = np.zeros(512, dtype=np.float32)
    samples[128:256] = 1.0
    wavfile.write(wav_path, 8_000, samples)
    features = extract_audio_input_features(
        wav_path,
        frame_size=128,
        hop_size=64,
        drive_strength=0.4,
    )
    field = OscillatorField(FieldConfig(size=6, seed=1))
    regions = RegionMasks.from_size(6)
    drive = WavInputDrive(features, regions)
    before = field.state.phase.copy()

    applied = drive.apply(field, int(np.argmax(features.drive)))

    assert applied > 0.0
    assert np.allclose(
        field.state.phase[regions.input],
        np.mod(before[regions.input] + applied, TAU),
    )
    assert np.allclose(field.state.phase[~regions.input], before[~regions.input])


def test_audio_input_features_value_after_end_is_zero(tmp_path) -> None:
    wav_path = tmp_path / "short.wav"
    wavfile.write(wav_path, 8_000, np.ones(128, dtype=np.float32))
    features = extract_audio_input_features(wav_path, frame_size=64, hop_size=64)

    assert features.value_at_step(features.frame_count + 5) == 0.0
    with pytest.raises(ValueError, match="step"):
        features.value_at_step(-1)


def test_write_audio_input_features_csv(tmp_path) -> None:
    wav_path = tmp_path / "voice.wav"
    output_path = tmp_path / "features.csv"
    wavfile.write(wav_path, 8_000, np.ones(256, dtype=np.float32))
    features = extract_audio_input_features(wav_path, frame_size=128, hop_size=64)

    written = write_audio_input_features_csv(output_path, features)

    text = written.read_text(encoding="utf-8")
    assert text.startswith("step,time_seconds,rms,onset,spectral_centroid,drive")
    assert len(text.splitlines()) == features.frame_count + 1


def test_audio_input_main_writes_csv(tmp_path) -> None:
    wav_path = tmp_path / "voice.wav"
    output_path = tmp_path / "features.csv"
    wavfile.write(wav_path, 8_000, np.ones(256, dtype=np.float32))

    exit_code = main(
        [
            "--input",
            str(wav_path),
            "--output",
            str(output_path),
            "--frame-size",
            "128",
            "--hop-size",
            "64",
        ]
    )

    assert exit_code == 0
    assert output_path.exists()


def test_multiband_drive_keeps_wav_time_and_only_moves_input_cells() -> None:
    from neuroacoustic_resonator.audio.input import (
        MultibandInputDrive,
        extract_channel_audio_array_features,
    )
    from neuroacoustic_resonator.core.field import FieldConfig, OscillatorField
    from neuroacoustic_resonator.core.regions import RegionMasks

    rate = 8_000
    time = np.arange(809) / rate
    dt = 0.02
    regions = RegionMasks.from_size(8)
    peaks = []
    for frequency in (200, 800):
        wave = np.sin(2 * np.pi * frequency * time)
        features = extract_channel_audio_array_features(
            wave,
            sample_rate=rate,
            frame_size=256,
            hop_size=128,
            band_splits_hz=(250, 400, 650, 1000),
        )
        drive = MultibandInputDrive(features, regions, dt=dt, strength=1.0)
        peaks.append(int(np.argmax(drive.band_energy[2])))
        assert len(drive.band_energy) == 6
        np.testing.assert_allclose(
            drive.band_energy[-1] * dt,
            features.band_energy[-1, 0] * (len(time) / rate - 0.1),
            atol=1e-16,
        )
        field = OscillatorField(FieldConfig(size=8, seed=2))
        before = field.state.phase
        drive.apply(field, 2)
        after = field.state.phase
        np.testing.assert_array_equal(before[~regions.input], after[~regions.input])
        assert np.any(before[regions.input] != after[regions.input])
    assert peaks == [0, 3]
