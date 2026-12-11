from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from neuroacoustic_resonator.audio.conversation import (
    ConversationProtocolStream,
    render_field_response,
    validate_checkpoint_field_config,
)
from neuroacoustic_resonator.audio.input import (
    MultibandInputDrive,
    extract_channel_audio_features,
)
from neuroacoustic_resonator.audio.io import write_wav
from neuroacoustic_resonator.audio.output import ProtocolReferenceRenderer
from neuroacoustic_resonator.audio.timing import steps_covering
from neuroacoustic_resonator.configuration import SimulationConfig
from neuroacoustic_resonator.core.field import FloatArray
from neuroacoustic_resonator.core.regions import RegionMasks
from neuroacoustic_resonator.core.simulation import SimulationFrame
from neuroacoustic_resonator.encoding import ProtocolEncoder
from neuroacoustic_resonator.io.persistence import (
    checkpoint_fingerprint,
    load_simulation_checkpoint,
)
from neuroacoustic_resonator.protocol import PROTOCOL_VERSION, write_protocol_jsonl

TrialSplit = Literal["train", "validation", "test"]


@dataclass(frozen=True)
class CalibrationStimulus:
    label: str
    wav_path: Path
    source_type: str
    stimulus_id: str
    sha256: str

    def __post_init__(self) -> None:
        if not self.label:
            msg = "label must not be empty"
            raise ValueError(msg)


@dataclass(frozen=True)
class CalibrationSeedSplit:
    seed_root: int
    split: TrialSplit

    def __post_init__(self) -> None:
        if self.seed_root < 0:
            msg = "seed_root must be non-negative"
            raise ValueError(msg)


@dataclass(frozen=True)
class CalibrationTrial:
    trial_id: str
    stimulus: CalibrationStimulus
    seed_root: int
    field_seed: int
    repeat_index: int
    split: TrialSplit | None = None


@dataclass(frozen=True)
class PatternCalibrationConfig:
    config_path: Path
    output_dir: Path
    sample_rate: int = 8_000
    output_frame_size: int = 256
    input_frame_size: int = 256
    input_hop_size: int = 128
    input_band_splits_hz: tuple[float, ...] = (250.0, 400.0, 650.0, 1_000.0)
    drive_strength: float = 0.45
    response_seconds: float = 0.35
    gain: float = 0.35

    def __post_init__(self) -> None:
        if self.sample_rate < 1:
            msg = "sample_rate must be positive"
            raise ValueError(msg)
        if self.output_frame_size < 1:
            msg = "output_frame_size must be positive"
            raise ValueError(msg)
        if self.input_frame_size < 2:
            msg = "input_frame_size must exceed one sample"
            raise ValueError(msg)
        if not 1 <= self.input_hop_size <= self.input_frame_size:
            msg = "input_hop_size must be positive and no larger than input_frame_size"
            raise ValueError(msg)
        if self.drive_strength < 0.0:
            msg = "drive_strength must be non-negative"
            raise ValueError(msg)
        if self.response_seconds <= 0.0:
            msg = "response_seconds must be positive"
            raise ValueError(msg)
        if self.gain < 0.0:
            msg = "gain must be non-negative"
            raise ValueError(msg)


def run_calibration_trial(
    config: PatternCalibrationConfig,
    trial: CalibrationTrial,
    *,
    initial_checkpoint: Path,
    expected_checkpoint_fingerprint: str,
    cut_x: int | None = None,
) -> dict[str, Any]:
    actual_fingerprint = checkpoint_fingerprint(initial_checkpoint)
    if actual_fingerprint != expected_checkpoint_fingerprint:
        msg = "calibration branch checkpoint fingerprint mismatch"
        raise ValueError(msg)
    simulation = load_simulation_checkpoint(initial_checkpoint)
    sim_config = SimulationConfig.from_file(config.config_path)
    validate_checkpoint_field_config(simulation, sim_config)
    simulation.field.topology = replace(simulation.field.topology, cut_x=cut_x)

    regions = RegionMasks.from_size(simulation.field.config.size)
    dt = simulation.field.config.dt
    features = extract_channel_audio_features(
        trial.stimulus.wav_path,
        frame_size=config.input_frame_size,
        hop_size=config.input_hop_size,
        band_splits_hz=config.input_band_splits_hz,
    )
    drive = MultibandInputDrive(
        features, regions, dt=dt, strength=config.drive_strength
    )
    stream = ConversationProtocolStream(
        ProtocolEncoder(dt=dt, config=sim_config.protocol.to_encoder_config())
    )
    phases: list[FloatArray] = [simulation.field.state.phase[regions.output]]

    def observe_phase(frame: SimulationFrame) -> None:
        phases.append(frame.state.phase[regions.output])

    input_steps = len(drive.band_energy)
    for step in range(input_steps):
        impulse = drive.apply(simulation.field, step)
        frame = simulation.step_with_input(impulse)
        observe_phase(frame)
        stream.observe(frame, regions)
    input_frames = len(stream.frames)
    response_steps = steps_covering(config.response_seconds, dt)
    renderer = ProtocolReferenceRenderer(
        sample_rate=config.sample_rate,
        frame_size=config.output_frame_size,
        gain=config.gain,
    )
    audio, response_frames = render_field_response(
        simulation,
        stream,
        regions,
        renderer,
        response_steps=response_steps,
        observe_phase=observe_phase,
    )

    entry = calibration_manifest_entry(trial, config)
    output_wav = config.output_dir / f"{trial.trial_id}-response.wav"
    phase_path = config.output_dir / f"{trial.trial_id}-phases.npz"
    write_wav(output_wav, audio, sample_rate=config.sample_rate)
    write_protocol_jsonl(entry["protocol_jsonl"], stream.frames)
    np.savez_compressed(
        phase_path,
        time_seconds=np.arange(len(phases)) * dt,
        phase_radians=np.asarray(phases),
        output_cells=np.argwhere(regions.output),
        input_band_phase_impulse=drive.band_energy * config.drive_strength * dt,
        input_band_edges_hz=np.asarray(
            (0.0, *config.input_band_splits_hz, features.sample_rate / 2.0)
        ),
        input_duration_seconds=features.duration_seconds,
    )
    metadata = {
        **entry,
        "protocol_version": PROTOCOL_VERSION,
        "protocol_frames": len(stream.frames),
        "segments": {
            "input": protocol_segment(0, input_frames),
            "response": protocol_segment(input_frames, response_frames),
        },
        "response_wav": str(output_wav),
        "output_phases_npz": str(phase_path),
        "input_duration_seconds": features.duration_seconds,
        "input_steps": input_steps,
        "response_steps": response_steps,
        "dt": dt,
        "cut_x": cut_x,
        "initial_checkpoint": str(initial_checkpoint),
        "checkpoint_fingerprint": actual_fingerprint,
    }
    write_trial_metadata(Path(entry["metadata_json"]), metadata)
    return metadata


def protocol_segment(start: int, count: int) -> dict[str, int]:
    return {"sequence_start": start, "sequence_end": start + count - 1, "frames": count}


def derive_trial_seed(seed_root: int, repeat_index: int) -> int:
    if seed_root < 0:
        msg = "seed_root must be non-negative"
        raise ValueError(msg)
    if repeat_index < 1:
        msg = "repeat_index must be positive"
        raise ValueError(msg)
    digest = hashlib.blake2s(
        f"{seed_root}:{repeat_index}".encode(),
        digest_size=4,
    ).digest()
    return int.from_bytes(digest, "big")


def calibration_manifest_entry(
    trial: CalibrationTrial,
    config: PatternCalibrationConfig,
) -> dict[str, Any]:
    return {
        "trial_id": trial.trial_id,
        "stimulus_label": trial.stimulus.label,
        "source_type": trial.stimulus.source_type,
        "stimulus_id": trial.stimulus.stimulus_id,
        "input_sha256": trial.stimulus.sha256,
        "input_wav": str(trial.stimulus.wav_path),
        "seed_root": trial.seed_root,
        "field_seed": trial.field_seed,
        "repeat_index": trial.repeat_index,
        "split": trial.split,
        "protocol_jsonl": str(config.output_dir / f"{trial.trial_id}-protocol.jsonl"),
        "metadata_json": str(trial_metadata_path(config, trial)),
    }


def trial_metadata_path(
    config: PatternCalibrationConfig,
    trial: CalibrationTrial,
) -> Path:
    return config.output_dir / f"{trial.trial_id}-metadata.json"


def write_calibration_manifest(
    path: str | Path,
    manifest: list[dict[str, Any]],
) -> Path:
    if not manifest:
        msg = "calibration manifest must not be empty"
        raise ValueError(msg)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output


def write_trial_metadata(path: str | Path, metadata: dict[str, Any]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return output
