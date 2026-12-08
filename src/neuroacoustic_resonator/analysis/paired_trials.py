from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.io import wavfile  # type: ignore[import-untyped]

from neuroacoustic_resonator.audio.conversation import (
    VoiceConversationConfig,
    render_voice_conversation,
)

SyntheticKind = Literal["tone", "pulse", "chirp", "noise", "silence"]
TrialSplit = Literal["train", "validation", "test"]


@dataclass(frozen=True)
class SyntheticStimulusSpec:
    label: str
    kind: SyntheticKind
    frequency_hz: float = 220.0
    end_frequency_hz: float = 660.0
    duration_seconds: float = 0.5
    amplitude: float = 0.65
    sample_rate: int = 8_000

    def __post_init__(self) -> None:
        if not self.label:
            msg = "label must not be empty"
            raise ValueError(msg)
        if self.frequency_hz <= 0.0:
            msg = "frequency_hz must be positive"
            raise ValueError(msg)
        if self.end_frequency_hz <= 0.0:
            msg = "end_frequency_hz must be positive"
            raise ValueError(msg)
        if self.duration_seconds <= 0.0:
            msg = "duration_seconds must be positive"
            raise ValueError(msg)
        if self.amplitude < 0.0:
            msg = "amplitude must be non-negative"
            raise ValueError(msg)
        if self.sample_rate < 1:
            msg = "sample_rate must be positive"
            raise ValueError(msg)


@dataclass(frozen=True)
class CalibrationStimulus:
    label: str
    wav_path: Path
    source_type: str = "wav"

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
    synthetic_stimuli: tuple[SyntheticStimulusSpec, ...]
    output_dir: Path
    seed_roots: tuple[int, ...] = ()
    seed_splits: tuple[CalibrationSeedSplit, ...] = ()
    repeats: int = 1
    sample_rate: int = 8_000
    output_frame_size: int = 256
    input_frame_size: int = 256
    input_hop_size: int = 128
    drive_strength: float = 0.45
    input_assoc_gain: float = 0.0
    input_output_gain: float = 0.0
    response_seconds: float = 0.35
    warmup_steps: int = 16
    gain: float = 0.35
    renderer_plasticity: bool = True

    def __post_init__(self) -> None:
        if not self.synthetic_stimuli:
            msg = "at least one stimulus is required"
            raise ValueError(msg)
        if self.repeats < 1:
            msg = "repeats must be positive"
            raise ValueError(msg)
        if len(set(self.seed_roots)) != len(self.seed_roots):
            msg = "seed_roots must be unique"
            raise ValueError(msg)
        if any(seed < 0 for seed in self.seed_roots):
            msg = "seed_roots must be non-negative"
            raise ValueError(msg)
        split_seeds = [item.seed_root for item in self.seed_splits]
        if len(set(split_seeds)) != len(split_seeds):
            msg = "seed_splits must contain unique seed roots"
            raise ValueError(msg)
        if self.seed_splits and set(split_seeds) != set(self.seed_roots):
            msg = "seed_splits must assign every configured seed root exactly once"
            raise ValueError(msg)
        labels = [stimulus.label for stimulus in self.synthetic_stimuli]
        if len(set(labels)) != len(labels):
            msg = "stimulus labels must be unique"
            raise ValueError(msg)
        if self.sample_rate < 1:
            msg = "sample_rate must be positive"
            raise ValueError(msg)
        if self.output_frame_size < 1:
            msg = "output_frame_size must be positive"
            raise ValueError(msg)
        if self.input_frame_size < 1:
            msg = "input_frame_size must be positive"
            raise ValueError(msg)
        if self.input_hop_size < 1:
            msg = "input_hop_size must be positive"
            raise ValueError(msg)
        if self.drive_strength < 0.0:
            msg = "drive_strength must be non-negative"
            raise ValueError(msg)
        if self.input_assoc_gain < 0.0:
            msg = "input_assoc_gain must be non-negative"
            raise ValueError(msg)
        if self.input_output_gain < 0.0:
            msg = "input_output_gain must be non-negative"
            raise ValueError(msg)
        if self.response_seconds <= 0.0:
            msg = "response_seconds must be positive"
            raise ValueError(msg)
        if self.warmup_steps < 0:
            msg = "warmup_steps must be non-negative"
            raise ValueError(msg)
        if self.gain < 0.0:
            msg = "gain must be non-negative"
            raise ValueError(msg)


def run_calibration_trial(
    config: PatternCalibrationConfig,
    trial: CalibrationTrial,
    *,
    initial_checkpoint: Path | None = None,
    expected_checkpoint_fingerprint: str | None = None,
) -> dict[str, Any]:
    output_wav = config.output_dir / f"{trial.trial_id}-response.wav"
    output_summary = config.output_dir / f"{trial.trial_id}-summary.json"
    protocol_jsonl = config.output_dir / f"{trial.trial_id}-protocol.jsonl"
    trial_summary = render_voice_conversation(
        VoiceConversationConfig(
            config_path=config.config_path,
            input_wavs=(trial.stimulus.wav_path,),
            output_wav=output_wav,
            output_summary=output_summary,
            protocol_output=protocol_jsonl,
            field_seed=None if initial_checkpoint is not None else trial.field_seed,
            initial_checkpoint=initial_checkpoint,
            sample_rate=config.sample_rate,
            output_frame_size=config.output_frame_size,
            input_frame_size=config.input_frame_size,
            input_hop_size=config.input_hop_size,
            drive_strength=config.drive_strength,
            input_assoc_gain=config.input_assoc_gain,
            input_output_gain=config.input_output_gain,
            response_seconds=config.response_seconds,
            pause_seconds=0.0,
            warmup_steps=0 if initial_checkpoint is not None else config.warmup_steps,
            gain=config.gain,
            include_input_audio=False,
            use_response_policy=False,
            output_plasticity_rate=(
                VoiceConversationConfig.output_plasticity_rate
                if config.renderer_plasticity
                else 0.0
            ),
            output_frequency_plasticity_rate=(
                VoiceConversationConfig.output_frequency_plasticity_rate
                if config.renderer_plasticity
                else 0.0
            ),
        )
    )
    actual_fingerprint = trial_summary["parameters"]["initial_checkpoint_fingerprint"]
    if actual_fingerprint != expected_checkpoint_fingerprint:
        msg = "calibration branch checkpoint fingerprint mismatch"
        raise ValueError(msg)
    metadata = {
        **calibration_manifest_entry(trial, config),
        "protocol_version": trial_summary["utterances"][0]["protocol_version"],
        "protocol_frames": trial_summary["protocol_frames"],
        "segments": trial_protocol_segments(trial_summary),
        "response_wav": trial_summary["output_wav"],
        "summary_json": str(output_summary),
        "initial_checkpoint": (
            None if initial_checkpoint is None else str(initial_checkpoint)
        ),
        "checkpoint_fingerprint": actual_fingerprint,
    }
    metadata_json = trial_metadata_path(config, trial)
    write_trial_metadata(metadata_json, metadata)
    trial_summary["trial_metadata_json"] = str(metadata_json)
    return trial_summary


def trial_protocol_segments(trial_summary: dict[str, Any]) -> dict[str, Any]:
    utterance = trial_summary["utterances"][0]
    input_end = int(utterance["input_end_protocol_sequence"])
    input_count = int(utterance["input_protocol_frames"])
    response_end = int(utterance["response_end_protocol_sequence"])
    response_count = int(utterance["response_protocol_frames"])
    return {
        "input": {
            "sequence_start": input_end - input_count + 1,
            "sequence_end": input_end,
            "frames": input_count,
        },
        "response": {
            "sequence_start": response_end - response_count + 1,
            "sequence_end": response_end,
            "frames": response_count,
        },
    }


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


def materialize_synthetic_stimuli(
    config: PatternCalibrationConfig,
) -> list[CalibrationStimulus]:
    generated_dir = config.output_dir / "generated_inputs"
    generated_dir.mkdir(parents=True, exist_ok=True)
    stimuli: list[CalibrationStimulus] = []
    for spec in config.synthetic_stimuli:
        path = generated_dir / f"{safe_name(spec.label)}.wav"
        write_synthetic_stimulus(path, spec)
        stimuli.append(CalibrationStimulus(spec.label, path, source_type=spec.kind))
    return stimuli


def write_synthetic_stimulus(path: Path, spec: SyntheticStimulusSpec) -> Path:
    audio = synthetic_stimulus_audio(spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, spec.sample_rate, audio.astype(np.float32))
    return path


def synthetic_stimulus_audio(spec: SyntheticStimulusSpec) -> np.ndarray:
    sample_count = max(1, round(spec.duration_seconds * spec.sample_rate))
    time = np.arange(sample_count, dtype=np.float64) / spec.sample_rate
    envelope = raised_cosine_envelope(sample_count)
    if spec.kind == "tone":
        audio = np.sin(2.0 * np.pi * spec.frequency_hz * time)
    elif spec.kind == "pulse":
        carrier = np.sin(2.0 * np.pi * spec.frequency_hz * time)
        gate = (np.sin(2.0 * np.pi * 7.0 * time) > 0.35).astype(np.float64)
        audio = carrier * gate
    elif spec.kind == "chirp":
        sweep = np.linspace(spec.frequency_hz, spec.end_frequency_hz, sample_count)
        phase = 2.0 * np.pi * np.cumsum(sweep) / spec.sample_rate
        audio = np.sin(phase)
    elif spec.kind == "noise":
        rng = np.random.default_rng(seed=stable_seed(spec.label))
        audio = rng.normal(0.0, 1.0, sample_count)
    elif spec.kind == "silence":
        audio = np.zeros(sample_count, dtype=np.float64)
    else:
        msg = f"unsupported synthetic stimulus kind: {spec.kind}"
        raise ValueError(msg)
    return np.clip(spec.amplitude * envelope * audio, -1.0, 1.0)


def raised_cosine_envelope(sample_count: int) -> np.ndarray:
    if sample_count < 4:
        return np.ones(sample_count, dtype=np.float64)
    edge = max(1, sample_count // 20)
    envelope = np.ones(sample_count, dtype=np.float64)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, edge))
    envelope[:edge] = ramp
    envelope[-edge:] = ramp[::-1]
    return envelope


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


def stable_seed(value: str) -> int:
    return sum((index + 1) * ord(char) for index, char in enumerate(value)) % (2**32)


def safe_name(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_" else "-" for char in value)
    return cleaned.strip("-") or "stimulus"
