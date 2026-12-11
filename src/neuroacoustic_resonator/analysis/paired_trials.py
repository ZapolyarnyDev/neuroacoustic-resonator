from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from neuroacoustic_resonator.audio.conversation import (
    VoiceConversationConfig,
    render_voice_conversation,
)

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
    seed_roots: tuple[int, ...] = ()
    seed_splits: tuple[CalibrationSeedSplit, ...] = ()
    repeats: int = 1
    sample_rate: int = 8_000
    output_frame_size: int = 256
    input_frame_size: int = 256
    input_hop_size: int = 128
    drive_strength: float = 0.45
    response_seconds: float = 0.35
    warmup_steps: int = 16
    gain: float = 0.35

    def __post_init__(self) -> None:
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
            response_seconds=config.response_seconds,
            pause_seconds=0.0,
            warmup_steps=0 if initial_checkpoint is not None else config.warmup_steps,
            gain=config.gain,
            include_input_audio=False,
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
