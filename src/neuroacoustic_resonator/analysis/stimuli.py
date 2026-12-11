from __future__ import annotations

import argparse
import wave
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from neuroacoustic_resonator.analysis.paired_trials import TrialSplit
from neuroacoustic_resonator.analysis.provenance import file_sha256
from neuroacoustic_resonator.audio.io import AudioArray, write_wav

SoundClass = Literal["tone", "chirp", "pulse", "noise"]
StimulusKind = Literal["tone", "chirp", "pulse", "noise", "silence"]
SOUND_CLASSES: tuple[SoundClass, ...] = ("tone", "chirp", "pulse", "noise")
SPLITS: tuple[TrialSplit, ...] = ("train", "validation", "test")
PositiveCount = Annotated[int, Field(gt=0)]


class GeneratorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int = Field(ge=0)
    sample_rate: int = Field(gt=1800)
    duration_seconds: float = Field(ge=0.1)
    examples_per_class: dict[TrialSplit, PositiveCount]

    @model_validator(mode="after")
    def require_all_splits(self) -> Self:
        if set(self.examples_per_class) != set(SPLITS):
            msg = "examples_per_class must assign train, validation, and test"
            raise ValueError(msg)
        return self


class StimulusRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    kind: StimulusKind
    split: TrialSplit | None
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    parameters: dict[str, int | float]

    @model_validator(mode="after")
    def validate_split(self) -> Self:
        if (self.kind == "silence") != (self.split is None):
            msg = "only silence may omit the split"
            raise ValueError(msg)
        return self


class StimulusManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    seed: int = Field(ge=0)
    sample_rate: PositiveCount
    samples: PositiveCount
    stimuli: list[StimulusRecord] = Field(min_length=2)

    @model_validator(mode="after")
    def validate_stimuli(self) -> Self:
        if sum(entry.kind == "silence" for entry in self.stimuli) != 1:
            msg = "stimulus manifest requires exactly one silence file"
            raise ValueError(msg)
        ids = {entry.id for entry in self.stimuli}
        hashes = {entry.sha256 for entry in self.stimuli}
        if len(ids) != len(self.stimuli) or len(hashes) != len(self.stimuli):
            msg = "stimulus manifest contains duplicate IDs or WAV files"
            raise ValueError(msg)
        return self


def generate_stimuli(config: GeneratorConfig, output: Path) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        msg = f"stimulus output directory must be empty: {output}"
        raise ValueError(msg)

    samples = round(config.duration_seconds * config.sample_rate)
    entries: list[StimulusRecord] = []
    rng = np.random.default_rng(config.seed)
    for split in SPLITS:
        for index in range(1, config.examples_per_class[split] + 1):
            for kind in SOUND_CLASSES:
                seed = int(rng.integers(0, 2**32))
                parameters = draw_parameters(kind, seed)
                audio = synthetic_audio(kind, parameters, samples, config.sample_rate)
                stimulus_id = f"{split}-{kind}-{index:02d}"
                wav = write_wav(
                    output / f"{stimulus_id}.wav", audio, sample_rate=config.sample_rate
                )
                entries.append(
                    StimulusRecord(
                        id=stimulus_id,
                        kind=kind,
                        split=split,
                        sha256=file_sha256(wav),
                        parameters=parameters,
                    )
                )

    silence = write_wav(
        output / "silence.wav", np.zeros(samples), sample_rate=config.sample_rate
    )
    entries.append(
        StimulusRecord(
            id="silence",
            kind="silence",
            split=None,
            sha256=file_sha256(silence),
            parameters={},
        )
    )
    manifest = StimulusManifest(
        seed=config.seed,
        sample_rate=config.sample_rate,
        samples=samples,
        stimuli=entries,
    )
    path = output / "manifest.json"
    path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def draw_parameters(kind: SoundClass, seed: int) -> dict[str, int | float]:
    rng = np.random.default_rng(seed)
    parameters: dict[str, int | float] = {"seed": seed, "rms": 0.12}
    if kind != "noise":
        parameters["frequency_hz"] = float(rng.uniform(180.0, 360.0))
    if kind == "chirp":
        parameters["end_frequency_hz"] = float(rng.uniform(540.0, 900.0))
    if kind == "pulse":
        parameters["pulse_rate_hz"] = 7.0
    return parameters


def synthetic_audio(
    kind: SoundClass, parameters: dict[str, int | float], samples: int, sample_rate: int
) -> AudioArray:
    time = np.arange(samples, dtype=np.float64) / sample_rate
    if kind == "noise":
        audio = np.random.default_rng(int(parameters["seed"])).normal(0.0, 1.0, samples)
    elif kind == "chirp":
        sweep = np.linspace(
            parameters["frequency_hz"], parameters["end_frequency_hz"], samples
        )
        audio = np.sin(2.0 * np.pi * np.cumsum(sweep) / sample_rate)
    else:
        audio = np.sin(2.0 * np.pi * parameters["frequency_hz"] * time)
        if kind == "pulse":
            audio *= np.sin(2.0 * np.pi * parameters["pulse_rate_hz"] * time) > 0.35

    edge = samples // 20
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, edge))
    audio[:edge] *= ramp
    audio[-edge:] *= ramp[::-1]
    audio *= parameters["rms"] / np.sqrt(np.mean(np.square(audio)))
    if np.max(np.abs(audio)) > 1.0:
        msg = "generated stimulus exceeds the PCM range"
        raise ValueError(msg)
    return audio


def read_stimulus_manifest(path: Path, *, sample_rate: int) -> StimulusManifest:
    manifest = StimulusManifest.model_validate_json(path.read_bytes())
    if manifest.sample_rate != sample_rate:
        msg = "stimulus sample rate does not match the experiment config"
        raise ValueError(msg)
    for entry in manifest.stimuli:
        wav = path.parent / f"{entry.id}.wav"
        if file_sha256(wav) != entry.sha256:
            msg = f"stimulus WAV hash mismatch: {wav}"
            raise ValueError(msg)
        with wave.open(str(wav), "rb") as stream:
            if (
                stream.getframerate() != sample_rate
                or stream.getnchannels() != 1
                or stream.getsampwidth() != 2
                or stream.getnframes() != manifest.samples
            ):
                msg = f"stimulus WAV format or length mismatch: {wav}"
                raise ValueError(msg)
            audio = stream.readframes(manifest.samples)
            if len(audio) != 2 * manifest.samples or (not any(audio)) != (
                entry.kind == "silence"
            ):
                msg = f"stimulus WAV data and silence label disagree: {wav}"
                raise ValueError(msg)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a reproducible WAV stimulus set."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/stimuli-dev.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    config = GeneratorConfig.model_validate(
        yaml.safe_load(args.config.read_text(encoding="utf-8"))
    )
    print(generate_stimuli(config, args.output))
    return 0
