from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from neuroacoustic_resonator.analysis.paired_trials import (
    CalibrationSeedSplit,
    SyntheticKind,
)


class CorpusStimulusConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1)
    kind: SyntheticKind
    frequency_hz: float = Field(default=220.0, gt=0.0)
    end_frequency_hz: float = Field(default=660.0, gt=0.0)
    duration_seconds: float = Field(default=0.5, gt=0.0)
    amplitude: float = Field(default=0.65, ge=0.0)


class CorpusSplitsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train: tuple[int, ...] = Field(min_length=1)
    validation: tuple[int, ...] = Field(min_length=1)
    test: tuple[int, ...] = Field(min_length=1)

    def assignments(self) -> tuple[CalibrationSeedSplit, ...]:
        return (
            *(CalibrationSeedSplit(seed, "train") for seed in self.train),
            *(CalibrationSeedSplit(seed, "validation") for seed in self.validation),
            *(CalibrationSeedSplit(seed, "test") for seed in self.test),
        )
