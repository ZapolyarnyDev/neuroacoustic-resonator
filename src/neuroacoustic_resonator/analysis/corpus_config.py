from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from neuroacoustic_resonator.analysis.paired_trials import CalibrationSeedSplit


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
