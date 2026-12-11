from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from neuroacoustic_resonator.core.topology import BoundaryMode, GridTopology

FloatArray = NDArray[np.float64]

TAU = 2.0 * np.pi

FieldOrder = Literal[1, 2]


@dataclass(frozen=True)
class FieldConfig:
    size: int = 64
    dt: float = 0.02
    base_frequency: float = 1.0
    frequency_spread: float = 0.05
    coupling_strength: float = 0.16
    order: FieldOrder = 1
    damping: float = 0.2
    phase_lag: float = 0.0
    second_harmonic: float = 0.0
    forward_bias: float = 0.0
    min_coupling: float = 0.0
    max_coupling: float = 1.0
    min_frequency: float = 0.2
    max_frequency: float = 3.0
    boundary_x: BoundaryMode = "periodic"
    boundary_y: BoundaryMode = "periodic"
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.size <= 1:
            msg = "size must be greater than 1"
            raise ValueError(msg)
        if self.dt <= 0.0:
            msg = "dt must be positive"
            raise ValueError(msg)
        if self.frequency_spread < 0.0:
            msg = "frequency_spread must be non-negative"
            raise ValueError(msg)
        if self.coupling_strength < 0.0:
            msg = "coupling_strength must be non-negative"
            raise ValueError(msg)
        if self.order not in {1, 2}:
            msg = "order must be 1 or 2"
            raise ValueError(msg)
        if self.damping <= 0.0:
            msg = "damping must be positive"
            raise ValueError(msg)
        if not isfinite(self.phase_lag) or not isfinite(self.second_harmonic):
            msg = "phase_lag and second_harmonic must be finite"
            raise ValueError(msg)
        if not 0.0 <= self.forward_bias < 1.0:
            msg = "forward_bias must be in [0, 1)"
            raise ValueError(msg)
        if self.min_coupling < 0.0:
            msg = "min_coupling must be non-negative"
            raise ValueError(msg)
        if self.max_coupling <= self.min_coupling:
            msg = "max_coupling must be greater than min_coupling"
            raise ValueError(msg)
        if self.min_frequency <= 0.0:
            msg = "min_frequency must be positive"
            raise ValueError(msg)
        if self.max_frequency <= self.min_frequency:
            msg = "max_frequency must be greater than min_frequency"
            raise ValueError(msg)
        if self.boundary_x not in {"open", "periodic"}:
            msg = f"unsupported x boundary: {self.boundary_x!r}"
            raise ValueError(msg)
        if self.boundary_y not in {"open", "periodic"}:
            msg = f"unsupported y boundary: {self.boundary_y!r}"
            raise ValueError(msg)


@dataclass(frozen=True)
class FieldState:
    phase: FloatArray
    frequency: FloatArray
    coupling: FloatArray
    velocity: FloatArray | None = None


@dataclass(frozen=True)
class FieldMetrics:
    step: int
    global_synchrony: float
    mean_local_synchrony: float
    max_local_synchrony: float


class OscillatorField:
    def __init__(self, config: FieldConfig) -> None:
        self.config = config
        self.topology = GridTopology.from_size(
            config.size,
            boundary_x=config.boundary_x,
            boundary_y=config.boundary_y,
        )
        rng = np.random.default_rng(config.seed)
        shape = (config.size, config.size)

        self._phase = rng.uniform(0.0, TAU, size=shape).astype(np.float64)
        self._frequency = np.clip(
            rng.normal(config.base_frequency, config.frequency_spread, size=shape),
            config.min_frequency,
            config.max_frequency,
        )
        self._coupling = np.full(shape, config.coupling_strength, dtype=np.float64)
        self._velocity = self._frequency.copy() if config.order == 2 else None

    @classmethod
    def from_state(cls, config: FieldConfig, state: FieldState) -> OscillatorField:
        expected_shape = (config.size, config.size)
        for name, value in (
            ("phase", state.phase),
            ("frequency", state.frequency),
            ("coupling", state.coupling),
            ("velocity", state.frequency if state.velocity is None else state.velocity),
        ):
            if value.shape != expected_shape:
                msg = f"{name} shape must be {expected_shape}"
                raise ValueError(msg)

        field = cls.__new__(cls)
        field.config = config
        field.topology = GridTopology.from_size(
            config.size,
            boundary_x=config.boundary_x,
            boundary_y=config.boundary_y,
        )
        field._phase = np.mod(state.phase, TAU).astype(np.float64, copy=True)
        field._frequency = state.frequency.astype(np.float64, copy=True)
        field._coupling = state.coupling.astype(np.float64, copy=True)
        if config.order == 2:
            source = state.frequency if state.velocity is None else state.velocity
            field._velocity = source.astype(np.float64, copy=True)
        else:
            field._velocity = None
        return field

    @property
    def state(self) -> FieldState:
        return FieldState(
            phase=self._phase.copy(),
            frequency=self._frequency.copy(),
            coupling=self._coupling.copy(),
            velocity=None if self._velocity is None else self._velocity.copy(),
        )

    def apply_phase_impulse(self, mask: NDArray[np.bool_], amount: float) -> None:
        if mask.shape != self._phase.shape:
            msg = f"mask shape must be {self._phase.shape}"
            raise ValueError(msg)
        if mask.dtype != np.bool_:
            msg = "mask must be boolean"
            raise ValueError(msg)

        self._phase[mask] = np.mod(self._phase[mask] + amount, TAU)

    def apply_phase_pattern(self, amounts: FloatArray) -> None:
        if amounts.shape != self._phase.shape or not np.all(np.isfinite(amounts)):
            msg = "phase pattern must be finite and match field shape"
            raise ValueError(msg)
        self._phase = np.mod(self._phase + amounts, TAU)

    def damp_initial_phases(self, strength: float) -> None:
        if not 0.0 <= strength <= 1.0:
            msg = "phase damping strength must be between 0 and 1"
            raise ValueError(msg)
        wrapped = np.angle(np.exp(1j * self._phase))
        self._phase = np.mod((1.0 - strength) * wrapped, TAU)

    def set_region_coupling(self, mask: NDArray[np.bool_], value: float) -> None:
        if mask.shape != self._phase.shape:
            msg = f"mask shape must be {self._phase.shape}"
            raise ValueError(msg)
        if mask.dtype != np.bool_:
            msg = "mask must be boolean"
            raise ValueError(msg)
        if not self.config.min_coupling <= value <= self.config.max_coupling:
            msg = "coupling must be within the configured bounds"
            raise ValueError(msg)
        self._coupling[mask] = value

    def step(self) -> FieldState:
        coupling_drive = self._coupling * self.topology.phase_coupling(
            self._phase,
            phase_lag=self.config.phase_lag,
            second_harmonic=self.config.second_harmonic,
            forward_bias=self.config.forward_bias,
        )
        if self._velocity is None:
            phase_rate = self._frequency + coupling_drive
        else:
            self._velocity = self._velocity + self.config.dt * (
                self.config.damping * (self._frequency - self._velocity)
                + coupling_drive
            )
            phase_rate = self._velocity
        self._phase = np.mod(self._phase + self.config.dt * phase_rate, TAU)
        return self.state

    def local_synchrony(self) -> FloatArray:
        return self.topology.local_phase_order(self._phase)

    def global_synchrony(self) -> float:
        return float(np.abs(np.mean(np.exp(1j * self._phase))))

    def metrics(self, step: int = 0) -> FieldMetrics:
        local = self.local_synchrony()
        return FieldMetrics(
            step=step,
            global_synchrony=self.global_synchrony(),
            mean_local_synchrony=float(np.mean(local)),
            max_local_synchrony=float(np.max(local)),
        )
