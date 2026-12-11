from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

BoundaryMode = Literal["open", "periodic"]
FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class GridTopology:
    shape: tuple[int, int]
    boundary_x: BoundaryMode = "periodic"
    boundary_y: BoundaryMode = "periodic"
    cut_x: int | None = None

    def __post_init__(self) -> None:
        if len(self.shape) != 2 or any(size < 2 for size in self.shape):
            msg = "grid shape must contain two dimensions greater than one"
            raise ValueError(msg)
        if self.boundary_x not in {"open", "periodic"}:
            msg = f"unsupported x boundary: {self.boundary_x!r}"
            raise ValueError(msg)
        if self.boundary_y not in {"open", "periodic"}:
            msg = f"unsupported y boundary: {self.boundary_y!r}"
            raise ValueError(msg)
        if self.cut_x is not None and (
            self.boundary_x != "open" or not 0 < self.cut_x < self.shape[1]
        ):
            msg = "cut_x must be between columns of a grid with an open x boundary"
            raise ValueError(msg)

    @classmethod
    def from_size(
        cls,
        size: int,
        *,
        boundary_x: BoundaryMode = "periodic",
        boundary_y: BoundaryMode = "periodic",
    ) -> GridTopology:
        return cls(
            (size, size),
            boundary_x=boundary_x,
            boundary_y=boundary_y,
        )

    def neighbor_count(self, *, apply_cut: bool = True) -> FloatArray:
        count = np.zeros(self.shape, dtype=np.float64)
        for _, valid in self._neighbors(
            np.ones(self.shape, dtype=np.float64), apply_cut=apply_cut
        ):
            count += valid
        return count

    def neighbor_sum(self, values: FloatArray) -> FloatArray:
        self._require_shape(values)
        total = np.zeros(self.shape, dtype=np.float64)
        for neighbor, _ in self._neighbors(values):
            total += neighbor
        return total

    def laplacian(self, values: FloatArray) -> FloatArray:
        self._require_shape(values)
        return self.neighbor_sum(values) - self.neighbor_count() * values

    def phase_coupling(
        self,
        phase: FloatArray,
        *,
        phase_lag: float = 0.0,
        second_harmonic: float = 0.0,
        forward_bias: float = 0.0,
    ) -> FloatArray:
        self._require_shape(phase)
        total = np.zeros(self.shape, dtype=np.float64)
        if phase_lag == 0.0 and second_harmonic == 0.0 and forward_bias == 0.0:
            for neighbor, valid in self._neighbors(phase):
                total += np.sin(neighbor - phase) * valid
            return total / self.neighbor_count(apply_cut=False)

        weights = (1.0, 1.0, 1.0 + forward_bias, 1.0 - forward_bias)
        norm = np.zeros(self.shape, dtype=np.float64)
        neighbors = self._neighbors(phase)
        # Keep the weight of surviving links fixed in the cut control.
        normalization = (
            neighbors if self.cut_x is None else self._neighbors(phase, apply_cut=False)
        )
        for weight, (neighbor, valid), (_, valid_uncut) in zip(
            weights, neighbors, normalization, strict=True
        ):
            difference = neighbor - phase
            term = np.sin(difference - phase_lag)
            if second_harmonic != 0.0:
                term = term + second_harmonic * np.sin(2.0 * difference)
            total += weight * term * valid
            norm += weight * valid_uncut
        return total / norm

    def local_phase_order(self, phase: FloatArray) -> FloatArray:
        self._require_shape(phase)
        total = np.exp(1j * phase)
        for neighbor, valid in self._neighbors(phase):
            total += np.exp(1j * neighbor) * valid
        return np.abs(total / (self.neighbor_count() + 1.0))

    def _neighbors(
        self,
        values: FloatArray,
        *,
        apply_cut: bool = True,
    ) -> tuple[tuple[FloatArray, BoolArray], ...]:
        self._require_shape(values)
        neighbors = (
            self._shift(values, axis=0, amount=1, boundary=self.boundary_y),
            self._shift(values, axis=0, amount=-1, boundary=self.boundary_y),
            self._shift(values, axis=1, amount=1, boundary=self.boundary_x),
            self._shift(values, axis=1, amount=-1, boundary=self.boundary_x),
        )
        if apply_cut and self.cut_x is not None:
            for (shifted, valid), column in zip(
                neighbors[2:], (self.cut_x, self.cut_x - 1), strict=True
            ):
                shifted[:, column] = 0.0
                valid[:, column] = False
        return neighbors

    def _shift(
        self,
        values: FloatArray,
        *,
        axis: int,
        amount: int,
        boundary: BoundaryMode,
    ) -> tuple[FloatArray, BoolArray]:
        shifted = np.roll(values, amount, axis=axis)
        valid = np.ones(self.shape, dtype=np.bool_)
        if boundary == "periodic":
            return shifted, valid
        index: list[slice | int] = [slice(None), slice(None)]
        index[axis] = 0 if amount > 0 else -1
        edge = tuple(index)
        shifted[edge] = 0.0
        valid[edge] = False
        return shifted, valid

    def _require_shape(self, values: FloatArray) -> None:
        if values.shape != self.shape:
            msg = f"values shape must be {self.shape}, got {values.shape}"
            raise ValueError(msg)
