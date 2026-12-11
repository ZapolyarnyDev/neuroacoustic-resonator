from __future__ import annotations

import numpy as np

from neuroacoustic_resonator.core.field import FieldState
from neuroacoustic_resonator.core.regions import BoolArray
from neuroacoustic_resonator.core.simulation import SimulationFrame
from neuroacoustic_resonator.protocol import (
    FieldSnapshot,
    PatternSnapshot,
    RegionName,
    RegionSnapshot,
)


def field_snapshot(frame: SimulationFrame) -> FieldSnapshot:
    # The v0 wire schema requires neutral values for retired state channels.
    return FieldSnapshot(
        global_synchrony=frame.metrics.global_synchrony,
        mean_local_synchrony=frame.metrics.mean_local_synchrony,
        mean_metabolite=1.0,
        min_metabolite=1.0,
        mean_trace=0.0,
        max_trace=0.0,
    )


def region_snapshot(
    frame: SimulationFrame,
    mask: BoolArray,
    name: RegionName,
) -> RegionSnapshot:
    require_matching_shape(frame, mask)
    phase = frame.state.phase[mask]
    frequency = frame.state.frequency[mask]
    coupling = frame.state.coupling[mask]
    return RegionSnapshot(
        name=name,
        phase_coherence=phase_order(phase, 1),
        mean_local_synchrony=float(np.mean(frame.local_synchrony[mask])),
        mean_metabolite=1.0,
        min_metabolite=1.0,
        mean_trace=0.0,
        max_trace=0.0,
        mean_frequency=float(np.mean(frequency)),
        frequency_spread=float(np.std(frequency)),
        mean_coupling=float(np.mean(coupling)),
        coupling_spread=float(np.std(coupling)),
    )


def pattern_snapshot(state: FieldState, mask: BoolArray) -> PatternSnapshot:
    if state.phase.shape != mask.shape:
        msg = "state and pattern mask must have matching shapes"
        raise ValueError(msg)
    if not np.any(mask):
        msg = "pattern mask must not be empty"
        raise ValueError(msg)

    phase = state.phase[mask]
    frequency = state.frequency[mask]
    return PatternSnapshot(
        phase_order_1=phase_order(phase, 1),
        phase_order_2=phase_order(phase, 2),
        phase_order_3=phase_order(phase, 3),
        trace_mean=0.0,
        trace_contrast=0.0,
        metabolite_stress=0.0,
        metabolite_contrast=0.0,
        trace_phase_lock=0.0,
        metabolite_phase_lock=0.0,
        frequency_mean=float(np.mean(frequency)),
        frequency_spread=float(np.std(frequency)),
    )


def phase_order(phase: np.ndarray, harmonic: int) -> float:
    if harmonic < 1:
        msg = "harmonic must be positive"
        raise ValueError(msg)
    return float(np.abs(np.mean(np.exp(1j * harmonic * phase))))


def require_matching_shape(frame: SimulationFrame, mask: BoolArray) -> None:
    if frame.state.phase.shape != mask.shape:
        msg = "frame and region mask must have matching shapes"
        raise ValueError(msg)
    if frame.local_synchrony.shape != mask.shape:
        msg = "local synchrony and region mask must have matching shapes"
        raise ValueError(msg)
    if not np.any(mask):
        msg = "region mask must not be empty"
        raise ValueError(msg)
