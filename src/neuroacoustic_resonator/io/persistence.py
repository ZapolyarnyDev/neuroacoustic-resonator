from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from neuroacoustic_resonator.core.field import (
    FieldConfig,
    FieldState,
    FloatArray,
    OscillatorField,
)
from neuroacoustic_resonator.core.input_drive import SyntheticInputConfig
from neuroacoustic_resonator.core.simulation import Simulation

CHECKPOINT_VERSION = 2
LEGACY_CHECKPOINT_VERSION = 1
FIELD_ARRAYS = ("phase", "frequency", "coupling")
LEGACY_FIELD_ARRAYS = ("phase", "frequency", "metabolite", "coupling", "trace")
LEGACY_FIELD_CONFIG_KEYS = (
    "synchrony_target_low",
    "synchrony_target_high",
    "coupling_homeostasis_rate",
    "metabolite_recovery",
    "metabolite_cost",
    "metabolite_diffusion",
    "metabolite_adaptive_recovery",
    "trace_rate",
    "trace_decay",
    "memory_drive_strength",
    "memory_drive_input_gain",
    "memory_drive_assoc_gain",
    "memory_drive_output_gain",
    "frequency_plasticity_rate",
    "frequency_homeostasis_rate",
)


@dataclass(frozen=True)
class CheckpointPaths:
    arrays_path: Path
    metadata_path: Path


def checkpoint_paths(path: str | Path) -> CheckpointPaths:
    arrays_path = Path(path)
    if arrays_path.suffix != ".npz":
        arrays_path = arrays_path.with_suffix(".npz")
    return CheckpointPaths(
        arrays_path=arrays_path,
        metadata_path=arrays_path.with_suffix(".yaml"),
    )


def save_field_state(
    path: str | Path,
    state: FieldState,
    *,
    metadata: dict[str, Any] | None = None,
) -> CheckpointPaths:
    paths = checkpoint_paths(path)
    paths.arrays_path.parent.mkdir(parents=True, exist_ok=True)
    _validate_state_shapes(state)
    arrays: dict[str, Any] = _state_arrays(state)
    np.savez_compressed(paths.arrays_path, **arrays)
    with paths.metadata_path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(metadata or {}, stream, sort_keys=True)
    return paths


def load_field_state(path: str | Path) -> FieldState:
    return _state_from_arrays(_load_arrays(path, FIELD_ARRAYS))


def _load_arrays(path: str | Path, names: tuple[str, ...]) -> dict[str, FloatArray]:
    with np.load(checkpoint_paths(path).arrays_path) as data:
        missing = [name for name in names if name not in data]
        if missing:
            msg = f"checkpoint is missing arrays: {', '.join(missing)}"
            raise ValueError(msg)
        if "velocity" in data:
            names = (*names, "velocity")
        return {name: np.asarray(data[name], dtype=np.float64) for name in names}


def _state_from_arrays(arrays: dict[str, FloatArray]) -> FieldState:
    state = FieldState(
        phase=arrays["phase"],
        frequency=arrays["frequency"],
        coupling=arrays["coupling"],
        velocity=arrays.get("velocity"),
    )
    _validate_state_shapes(state)
    return state


def _state_arrays(state: FieldState) -> dict[str, FloatArray]:
    arrays = {name: getattr(state, name) for name in FIELD_ARRAYS}
    if state.velocity is not None:
        arrays["velocity"] = state.velocity
    return arrays


def load_checkpoint_metadata(path: str | Path) -> dict[str, Any]:
    paths = checkpoint_paths(path)
    with paths.metadata_path.open("r", encoding="utf-8") as stream:
        metadata = yaml.safe_load(stream) or {}
    if not isinstance(metadata, dict):
        msg = "checkpoint metadata must be a mapping"
        raise ValueError(msg)
    return metadata


def save_simulation_checkpoint(
    path: str | Path,
    simulation: Simulation,
    *,
    metadata: dict[str, Any] | None = None,
) -> CheckpointPaths:
    checkpoint_metadata: dict[str, Any] = {
        "version": CHECKPOINT_VERSION,
        "step_index": simulation.step_index,
        "field_config": asdict(simulation.field.config),
        "synthetic_input": asdict(simulation.input_drive.config),
    }
    if metadata:
        checkpoint_metadata["metadata"] = metadata
    checkpoint_metadata["fingerprint"] = field_state_fingerprint(
        simulation.field.state,
        checkpoint_metadata,
    )
    return save_field_state(path, simulation.field.state, metadata=checkpoint_metadata)


def load_simulation_checkpoint(path: str | Path) -> Simulation:
    metadata = load_checkpoint_metadata(path)
    version = metadata.get("version")
    if version not in (LEGACY_CHECKPOINT_VERSION, CHECKPOINT_VERSION):
        msg = f"unsupported checkpoint version: {version}"
        raise ValueError(msg)

    arrays = _checkpoint_arrays(path, metadata)
    _verified_fingerprint(arrays, metadata)
    state = _state_from_arrays(arrays)
    field_config_data = metadata.get("field_config")
    if not isinstance(field_config_data, dict):
        msg = "checkpoint metadata must contain field_config"
        raise ValueError(msg)

    if version == LEGACY_CHECKPOINT_VERSION:
        # Validate the original file above, then restore its surviving state.
        field_config_data = dict(field_config_data)
        for key in LEGACY_FIELD_CONFIG_KEYS:
            field_config_data.pop(key, None)

    synthetic_input_data = metadata.get("synthetic_input", {})
    if not isinstance(synthetic_input_data, dict):
        msg = "checkpoint metadata synthetic_input must be a mapping"
        raise ValueError(msg)

    field = OscillatorField.from_state(FieldConfig(**field_config_data), state)
    simulation = Simulation(
        field=field,
        synthetic_input=SyntheticInputConfig(**synthetic_input_data),
    )
    simulation.step_index = int(metadata.get("step_index", 0))
    return simulation


def checkpoint_fingerprint(path: str | Path) -> str:
    metadata = load_checkpoint_metadata(path)
    return _verified_fingerprint(_checkpoint_arrays(path, metadata), metadata)


def _checkpoint_arrays(
    path: str | Path, metadata: dict[str, Any]
) -> dict[str, FloatArray]:
    names = (
        LEGACY_FIELD_ARRAYS
        if metadata.get("version") == LEGACY_CHECKPOINT_VERSION
        else FIELD_ARRAYS
    )
    return _load_arrays(path, names)


def _verified_fingerprint(
    arrays: dict[str, FloatArray], metadata: dict[str, Any]
) -> str:
    actual = _arrays_fingerprint(arrays, metadata)
    stored = metadata.get("fingerprint")
    if stored is not None and stored != actual:
        msg = "checkpoint fingerprint does not match its state and metadata"
        raise ValueError(msg)
    return actual


def field_state_fingerprint(
    state: FieldState,
    metadata: dict[str, Any] | None = None,
) -> str:
    return _arrays_fingerprint(_state_arrays(state), metadata)


def _arrays_fingerprint(
    arrays: dict[str, FloatArray], metadata: dict[str, Any] | None
) -> str:
    digest = hashlib.sha256()
    for name, array in arrays.items():
        values = np.ascontiguousarray(array, dtype=np.float64)
        digest.update(name.encode("utf-8"))
        digest.update(json.dumps(values.shape).encode("ascii"))
        digest.update(values.tobytes(order="C"))
    canonical_metadata = dict(metadata or {})
    canonical_metadata.pop("fingerprint", None)
    digest.update(
        json.dumps(
            canonical_metadata,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    )
    return digest.hexdigest()


def _validate_state_shapes(state: FieldState) -> None:
    shape = state.phase.shape
    for name, value in (
        ("frequency", state.frequency),
        ("coupling", state.coupling),
        ("velocity", state.frequency if state.velocity is None else state.velocity),
    ):
        if value.shape != shape:
            msg = f"{name} shape must match phase shape"
            raise ValueError(msg)
