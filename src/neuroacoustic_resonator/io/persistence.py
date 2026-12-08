from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from neuroacoustic_resonator.core.field import FieldConfig, FieldState, OscillatorField
from neuroacoustic_resonator.core.input_drive import SyntheticInputConfig
from neuroacoustic_resonator.core.simulation import Simulation

CHECKPOINT_VERSION = 1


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
    arrays: dict[str, Any] = {
        "phase": state.phase,
        "frequency": state.frequency,
        "metabolite": state.metabolite,
        "coupling": state.coupling,
        "trace": state.trace,
    }
    if state.velocity is not None:
        arrays["velocity"] = state.velocity
    np.savez_compressed(paths.arrays_path, **arrays)
    with paths.metadata_path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(metadata or {}, stream, sort_keys=True)
    return paths


def load_field_state(path: str | Path) -> FieldState:
    paths = checkpoint_paths(path)
    with np.load(paths.arrays_path) as data:
        required = ("phase", "frequency", "metabolite", "coupling", "trace")
        missing = [name for name in required if name not in data]
        if missing:
            msg = f"checkpoint is missing arrays: {', '.join(missing)}"
            raise ValueError(msg)
        state = FieldState(
            phase=np.asarray(data["phase"], dtype=np.float64),
            frequency=np.asarray(data["frequency"], dtype=np.float64),
            metabolite=np.asarray(data["metabolite"], dtype=np.float64),
            coupling=np.asarray(data["coupling"], dtype=np.float64),
            trace=np.asarray(data["trace"], dtype=np.float64),
            velocity=(
                np.asarray(data["velocity"], dtype=np.float64)
                if "velocity" in data
                else None
            ),
        )
    _validate_state_shapes(state)
    return state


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
    if version != CHECKPOINT_VERSION:
        msg = f"unsupported checkpoint version: {version}"
        raise ValueError(msg)

    state = load_field_state(path)
    stored_fingerprint = metadata.get("fingerprint")
    if stored_fingerprint is not None:
        actual_fingerprint = field_state_fingerprint(state, metadata)
        if stored_fingerprint != actual_fingerprint:
            msg = "checkpoint fingerprint does not match its state and metadata"
            raise ValueError(msg)
    field_config_data = metadata.get("field_config")
    if not isinstance(field_config_data, dict):
        msg = "checkpoint metadata must contain field_config"
        raise ValueError(msg)

    # Version 1 stored settings for the retired global coupling controller.
    field_config_data = dict(field_config_data)
    for key in (
        "synchrony_target_low",
        "synchrony_target_high",
        "coupling_homeostasis_rate",
    ):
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
    state = load_field_state(path)
    metadata = load_checkpoint_metadata(path)
    actual = field_state_fingerprint(state, metadata)
    stored = metadata.get("fingerprint")
    if stored is not None and stored != actual:
        msg = "checkpoint fingerprint does not match its state and metadata"
        raise ValueError(msg)
    return actual


def field_state_fingerprint(
    state: FieldState,
    metadata: dict[str, Any] | None = None,
) -> str:
    digest = hashlib.sha256()
    names = ["phase", "frequency", "metabolite", "coupling", "trace"]
    if state.velocity is not None:
        names.append("velocity")
    for name in names:
        values = np.ascontiguousarray(getattr(state, name), dtype=np.float64)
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
        ("metabolite", state.metabolite),
        ("coupling", state.coupling),
        ("trace", state.trace),
        ("velocity", state.frequency if state.velocity is None else state.velocity),
    ):
        if value.shape != shape:
            msg = f"{name} shape must match phase shape"
            raise ValueError(msg)
