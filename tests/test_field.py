from typing import Any

import numpy as np
import pytest

from neuroacoustic_resonator import (
    FieldConfig,
    FieldState,
    OscillatorField,
)


def test_field_initializes_with_expected_shape() -> None:
    field = OscillatorField(FieldConfig(size=8, seed=1))

    state = field.state

    assert state.phase.shape == (8, 8)
    assert state.frequency.shape == (8, 8)
    assert state.coupling.shape == (8, 8)


def test_step_keeps_state_finite_and_bounded() -> None:
    field = OscillatorField(FieldConfig(size=8, seed=1))

    state = field.step()

    assert np.all(np.isfinite(state.phase))
    assert np.all(np.isfinite(state.frequency))
    assert np.all((state.phase >= 0.0) & (state.phase < 2.0 * np.pi))


def test_state_returns_copy() -> None:
    field = OscillatorField(FieldConfig(size=4, seed=1))
    state = field.state
    original = field.state

    state.phase[0, 0] = -1.0
    state.frequency[0, 0] = -1.0
    state.coupling[0, 0] = -1.0

    current = field.state
    assert current.phase[0, 0] == original.phase[0, 0]
    assert current.frequency[0, 0] == original.frequency[0, 0]
    assert current.coupling[0, 0] == original.coupling[0, 0]


def test_config_rejects_invalid_size() -> None:
    with pytest.raises(ValueError, match="size"):
        FieldConfig(size=1)


def test_synchrony_metrics_are_bounded() -> None:
    field = OscillatorField(FieldConfig(size=8, seed=1))

    local = field.local_synchrony()
    global_value = field.global_synchrony()

    assert local.shape == (8, 8)
    assert np.all(np.isfinite(local))
    assert np.all((local >= 0.0) & (local <= 1.0))
    assert 0.0 <= global_value <= 1.0


def test_synchrony_is_one_for_uniform_phase() -> None:
    config = FieldConfig(size=4)
    shape = (config.size, config.size)
    field = OscillatorField.from_state(
        config,
        FieldState(
            phase=np.full(shape, 0.5),
            frequency=np.ones(shape),
            coupling=np.zeros(shape),
        ),
    )

    assert np.allclose(field.local_synchrony(), 1.0)
    assert field.global_synchrony() == pytest.approx(1.0)


def test_open_x_boundary_prevents_phase_coupling_across_field_edges() -> None:
    shape = (4, 4)
    phase = np.zeros(shape)
    phase[:, -1] = np.pi / 2.0
    state = FieldState(
        phase=phase,
        frequency=np.zeros(shape),
        coupling=np.ones(shape),
    )
    open_field = OscillatorField.from_state(
        FieldConfig(size=4, boundary_x="open"),
        state,
    )
    periodic_field = OscillatorField.from_state(
        FieldConfig(size=4, boundary_x="periodic"),
        state,
    )

    assert np.allclose(open_field.step().phase[:, 0], 0.0)
    assert np.all(periodic_field.step().phase[:, 0] > 0.0)


def test_open_x_boundary_keeps_vertical_phase_coupling_periodic() -> None:
    shape = (4, 4)
    phase = np.zeros(shape)
    phase[-1, :] = np.pi / 2.0
    field = OscillatorField.from_state(
        FieldConfig(size=4, boundary_x="open", boundary_y="periodic"),
        FieldState(
            phase=phase,
            frequency=np.zeros(shape),
            coupling=np.ones(shape),
        ),
    )

    assert np.all(field.step().phase[0, :] > 0.0)


def test_from_state_rejects_wrong_shape() -> None:
    config = FieldConfig(size=4)

    with pytest.raises(ValueError, match="phase shape"):
        OscillatorField.from_state(
            config,
            FieldState(
                phase=np.zeros((2, 2)),
                frequency=np.ones((4, 4)),
                coupling=np.zeros((4, 4)),
            ),
        )


def test_config_rejects_invalid_coupling_bounds() -> None:
    with pytest.raises(ValueError, match="max_coupling"):
        FieldConfig(min_coupling=0.5, max_coupling=0.4)


def test_config_rejects_invalid_frequency_bounds() -> None:
    with pytest.raises(ValueError, match="max_frequency"):
        FieldConfig(min_frequency=2.0, max_frequency=1.0)


def test_metrics_snapshot_is_bounded() -> None:
    field = OscillatorField(FieldConfig(size=8, seed=1))
    field.step()

    metrics = field.metrics(step=1)

    assert metrics.step == 1
    assert 0.0 <= metrics.global_synchrony <= 1.0
    assert 0.0 <= metrics.mean_local_synchrony <= metrics.max_local_synchrony <= 1.0


def test_metrics_report_uniform_phase_synchrony() -> None:
    config = FieldConfig(size=4)
    shape = (config.size, config.size)
    field = OscillatorField.from_state(
        config,
        FieldState(
            phase=np.full(shape, 1.25),
            frequency=np.ones(shape),
            coupling=np.zeros(shape),
        ),
    )

    metrics = field.metrics()

    assert metrics.global_synchrony == pytest.approx(1.0)
    assert metrics.mean_local_synchrony == pytest.approx(1.0)
    assert metrics.max_local_synchrony == pytest.approx(1.0)


def test_first_order_field_has_no_velocity() -> None:
    field = OscillatorField(FieldConfig(size=4, seed=1))

    assert field.state.velocity is None
    assert field.step().velocity is None


def test_second_order_uncoupled_field_advances_like_first_order() -> None:
    quiet: dict[str, Any] = {
        "size": 4,
        "seed": 2,
        "coupling_strength": 0.0,
    }
    first = OscillatorField(FieldConfig(**quiet))
    second = OscillatorField(FieldConfig(**quiet, order=2))

    for _ in range(5):
        first.step()
        second.step()

    velocity = second.state.velocity
    assert velocity is not None
    np.testing.assert_allclose(second.state.phase, first.state.phase)
    np.testing.assert_allclose(velocity, second.state.frequency)


def test_second_order_velocity_relaxes_to_frequency_with_damping() -> None:
    config = FieldConfig(
        size=4,
        seed=3,
        coupling_strength=0.0,
        order=2,
        damping=0.5,
    )
    state = OscillatorField(config).state
    kicked = FieldState(
        phase=state.phase,
        frequency=state.frequency,
        coupling=state.coupling,
        velocity=state.frequency + 1.0,
    )
    field = OscillatorField.from_state(config, kicked)

    for _ in range(10):
        field.step()

    velocity = field.state.velocity
    assert velocity is not None
    gap = velocity - field.state.frequency
    np.testing.assert_allclose(gap, (1.0 - config.dt * config.damping) ** 10)


def test_second_order_from_state_without_velocity_starts_at_frequency() -> None:
    first = OscillatorField(FieldConfig(size=4, seed=4))
    config = FieldConfig(size=4, seed=4, order=2)

    field = OscillatorField.from_state(config, first.state)

    velocity = field.state.velocity
    assert velocity is not None
    np.testing.assert_allclose(velocity, first.state.frequency)


@pytest.mark.parametrize(
    "updates",
    [{"order": 3}, {"damping": 0.0}, {"forward_bias": 1.0}, {"phase_lag": np.inf}],
)
def test_field_config_rejects_invalid_coupling_options(updates) -> None:
    with pytest.raises(ValueError):
        FieldConfig(size=4, **updates)
