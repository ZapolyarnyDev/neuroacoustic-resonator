from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from neuroacoustic_resonator.protocol import RegionSnapshot, SoundProtocolFrame

AudioArray = NDArray[np.float64]

TAU = 2.0 * np.pi


class ProtocolReferenceRenderer:
    """Sonify the output region with a phase-continuous diagnostic sine tone."""

    def __init__(
        self,
        *,
        sample_rate: int = 48_000,
        frame_size: int = 512,
        carrier_frequency: float = 220.0,
        frequency_scale: float = 1.0,
        gain: float = 0.2,
    ) -> None:
        if sample_rate < 1:
            msg = "sample_rate must be positive"
            raise ValueError(msg)
        if frame_size < 1:
            msg = "frame_size must be positive"
            raise ValueError(msg)
        if carrier_frequency <= 0.0:
            msg = "carrier_frequency must be positive"
            raise ValueError(msg)
        if frequency_scale <= 0.0:
            msg = "frequency_scale must be positive"
            raise ValueError(msg)
        if gain < 0.0:
            msg = "gain must be non-negative"
            raise ValueError(msg)
        self.sample_rate = sample_rate
        self.frame_size = frame_size
        self.carrier_frequency = carrier_frequency
        self.frequency_scale = frequency_scale
        self.gain = gain
        self.reset()

    def reset(self) -> None:
        self._phase = 0.0

    def render_frame(self, frame: SoundProtocolFrame) -> AudioArray:
        return self.render_region(frame.output_region)

    def render_region(self, output: RegionSnapshot) -> AudioArray:
        frequency = min(
            self.carrier_frequency * self.frequency_scale * output.mean_frequency,
            self.sample_rate / 2.0,
        )
        amplitude = self.gain * output.phase_coherence
        samples = np.arange(self.frame_size, dtype=np.float64)
        increment = TAU * frequency / self.sample_rate
        phases = self._phase + increment * samples
        rendered = amplitude * np.sin(phases)
        self._phase = float(np.mod(self._phase + increment * self.frame_size, TAU))
        return np.clip(rendered, -1.0, 1.0).astype(np.float64, copy=False)
