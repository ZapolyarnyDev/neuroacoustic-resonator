from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile  # type: ignore[import-untyped]
from scipy.signal import resample_poly  # type: ignore[import-untyped]

from neuroacoustic_resonator.analysis.protocol_features import region_snapshot
from neuroacoustic_resonator.audio.input import (
    WavInputDrive,
    extract_audio_input_features,
)
from neuroacoustic_resonator.audio.io import write_wav
from neuroacoustic_resonator.audio.output import (
    ProtocolReferenceRenderer,
)
from neuroacoustic_resonator.audio.timing import steps_for_duration
from neuroacoustic_resonator.configuration import SimulationConfig
from neuroacoustic_resonator.core.regions import RegionMasks
from neuroacoustic_resonator.core.simulation import Simulation, SimulationFrame
from neuroacoustic_resonator.encoding import ProtocolEncoder
from neuroacoustic_resonator.io.persistence import (
    checkpoint_fingerprint,
    load_simulation_checkpoint,
)
from neuroacoustic_resonator.protocol import (
    PROTOCOL_VERSION,
    SoundProtocolFrame,
    write_protocol_jsonl,
)

ConversationSummary = dict[str, Any]


class ConversationProtocolStream:
    def __init__(self, encoder: ProtocolEncoder) -> None:
        self.encoder = encoder
        self.frames: list[SoundProtocolFrame] = []

    def observe(
        self, frame: SimulationFrame, regions: RegionMasks
    ) -> SoundProtocolFrame | None:
        encoded = self.encoder.encode(frame, regions)
        if encoded is not None:
            self.frames.append(encoded)
        return encoded


@dataclass(frozen=True)
class VoiceConversationConfig:
    config_path: Path = Path("configs") / "field_only.yaml"
    field_seed: int | None = None
    initial_checkpoint: Path | None = None
    input_wavs: tuple[Path, ...] = ()
    output_wav: Path = Path("experiments") / "audio" / "voice-conversation.wav"
    output_summary: Path = (
        Path("experiments") / "logs" / "voice_conversation_summary.json"
    )
    protocol_output: Path | None = None
    sample_rate: int = 48_000
    output_frame_size: int = 512
    input_frame_size: int = 1024
    input_hop_size: int = 512
    drive_strength: float = 0.45
    response_seconds: float = 1.5
    pause_seconds: float = 0.25
    warmup_steps: int = 100
    gain: float = 0.35
    input_mix_gain: float = 0.8
    include_input_audio: bool = True
    carrier_frequency: float = 220.0
    frequency_scale: float = 1.0

    def __post_init__(self) -> None:
        if not self.input_wavs:
            msg = "input_wavs must not be empty"
            raise ValueError(msg)
        if self.field_seed is not None and self.field_seed < 0:
            msg = "field_seed must be non-negative"
            raise ValueError(msg)
        if self.field_seed is not None and self.initial_checkpoint is not None:
            msg = "field_seed and initial_checkpoint are mutually exclusive"
            raise ValueError(msg)
        if self.initial_checkpoint is not None and self.warmup_steps != 0:
            msg = "checkpoint branches require warmup_steps=0"
            raise ValueError(msg)
        if self.sample_rate < 1:
            msg = "sample_rate must be positive"
            raise ValueError(msg)
        if self.output_frame_size < 1:
            msg = "output_frame_size must be positive"
            raise ValueError(msg)
        if self.input_frame_size < 1:
            msg = "input_frame_size must be positive"
            raise ValueError(msg)
        if self.input_hop_size < 1:
            msg = "input_hop_size must be positive"
            raise ValueError(msg)
        if self.drive_strength < 0.0:
            msg = "drive_strength must be non-negative"
            raise ValueError(msg)
        if self.response_seconds <= 0.0:
            msg = "response_seconds must be positive"
            raise ValueError(msg)
        if self.pause_seconds < 0.0:
            msg = "pause_seconds must be non-negative"
            raise ValueError(msg)
        if self.warmup_steps < 0:
            msg = "warmup_steps must be non-negative"
            raise ValueError(msg)
        if self.gain < 0.0:
            msg = "gain must be non-negative"
            raise ValueError(msg)
        if self.input_mix_gain < 0.0:
            msg = "input_mix_gain must be non-negative"
            raise ValueError(msg)
        if self.carrier_frequency <= 0.0:
            msg = "carrier_frequency must be positive"
            raise ValueError(msg)
        if self.frequency_scale <= 0.0:
            msg = "frequency_scale must be positive"
            raise ValueError(msg)


def render_voice_conversation(config: VoiceConversationConfig) -> ConversationSummary:
    sim_config = SimulationConfig.from_file(config.config_path)
    if config.field_seed is not None:
        sim_config = sim_config.model_copy(
            update={
                "field": sim_config.field.model_copy(
                    update={"seed": config.field_seed},
                )
            }
        )
    if config.initial_checkpoint is None:
        simulation = sim_config.create_simulation()
        initial_fingerprint = None
    else:
        simulation = load_simulation_checkpoint(config.initial_checkpoint)
        validate_checkpoint_field_config(simulation, sim_config)
        initial_fingerprint = checkpoint_fingerprint(config.initial_checkpoint)
    regions = RegionMasks.from_size(simulation.field.config.size)
    renderer = ProtocolReferenceRenderer(
        sample_rate=config.sample_rate,
        frame_size=config.output_frame_size,
        carrier_frequency=config.carrier_frequency,
        frequency_scale=config.frequency_scale,
        gain=config.gain,
    )
    protocol_stream = ConversationProtocolStream(
        ProtocolEncoder(
            dt=simulation.field.config.dt,
            config=sim_config.protocol.to_encoder_config(),
        )
    )

    for _ in range(config.warmup_steps):
        protocol_stream.observe(simulation.step(), regions)

    pause_samples = round(config.pause_seconds * config.sample_rate)
    audio_frames: list[np.ndarray] = []
    utterances: list[dict[str, Any]] = []

    for utterance_index, input_wav in enumerate(config.input_wavs, start=1):
        input_audio = (
            read_conversation_input_audio(
                input_wav,
                sample_rate=config.sample_rate,
                gain=config.input_mix_gain,
            )
            if config.include_input_audio
            else np.zeros(0, dtype=np.float64)
        )
        features = extract_audio_input_features(
            input_wav,
            frame_size=config.input_frame_size,
            hop_size=config.input_hop_size,
            drive_strength=config.drive_strength,
        )
        drive = WavInputDrive(features, regions)
        input_frames = drive_utterance(simulation, protocol_stream, regions, drive)
        input_end = len(protocol_stream.frames) - 1
        response_steps = steps_for_duration(
            config.response_seconds,
            sample_rate=config.sample_rate,
            frame_size=config.output_frame_size,
        )
        response_audio, response_frames = render_field_response(
            simulation,
            protocol_stream,
            regions,
            renderer,
            response_steps=response_steps,
        )
        if input_audio.size:
            audio_frames.append(input_audio)
            if pause_samples:
                audio_frames.append(np.zeros(pause_samples, dtype=np.float64))
        audio_frames.append(response_audio)
        if pause_samples:
            audio_frames.append(np.zeros(pause_samples, dtype=np.float64))
        utterances.append(
            {
                "index": utterance_index,
                "input_wav": str(input_wav),
                "input_frames": features.frame_count,
                "input_duration_seconds": features.duration_seconds,
                "mixed_input_audio_seconds": float(
                    input_audio.size / config.sample_rate
                ),
                "peak_input_value": float(np.max(features.drive)),
                "mean_input_value": float(np.mean(features.drive)),
                "planned_response_seconds": config.response_seconds,
                "response_steps": response_steps,
                "response_duration_seconds": response_audio.size / config.sample_rate,
                "protocol_version": PROTOCOL_VERSION,
                "input_protocol_frames": input_frames,
                "response_protocol_frames": response_frames,
                "input_end_protocol_sequence": input_end,
                "response_end_protocol_sequence": len(protocol_stream.frames) - 1,
            }
        )

    audio = (
        np.concatenate(audio_frames) if audio_frames else np.zeros(0, dtype=np.float64)
    )
    write_wav(config.output_wav, audio, sample_rate=config.sample_rate)
    protocol_output = (
        write_protocol_jsonl(config.protocol_output, protocol_stream.frames)
        if config.protocol_output is not None
        else None
    )
    summary: ConversationSummary = {
        "config": str(config.config_path),
        "output_wav": str(config.output_wav),
        "protocol_jsonl": (None if protocol_output is None else str(protocol_output)),
        "protocol_frames": len(protocol_stream.frames),
        "parameters": {
            "field_seed": simulation.field.config.seed,
            "initial_checkpoint": (
                None
                if config.initial_checkpoint is None
                else str(config.initial_checkpoint)
            ),
            "initial_checkpoint_fingerprint": initial_fingerprint,
            "sample_rate": config.sample_rate,
            "output_frame_size": config.output_frame_size,
            "input_frame_size": config.input_frame_size,
            "input_hop_size": config.input_hop_size,
            "drive_strength": config.drive_strength,
            "response_seconds": config.response_seconds,
            "pause_seconds": config.pause_seconds,
            "warmup_steps": config.warmup_steps,
            "gain": config.gain,
            "input_mix_gain": config.input_mix_gain,
            "include_input_audio": config.include_input_audio,
            "carrier_frequency": config.carrier_frequency,
            "frequency_scale": config.frequency_scale,
        },
        "utterance_count": len(utterances),
        "duration_seconds": float(audio.size / config.sample_rate),
        "session": summarize_conversation_session(
            utterances,
            output_duration_seconds=float(audio.size / config.sample_rate),
        ),
        "utterances": utterances,
    }
    write_conversation_summary(config.output_summary, summary)
    return summary


def validate_checkpoint_field_config(
    simulation: Simulation,
    sim_config: SimulationConfig,
) -> None:
    actual = asdict(simulation.field.config)
    expected = asdict(sim_config.field.to_runtime())
    actual.pop("seed", None)
    expected.pop("seed", None)
    if actual != expected:
        msg = "checkpoint field configuration does not match conversation config"
        raise ValueError(msg)


def summarize_conversation_session(
    utterances: list[dict[str, Any]],
    *,
    output_duration_seconds: float,
) -> dict[str, float | int | None]:
    return {
        "utterance_count": len(utterances),
        "output_duration_seconds": output_duration_seconds,
        "total_input_audio_seconds": sum(
            utterance["mixed_input_audio_seconds"] for utterance in utterances
        ),
        "total_response_audio_seconds": sum(
            utterance["response_duration_seconds"] for utterance in utterances
        ),
        "strongest_input_index": (
            max(utterances, key=lambda utterance: utterance["peak_input_value"])[
                "index"
            ]
            if utterances
            else None
        ),
    }


def read_conversation_input_audio(
    path: str | Path,
    *,
    sample_rate: int,
    gain: float,
) -> np.ndarray:
    source_rate, samples = wavfile.read(path)
    audio = to_mono_float(samples)
    if int(source_rate) != sample_rate:
        common = gcd(int(source_rate), sample_rate)
        audio = resample_poly(audio, sample_rate // common, int(source_rate) // common)
    return np.clip(audio * gain, -1.0, 1.0).astype(np.float64, copy=False)


def to_mono_float(samples: np.ndarray) -> np.ndarray:
    audio = np.asarray(samples)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    if audio.ndim != 1:
        msg = "WAV input must be mono or stereo"
        raise ValueError(msg)
    if np.issubdtype(audio.dtype, np.integer):
        info = np.iinfo(audio.dtype)
        integer_peak = max(abs(info.min), abs(info.max))
        return audio.astype(np.float64) / integer_peak
    floating = audio.astype(np.float64)
    floating_peak = float(np.max(np.abs(floating))) if floating.size else 0.0
    if floating_peak > 1.0:
        floating = floating / floating_peak
    return floating


def drive_utterance(
    simulation: Simulation,
    protocol_stream: ConversationProtocolStream,
    regions: RegionMasks,
    drive: WavInputDrive,
) -> int:
    start = len(protocol_stream.frames)
    for step in range(drive.features.frame_count):
        value = drive.apply(simulation.field, step)
        protocol_stream.observe(simulation.step_with_input(value), regions)
    return len(protocol_stream.frames) - start


def render_field_response(
    simulation: Simulation,
    protocol_stream: ConversationProtocolStream,
    regions: RegionMasks,
    renderer: ProtocolReferenceRenderer,
    *,
    response_steps: int,
    observe_phase: Callable[[SimulationFrame], None] | None = None,
) -> tuple[np.ndarray, int]:
    renderer.reset()
    start = len(protocol_stream.frames)
    blocks: list[np.ndarray] = []
    for _ in range(response_steps):
        frame = simulation.step()
        if observe_phase is not None:
            observe_phase(frame)
        recorded = protocol_stream.observe(frame, regions)
        output = (
            recorded.output_region
            if recorded is not None
            else region_snapshot(frame, regions.output, "output")
        )
        blocks.append(renderer.render_region(output))
    audio = np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.float64)
    return audio, len(protocol_stream.frames) - start


def write_conversation_summary(
    path: str | Path,
    summary: ConversationSummary,
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render an offline field-response conversation from voice WAVs.",
    )
    parser.add_argument(
        "--config", type=Path, default=VoiceConversationConfig.config_path
    )
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more voice WAV utterances.",
    )
    parser.add_argument(
        "--output", type=Path, default=VoiceConversationConfig.output_wav
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=VoiceConversationConfig.output_summary,
    )
    parser.add_argument("--protocol-output", type=Path)
    parser.add_argument("--sample-rate", type=int, default=48_000)
    parser.add_argument("--output-frame-size", type=int, default=512)
    parser.add_argument("--input-frame-size", type=int, default=1024)
    parser.add_argument("--input-hop-size", type=int, default=512)
    parser.add_argument("--drive-strength", type=float, default=0.45)
    parser.add_argument("--response-seconds", type=float, default=1.5)
    parser.add_argument("--pause-seconds", type=float, default=0.25)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--gain", type=float, default=0.35)
    parser.add_argument("--input-mix-gain", type=float, default=0.8)
    parser.add_argument(
        "--response-only",
        action="store_true",
        help="Write only generated field responses, without original input audio.",
    )
    parser.add_argument("--carrier-frequency", type=float, default=220.0)
    parser.add_argument("--frequency-scale", type=float, default=1.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = render_voice_conversation(
        VoiceConversationConfig(
            config_path=args.config,
            input_wavs=tuple(args.inputs),
            output_wav=args.output,
            output_summary=args.summary,
            protocol_output=args.protocol_output,
            sample_rate=args.sample_rate,
            output_frame_size=args.output_frame_size,
            input_frame_size=args.input_frame_size,
            input_hop_size=args.input_hop_size,
            drive_strength=args.drive_strength,
            response_seconds=args.response_seconds,
            pause_seconds=args.pause_seconds,
            warmup_steps=args.warmup_steps,
            gain=args.gain,
            input_mix_gain=args.input_mix_gain,
            include_input_audio=not args.response_only,
            carrier_frequency=args.carrier_frequency,
            frequency_scale=args.frequency_scale,
        )
    )
    print(
        "Rendered voice conversation: "
        f"{summary['output_wav']} "
        f"utterances={summary['utterance_count']} "
        f"duration={summary['duration_seconds']:.3f}s"
    )
    print(f"Wrote summary: {args.summary}")
    return 0
