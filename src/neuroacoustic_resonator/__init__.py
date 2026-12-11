"""Core package for the neuroacoustic resonator."""

from neuroacoustic_resonator.analysis.diagnostics_export import (
    export_diagnostics_artifacts,
)
from neuroacoustic_resonator.analysis.metrics import (
    MetricsHistory,
    ProtocolActivityTracker,
    RegionalActivityMetrics,
    RegionalActivityTracker,
    compute_protocol_activity_metrics,
    compute_regional_activity_metrics,
    region_activity,
    region_fast_activity,
    region_slow_activity,
)
from neuroacoustic_resonator.analysis.protocol_stream import (
    ProtocolAnalysisStream,
    ProtocolFrameHistory,
    ProtocolObservation,
    protocol_frame_row,
)
from neuroacoustic_resonator.audio.conversation import (
    VoiceConversationConfig,
    render_voice_conversation,
)
from neuroacoustic_resonator.audio.input import (
    AudioInputFeatures,
    WavInputDrive,
    extract_audio_input_features,
    write_audio_input_features_csv,
)
from neuroacoustic_resonator.audio.io import write_wav
from neuroacoustic_resonator.configuration import FieldConfigModel, SimulationConfig
from neuroacoustic_resonator.core.equilibration import (
    FieldEquilibrationConfig,
    equilibrate_simulation,
)
from neuroacoustic_resonator.core.field import (
    FieldConfig,
    FieldMetrics,
    FieldState,
    OscillatorField,
)
from neuroacoustic_resonator.core.input_drive import (
    SyntheticInputConfig,
    SyntheticInputDrive,
)
from neuroacoustic_resonator.core.regions import RegionMasks
from neuroacoustic_resonator.core.simulation import Simulation, SimulationFrame
from neuroacoustic_resonator.io.persistence import (
    CheckpointPaths,
    checkpoint_fingerprint,
    checkpoint_paths,
    load_field_state,
    load_simulation_checkpoint,
    save_field_state,
    save_simulation_checkpoint,
)
from neuroacoustic_resonator.viz.preview import save_field_preview, save_phase_preview

__all__ = [
    "AudioInputFeatures",
    "CheckpointPaths",
    "FieldConfig",
    "FieldConfigModel",
    "FieldEquilibrationConfig",
    "FieldMetrics",
    "FieldState",
    "MetricsHistory",
    "OscillatorField",
    "ProtocolActivityTracker",
    "ProtocolAnalysisStream",
    "ProtocolFrameHistory",
    "ProtocolObservation",
    "RegionMasks",
    "RegionalActivityMetrics",
    "RegionalActivityTracker",
    "Simulation",
    "SimulationConfig",
    "SimulationFrame",
    "SyntheticInputConfig",
    "SyntheticInputDrive",
    "VoiceConversationConfig",
    "WavInputDrive",
    "checkpoint_fingerprint",
    "checkpoint_paths",
    "compute_protocol_activity_metrics",
    "compute_regional_activity_metrics",
    "equilibrate_simulation",
    "export_diagnostics_artifacts",
    "extract_audio_input_features",
    "load_field_state",
    "load_simulation_checkpoint",
    "protocol_frame_row",
    "region_activity",
    "region_fast_activity",
    "region_slow_activity",
    "render_voice_conversation",
    "save_field_preview",
    "save_field_state",
    "save_phase_preview",
    "save_simulation_checkpoint",
    "write_audio_input_features_csv",
    "write_wav",
]
