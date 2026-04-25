"""
Configuration management for the Multi-Target Tracker.
Loads and validates configuration from YAML files.
"""

import os
import yaml
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from pathlib import Path


@dataclass
class VideoConfig:
    """Video input configuration."""
    resolution: str = "1080p"
    bit_depth: int = 8
    fps: int = 30
    buffer_size: int = 10
    
    @property
    def frame_size(self) -> Tuple[int, int]:
        """Get frame dimensions based on resolution."""
        sizes = {
            "720p": (1280, 720),
            "1080p": (1920, 1080),
            "1440p": (2560, 1440),
            "4k": (3840, 2160),
        }
        return sizes.get(self.resolution, (1920, 1080))


@dataclass
class IRSimulationConfig:
    """RGB to IR simulation configuration."""
    enabled: bool = True
    colormap: str = "inferno"
    thermal_sensitivity: float = 0.8
    noise_level: float = 0.02


@dataclass
class CLAHEConfig:
    """CLAHE preprocessing configuration."""
    enabled: bool = True
    clip_limit: float = 2.0
    tile_grid_size: Tuple[int, int] = (8, 8)


@dataclass
class DenoiseConfig:
    """Denoising configuration."""
    enabled: bool = True
    method: str = "bilateral"
    strength: int = 10


@dataclass
class PreprocessingConfig:
    """Preprocessing configuration."""
    clahe: CLAHEConfig = field(default_factory=CLAHEConfig)
    denoise: DenoiseConfig = field(default_factory=DenoiseConfig)


@dataclass
class BackgroundSubtractionConfig:
    """Background subtraction configuration."""
    enabled: bool = True
    method: str = "MOG2"
    history: int = 500
    var_threshold: int = 16
    detect_shadows: bool = False
    learning_rate: float = 0.01


@dataclass
class MotionConfig:
    """Motion detection configuration."""
    enabled: bool = True
    min_area: int = 100
    max_area: int = 50000
    threshold: int = 25


@dataclass
class CNNConfig:
    """CNN detector configuration."""
    enabled: bool = True
    model_path: str = "models/centernet_lite.onnx"
    confidence_threshold: float = 0.3
    nms_threshold: float = 0.4
    input_size: Tuple[int, int] = (320, 320)
    use_mps: bool = True


@dataclass
class FusionConfig:
    """Detection fusion configuration."""
    method: str = "weighted"
    bg_weight: float = 0.4
    cnn_weight: float = 0.6


@dataclass
class DetectionConfig:
    """Detection configuration."""
    background_subtraction: BackgroundSubtractionConfig = field(
        default_factory=BackgroundSubtractionConfig
    )
    motion: MotionConfig = field(default_factory=MotionConfig)
    cnn: CNNConfig = field(default_factory=CNNConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)


@dataclass
class KalmanConfig:
    """Kalman filter configuration."""
    process_noise: float = 1.0      # High for fast targets (100+ px/frame)
    measurement_noise: float = 0.5  # Moderate trust in detections


@dataclass
class AssociationConfig:
    """Track association configuration."""
    max_distance: int = 200       # Search radius for fast targets
    iou_threshold: float = 0.3
    max_age: int = 300            # 10 seconds at 30fps
    min_hits: int = 3


@dataclass
class TrackingConfig:
    """Tracking configuration."""
    kalman: KalmanConfig = field(default_factory=KalmanConfig)
    association: AssociationConfig = field(default_factory=AssociationConfig)
    max_tracks: int = 300
    max_speed: int = 150  # px/frame


@dataclass
class EnvironmentConfig:
    """Environmental adaptation configuration."""
    auto_detect: bool = True
    day_brightness_threshold: int = 100
    night_gamma: float = 2.0
    night_denoise_strength: int = 15
    fog_dehaze_strength: float = 0.8
    fog_contrast_boost: float = 1.5


@dataclass
class LoggingConfig:
    """Video logging configuration."""
    enabled: bool = True
    output_dir: str = "data/logs"
    format: str = "raw"
    include_metadata: bool = True


@dataclass
class SymbologyConfig:
    """GUI symbology configuration."""
    box_color: Tuple[int, int, int] = (0, 255, 0)
    confirmed_color: Tuple[int, int, int] = (0, 255, 0)
    tentative_color: Tuple[int, int, int] = (255, 255, 0)
    lost_color: Tuple[int, int, int] = (255, 0, 0)
    line_thickness: int = 2
    show_id: bool = True
    show_trajectory: bool = True
    trajectory_length: int = 30


@dataclass
class GUIConfig:
    """GUI configuration."""
    window_title: str = "Multi-Target Tracker"
    default_size: Tuple[int, int] = (1280, 720)
    symbology: SymbologyConfig = field(default_factory=SymbologyConfig)
    show_fps: bool = True
    show_track_count: bool = True
    show_latency: bool = True


@dataclass
class PerformanceConfig:
    """Performance configuration."""
    device: str = "mps"  # cpu, mps (Apple Metal), cuda
    num_workers: int = 4
    skip_frames: int = 0


@dataclass
class Config:
    """Main configuration class."""
    video: VideoConfig = field(default_factory=VideoConfig)
    ir_simulation: IRSimulationConfig = field(default_factory=IRSimulationConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    gui: GUIConfig = field(default_factory=GUIConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)


def load_config(config_path: Optional[str] = None) -> Config:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML config file. If None, uses default config.
        
    Returns:
        Config object with loaded settings.
    """
    config = Config()
    
    if config_path is None:
        # Try to find default config
        default_paths = [
            "config/default.yaml",
            "../config/default.yaml",
            os.path.join(os.path.dirname(__file__), "..", "config", "default.yaml"),
        ]
        for path in default_paths:
            if os.path.exists(path):
                config_path = path
                break
    
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            yaml_config = yaml.safe_load(f)
        
        # Update config from YAML
        config = _update_config_from_dict(config, yaml_config)
    
    return config


def _update_config_from_dict(config: Config, data: dict) -> Config:
    """Update config object from dictionary."""
    if not data:
        return config
    
    # Video config
    if 'video' in data:
        v = data['video']
        config.video.resolution = v.get('resolution', config.video.resolution)
        config.video.bit_depth = v.get('bit_depth', config.video.bit_depth)
        config.video.fps = v.get('fps', config.video.fps)
        config.video.buffer_size = v.get('buffer_size', config.video.buffer_size)
    
    # IR simulation config
    if 'ir_simulation' in data:
        ir = data['ir_simulation']
        config.ir_simulation.enabled = ir.get('enabled', config.ir_simulation.enabled)
        config.ir_simulation.colormap = ir.get('colormap', config.ir_simulation.colormap)
        config.ir_simulation.thermal_sensitivity = ir.get(
            'thermal_sensitivity', config.ir_simulation.thermal_sensitivity
        )
        config.ir_simulation.noise_level = ir.get('noise_level', config.ir_simulation.noise_level)
    
    # Detection config
    if 'detection' in data:
        det = data['detection']
        if 'background_subtraction' in det:
            bg = det['background_subtraction']
            config.detection.background_subtraction.enabled = bg.get('enabled', True)
            config.detection.background_subtraction.method = bg.get('method', 'MOG2')
            config.detection.background_subtraction.history = bg.get('history', 500)
        if 'motion' in det:
            m = det['motion']
            config.detection.motion.enabled = m.get('enabled', True)
            config.detection.motion.min_area = m.get('min_area', 100)
            config.detection.motion.max_area = m.get('max_area', 50000)
        if 'cnn' in det:
            c = det['cnn']
            config.detection.cnn.enabled = c.get('enabled', True)
            config.detection.cnn.confidence_threshold = c.get('confidence_threshold', 0.3)
    
    # Tracking config
    if 'tracking' in data:
        trk = data['tracking']
        if 'association' in trk:
            a = trk['association']
            config.tracking.association.max_distance = a.get('max_distance', 100)
            config.tracking.association.max_age = a.get('max_age', 300)
            config.tracking.association.min_hits = a.get('min_hits', 3)
        config.tracking.max_tracks = trk.get('max_tracks', 300)
        config.tracking.max_speed = trk.get('max_speed', 100)
    
    # Performance config
    if 'performance' in data:
        perf = data['performance']
        config.performance.device = perf.get('device', 'mps')
        config.performance.num_workers = perf.get('num_workers', 4)
    
    return config


# Global config instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get global config instance."""
    global _config
    if _config is None:
        _config = load_config()
    return _config


def set_config(config: Config) -> None:
    """Set global config instance."""
    global _config
    _config = config
