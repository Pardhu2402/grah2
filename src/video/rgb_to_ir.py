"""
RGB to IR (Infrared) Simulation
================================
Converts regular RGB video to simulated infrared/thermal imagery.
This allows development and testing without actual IR camera hardware.

The algorithm simulates thermal characteristics:
- Hot objects appear brighter
- Temperature gradients are visualized
- Thermal noise is simulated
"""

import cv2
import numpy as np
from typing import Optional, Tuple
from enum import Enum


class ThermalColormap(Enum):
    """Available thermal colormaps."""
    INFERNO = "inferno"      # Purple → Red → Yellow → White
    HOT = "hot"              # Black → Red → Yellow → White
    JET = "jet"              # Blue → Cyan → Green → Yellow → Red
    GRAY = "gray"            # Grayscale (actual thermal camera output)
    PLASMA = "plasma"        # Similar to inferno
    MAGMA = "magma"          # Dark purple → Red → Yellow
    IRON = "iron"            # Custom iron colormap


class RGBtoIRConverter:
    """
    Converts RGB images to simulated IR/thermal images.
    
    The conversion process:
    1. Extract luminance (brightness) as thermal proxy
    2. Apply edge enhancement for thermal boundaries
    3. Add simulated thermal noise
    4. Apply thermal colormap
    
    Example:
        >>> converter = RGBtoIRConverter(colormap="inferno")
        >>> ir_frame = converter.convert(rgb_frame)
    """
    
    # OpenCV colormap mappings
    COLORMAP_CV = {
        "inferno": cv2.COLORMAP_INFERNO,
        "hot": cv2.COLORMAP_HOT,
        "jet": cv2.COLORMAP_JET,
        "plasma": cv2.COLORMAP_PLASMA,
        "magma": cv2.COLORMAP_MAGMA,
        "gray": None,  # No colormap, just grayscale
    }
    
    def __init__(
        self,
        colormap: str = "inferno",
        thermal_sensitivity: float = 0.8,
        noise_level: float = 0.02,
        edge_enhancement: float = 0.3,
        invert: bool = False,
    ):
        """
        Initialize the RGB to IR converter.
        
        Args:
            colormap: Thermal colormap ("inferno", "hot", "jet", "gray", etc.)
            thermal_sensitivity: Sensitivity factor (0.0-1.0)
                                Higher = more contrast in thermal output
            noise_level: Simulated thermal noise (0.0-0.1 recommended)
            edge_enhancement: Edge enhancement factor (0.0-1.0)
                             Simulates thermal boundaries between objects
            invert: If True, invert the thermal output (hot=dark)
        """
        self.colormap_name = colormap.lower()
        self.thermal_sensitivity = np.clip(thermal_sensitivity, 0.0, 1.0)
        self.noise_level = np.clip(noise_level, 0.0, 0.5)
        self.edge_enhancement = np.clip(edge_enhancement, 0.0, 1.0)
        self.invert = invert
        
        # Get OpenCV colormap
        self.cv_colormap = self.COLORMAP_CV.get(self.colormap_name)
        
        # Create custom iron colormap if needed
        if self.colormap_name == "iron":
            self._iron_lut = self._create_iron_colormap()
        
        # For temporal noise consistency
        self._last_noise = None
        
    def _create_iron_colormap(self) -> np.ndarray:
        """Create custom iron colormap (common in thermal cameras)."""
        lut = np.zeros((256, 1, 3), dtype=np.uint8)
        
        for i in range(256):
            # Iron colormap: dark blue → purple → red → yellow → white
            t = i / 255.0
            if t < 0.25:
                r = 0
                g = 0
                b = int(128 * (t / 0.25))
            elif t < 0.5:
                r = int(255 * ((t - 0.25) / 0.25))
                g = 0
                b = 128
            elif t < 0.75:
                r = 255
                g = int(255 * ((t - 0.5) / 0.25))
                b = int(128 * (1 - (t - 0.5) / 0.25))
            else:
                r = 255
                g = 255
                b = int(255 * ((t - 0.75) / 0.25))
            
            lut[i, 0] = [b, g, r]  # BGR format for OpenCV
        
        return lut
    
    def _extract_thermal_proxy(self, rgb_frame: np.ndarray) -> np.ndarray:
        """
        Extract thermal proxy from RGB image.
        
        Uses weighted luminance that emphasizes red channel
        (warmer colors = higher thermal signature).
        
        Args:
            rgb_frame: Input BGR image
            
        Returns:
            Grayscale thermal proxy (0-255)
        """
        # Convert to float for processing
        frame = rgb_frame.astype(np.float32)
        
        # Weighted luminance (emphasize red for thermal simulation)
        # Warm objects typically appear brighter in thermal
        b, g, r = cv2.split(frame)
        
        # Custom weights favoring red channel
        thermal = 0.3 * b + 0.3 * g + 0.4 * r
        
        # Apply sensitivity (contrast adjustment)
        mean_val = np.mean(thermal)
        thermal = mean_val + (thermal - mean_val) * (1.0 + self.thermal_sensitivity)
        
        # Clip and convert back to uint8
        thermal = np.clip(thermal, 0, 255).astype(np.uint8)
        
        return thermal
    
    def _enhance_edges(self, thermal: np.ndarray) -> np.ndarray:
        """
        Enhance edges to simulate thermal boundaries.
        
        Thermal images often show strong edges where temperature
        changes occur (e.g., object boundaries).
        
        Args:
            thermal: Grayscale thermal image
            
        Returns:
            Edge-enhanced thermal image
        """
        if self.edge_enhancement <= 0:
            return thermal
        
        # Detect edges using Sobel
        sobelx = cv2.Sobel(thermal, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(thermal, cv2.CV_64F, 0, 1, ksize=3)
        edges = np.sqrt(sobelx**2 + sobely**2)
        edges = (edges / edges.max() * 255).astype(np.uint8)
        
        # Blend edges with thermal
        enhanced = cv2.addWeighted(
            thermal, 1.0,
            edges, self.edge_enhancement,
            0
        )
        
        return enhanced
    
    def _add_thermal_noise(self, thermal: np.ndarray) -> np.ndarray:
        """
        Add simulated thermal sensor noise.
        
        Thermal cameras have characteristic noise patterns.
        
        Args:
            thermal: Grayscale thermal image
            
        Returns:
            Noisy thermal image
        """
        if self.noise_level <= 0:
            return thermal
        
        # Generate Gaussian noise
        noise = np.random.normal(
            0, 
            self.noise_level * 255, 
            thermal.shape
        ).astype(np.float32)
        
        # Add temporal consistency (partial previous noise)
        if self._last_noise is not None and self._last_noise.shape == noise.shape:
            noise = 0.7 * noise + 0.3 * self._last_noise
        self._last_noise = noise.copy()
        
        # Apply noise
        noisy = thermal.astype(np.float32) + noise
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)
        
        return noisy
    
    def _apply_colormap(self, thermal: np.ndarray) -> np.ndarray:
        """
        Apply thermal colormap to grayscale image.
        
        Args:
            thermal: Grayscale thermal image
            
        Returns:
            Colored thermal image (BGR)
        """
        # Invert if requested
        if self.invert:
            thermal = 255 - thermal
        
        # Apply colormap
        if self.colormap_name == "gray":
            # Return grayscale as BGR
            return cv2.cvtColor(thermal, cv2.COLOR_GRAY2BGR)
        elif self.colormap_name == "iron":
            # Custom iron colormap
            return cv2.LUT(cv2.cvtColor(thermal, cv2.COLOR_GRAY2BGR), self._iron_lut)
        else:
            # OpenCV built-in colormap
            return cv2.applyColorMap(thermal, self.cv_colormap)
    
    def convert(self, rgb_frame: np.ndarray) -> np.ndarray:
        """
        Convert RGB frame to simulated IR/thermal.
        
        Args:
            rgb_frame: Input BGR image from OpenCV
            
        Returns:
            Simulated thermal image (BGR format for display)
        """
        # Step 1: Extract thermal proxy from RGB
        thermal = self._extract_thermal_proxy(rgb_frame)
        
        # Step 2: Enhance edges
        thermal = self._enhance_edges(thermal)
        
        # Step 3: Add thermal noise
        thermal = self._add_thermal_noise(thermal)
        
        # Step 4: Apply colormap
        colored = self._apply_colormap(thermal)
        
        return colored
    
    def convert_grayscale(self, rgb_frame: np.ndarray) -> np.ndarray:
        """
        Convert RGB to grayscale thermal (no colormap).
        
        Useful for processing pipelines that expect grayscale.
        
        Args:
            rgb_frame: Input BGR image
            
        Returns:
            Grayscale thermal image
        """
        thermal = self._extract_thermal_proxy(rgb_frame)
        thermal = self._enhance_edges(thermal)
        thermal = self._add_thermal_noise(thermal)
        
        if self.invert:
            thermal = 255 - thermal
        
        return thermal
    
    def set_colormap(self, colormap: str) -> None:
        """Change the colormap."""
        self.colormap_name = colormap.lower()
        self.cv_colormap = self.COLORMAP_CV.get(self.colormap_name)
    
    def get_available_colormaps(self) -> list:
        """Get list of available colormaps."""
        return list(self.COLORMAP_CV.keys()) + ["iron"]


def apply_clahe_thermal(
    thermal: np.ndarray,
    clip_limit: float = 2.0,
    tile_size: Tuple[int, int] = (8, 8)
) -> np.ndarray:
    """
    Apply CLAHE to enhance thermal image contrast.
    
    CLAHE (Contrast Limited Adaptive Histogram Equalization)
    improves local contrast, useful for low-contrast thermal scenes.
    
    Args:
        thermal: Grayscale thermal image
        clip_limit: Threshold for contrast limiting
        tile_size: Size of grid for histogram equalization
        
    Returns:
        Enhanced thermal image
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    return clahe.apply(thermal)
