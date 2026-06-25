"""
Entidades del dominio.

Tipos fuertemente tipados para los datos que viajan por el pipeline.
Nada de diccionarios mágicos con strings como claves — eso muere acá.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from anomaly_detector.domain.config import Verdict


@dataclass
class BoundingBox:
    """Representa un bounding box en píxeles, con coordenadas enteras."""
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return self.width * self.height

    @classmethod
    def from_xywh(cls, x: int, y: int, w: int, h: int) -> "BoundingBox":
        return cls(x, y, x + w, y + h)


@dataclass
class PipelineResult:
    """
    Resultado completo de procesar una imagen.

    Cada campo tiene un tipo concreto y un nombre que dice exactamente qué es.
    Nada de result["ssim"] cuando en realidad es fidelidad basada en RMSE.
    """
    # Metadata
    image_path: str
    verdict: Verdict

    # Métricas — el nombre refleja lo que realmente es
    fidelity: float  # antes era 'ssim', pero calcula 100 * (1 - RMSE)

    # Imágenes intermedias (numpy arrays, siempre RGB uint8)
    input_256: np.ndarray      # entrada a AE2 (256x256, recortada + sin fondo)
    recon_256: np.ndarray      # salida de AE2 (256x256)
    full_mask: np.ndarray      # máscara completa (float32, [0,1])
    diff_map: np.ndarray       # mapa de error normalizado (float32, [0,1])
    orig_rgb: np.ndarray       # imagen original completa

    # Bounding box del objeto detectado
    bbox: BoundingBox

    # Mapa de calor renderizado para la UI
    heatmap: np.ndarray        # numpy RGB uint8 con la figura de matplotlib

    # Estado de los modelos usados
    ae1_loaded: bool
    ae2_loaded: bool

    @property
    def filename(self) -> str:
        return Path(self.image_path).name
