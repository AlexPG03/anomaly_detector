"""
Configuración centralizada del pipeline de detección de anomalías.

Toda constante o umbral que antes estaba hardcodeada en el monolito
ahora vive acá. Se puede cambiar desde un solo lugar, o incluso cargar
desde JSON/YAML si hace falta en el futuro.
"""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class Verdict(Enum):
    """
    Veredicto de una imagen procesada.
    Antes era un string mágico; ahora es un enum con todas las de la ley.
    """
    NORMAL = "Normal"
    SUSPICIOUS = "Sospechoso"
    ANOMALY = "Anomalía"


@dataclass(frozen=True)
class VerdictThresholds:
    """
    Los valores de fidelidad que separan cada categoría.
    Antes eran dos constantes globales SSIM_NORMAL y SSIM_SUSPICIOUS
    que nadie sabía de dónde venían.
    """
    normal_min: float = 97.0
    suspicious_min: float = 90.0

    def classify(self, fidelity: float) -> Verdict:
        if fidelity > self.normal_min:
            return Verdict.NORMAL
        if fidelity > self.suspicious_min:
            return Verdict.SUSPICIOUS
        return Verdict.ANOMALY


@dataclass
class PipelineConfig:
    """
    Toda la configuración que necesita el pipeline para correr.
    Crear una instancia con defaults y sobreescribir lo que haga falta.

    Esto reemplaza las ~10 constantes globales dispersas por el archivo original.
    """
    patch_size: int = 256
    final_size: int = 256
    mask_threshold: float = 0.50
    batch_size: int = 8
    stride_ratio: float = 0.8
    border_size: int = 10

    thresholds: VerdictThresholds = field(default_factory=VerdictThresholds)

    # Extensiones de imagen aceptadas
    supported_extensions: set = field(
        default_factory=lambda: {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
    )

    # Rutas de búsqueda automática de modelos
    ae1_search_dirs: tuple = ("models/autoencoder",)
    ae2_search_dirs: tuple = ("models/unet",)

    # Normalización — la UI fantasma ahora vive o muere acá
    # Actualmente el pipeline usa ÷255 fijo; si querés cambiar la normalización,
    # pasás otro valor y el pipeline lo usa. No más UI que no hace nada.
    normalization: str = "0_1"  # "0_1", "neg1_1", "imagenet"


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
