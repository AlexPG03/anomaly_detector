"""
Puertos (interfaces) que el dominio necesita.

El dominio define QUÉ necesita, la infraestructura implementa CÓMO.
Esto es lo que nos permite intercambiar modelos reales por dummy
sin tocar una línea del pipeline.
"""

from abc import ABC, abstractmethod
from typing import List

import numpy as np


class SegmenterPort(ABC):
    """
    Puerto para el modelo de segmentación (AE1).

    Recibe parches de imagen y devuelve máscaras que indican
    dónde está el objeto de interés en cada parche.
    """

    @property
    def is_dummy(self) -> bool:
        return False

    @abstractmethod
    def segment_patches(self, patches: List[np.ndarray]) -> List[np.ndarray]:
        ...


class ReconstructorPort(ABC):
    """
    Puerto para el modelo de reconstrucción (AE2).

    Recibe una imagen procesada y devuelve su reconstrucción.
    La diferencia entre entrada y salida es la anomalía.
    """

    @property
    def is_dummy(self) -> bool:
        return False

    @abstractmethod
    def reconstruct(self, image: np.ndarray) -> np.ndarray:
        ...
