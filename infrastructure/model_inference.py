"""
Implementaciones concretas de los puertos SegmenterPort y ReconstructorPort.

Dos sabores:
  - Real: usa modelos TensorFlow/Keras cargados desde archivo
  - Dummy: funciones heurísticas para测试/desarrollo sin modelos reales

El pipeline nunca sabe cuál está usando — solo conoce la interfaz.
"""

from typing import List, Optional

import cv2
import numpy as np

from anomaly_detector.domain.interfaces import SegmenterPort, ReconstructorPort
from anomaly_detector.infrastructure.model_loader import load_keras_model


class RealSegmenter(SegmenterPort):
    """
    Segmentador real que usa un modelo TensorFlow/Keras.

    El modelo recibe parches RGB normalizados a [0,1] y
    devuelve máscaras en el mismo rango.
    """

    def __init__(self, model_path: str, batch_size: int = 8):
        self._model = load_keras_model(model_path)
        self._batch_size = batch_size

    def segment_patches(self, patches: List[np.ndarray]) -> List[np.ndarray]:
        # Preparar lote completo para inferencia eficiente
        batch = np.stack(patches, axis=0).astype(np.float32) / 255.0
        out = self._model.predict(batch, batch_size=self._batch_size, verbose=0)

        # Normalizar salida: (N, H, W, 1) → (N, H, W)
        out = np.squeeze(out, axis=-1) if out.ndim == 4 and out.shape[-1] == 1 else out
        if out.ndim == 4:
            out = out[..., 0]

        return [out[i].astype(np.float32) for i in range(len(patches))]


class RealReconstructor(ReconstructorPort):
    """
    Reconstructor real que usa un modelo TensorFlow/Keras.

    El modelo recibe una imagen 256×256 RGB normalizada a [0,1]
    y devuelve la reconstrucción.
    """

    def __init__(self, model_path: str):
        self._model = load_keras_model(model_path)

    def reconstruct(self, image: np.ndarray) -> np.ndarray:
        x = image.astype(np.float32) / 255.0
        x = np.expand_dims(x, axis=0)  # (1, 256, 256, 3)

        out = self._model.predict(x, verbose=0)
        out = np.squeeze(out)  # (256, 256, 3) o (256, 256)

        # Si es máscara monocanal, replicar a 3 canales
        if out.ndim == 2:
            out = np.stack([out] * 3, axis=-1)

        # Escalar si el modelo devolvió [0, 1]
        if out.max() <= 1.0:
            out = out * 255.0

        return np.clip(out, 0, 255).astype(np.uint8)


class DummySegmenter(SegmenterPort):

    @property
    def is_dummy(self) -> bool:
        return True

    def segment_patches(self, patches: List[np.ndarray]) -> List[np.ndarray]:
        masks = []
        for patch in patches:
            gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            blurred = cv2.GaussianBlur(gray, (21, 21), 0)
            mask = (blurred > blurred.mean()).astype(np.float32)
            masks.append(mask)
        return masks


class DummyReconstructor(ReconstructorPort):

    @property
    def is_dummy(self) -> bool:
        return True

    def reconstruct(self, image: np.ndarray) -> np.ndarray:
        noise = np.random.normal(0, 8, image.shape).astype(np.float32)
        out = image.astype(np.float32) + noise
        return np.clip(out, 0, 255).astype(np.uint8)
