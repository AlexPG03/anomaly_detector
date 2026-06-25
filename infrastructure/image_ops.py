"""
Operaciones de procesamiento de imágenes.

Todo lo que antes estaba en funciones _sueltas del archivo original
ahora vive acá: extracción de parches, reconstrucción de máscara,
bounding box, eliminación de fondo.

Son funciones puras — reciben arrays, devuelven arrays, sin estado global.
"""

from typing import List, Tuple

import cv2
import numpy as np

from anomaly_detector.domain.config import PipelineConfig
from anomaly_detector.domain.entities import BoundingBox


def extract_patches(
    img_rgb: np.ndarray,
    patch_size: int = 256,
    stride_ratio: float = 0.8,
) -> Tuple[List[np.ndarray], List[Tuple[int, int]], Tuple[int, int], Tuple[int, int]]:
    """
    Extrae parches con solapamiento de una imagen grande.

    El padding reflect evita bordes negros. El stride se adapta:
    si la imagen es más chica que el parche, usa 50% de solapamiento.

    Devuelve
    --------
    patches : list[np.ndarray]
    coords  : list[(y, x)] — posición de cada parche en la imagen con padding
    orig_hw : (H, W) — alto y ancho original
    pad_hw  : (Ph, Pw) — alto y ancho con padding
    """
    H, W = img_rgb.shape[:2]

    # Stride adaptativo: si la imagen es chica, más solapamiento
    if H < patch_size or W < patch_size:
        stride = patch_size // 2
    else:
        stride = int(patch_size * stride_ratio)

    # Padding reflect para que los parches cubran toda la imagen
    pad_h = (stride - H % stride) % stride
    pad_w = (stride - W % stride) % stride
    padded = np.pad(img_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    Ph, Pw = padded.shape[:2]

    patches, coords = [], []
    for y in range(0, Ph - patch_size + 1, stride):
        for x in range(0, Pw - patch_size + 1, stride):
            patches.append(padded[y : y + patch_size, x : x + patch_size])
            coords.append((y, x))

    return patches, coords, (H, W), (Ph, Pw)


def reconstruct_mask(
    masks: List[np.ndarray],
    coords: List[Tuple[int, int]],
    orig_hw: Tuple[int, int],
    padded_hw: Tuple[int, int],
    patch_size: int = 256,
) -> np.ndarray:
    """
    Combina las máscaras individuales de cada parche en una sola máscara
    usando blending gaussiano para evitar bordes de costura.

    El peso de cada píxel es mayor en el centro del parche y menor
    en los bordes, así la transición entre parches es suave.
    """
    Ph, Pw = padded_hw
    H, W = orig_hw

    accum = np.zeros((Ph, Pw), dtype=np.float32)
    count = np.zeros((Ph, Pw), dtype=np.float32)

    # Peso gaussiano 1D: 0 en bordes, 2 en centro → 2D por producto exterior
    lin = np.linspace(0, 1, patch_size)
    wx = np.minimum(lin, 1.0 - lin) * 2.0
    weight = wx[np.newaxis, :] * wx[:, np.newaxis]

    for mask, (y, x) in zip(masks, coords):
        # Asegurar tamaño correcto por si el modelo devolvió otra resolución
        m = (
            cv2.resize(mask, (patch_size, patch_size))
            if mask.shape != (patch_size, patch_size)
            else mask
        )
        accum[y : y + patch_size, x : x + patch_size] += m * weight
        count[y : y + patch_size, x : x + patch_size] += weight

    # Evitar división por cero donde ningún parche llegó
    full = accum / np.maximum(count, 1e-6)

    # Recortar al tamaño original (sacar el padding)
    return full[:H, :W]


def find_largest_bbox(mask_bin: np.ndarray) -> BoundingBox | None:
    """
    Encuentra el bounding box del componente conectado más grande
    en la máscara binaria.

    Si no hay ningún componente (máscara vacía), devuelve None.
    """
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_bin.astype(np.uint8), connectivity=8
    )

    if n_labels <= 1:
        return None

    # stats[0] es el fondo, arrancamos desde 1
    best_idx = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    x = stats[best_idx, cv2.CC_STAT_LEFT]
    y = stats[best_idx, cv2.CC_STAT_TOP]
    w = stats[best_idx, cv2.CC_STAT_WIDTH]
    h = stats[best_idx, cv2.CC_STAT_HEIGHT]

    return BoundingBox.from_xywh(x, y, w, h)


def square_bbox(bbox: BoundingBox, img_w: int, img_h: int) -> BoundingBox:
    """
    Convierte un bbox rectangular en uno cuadrado mínimo que lo contenga,
    centrado en el mismo punto y recortado a los bordes de la imagen.

    Esto evita deformaciones al redimensionar.
    """
    side = max(bbox.width, bbox.height)
    cx = bbox.x1 + bbox.width // 2
    cy = bbox.y1 + bbox.height // 2

    x1 = max(0, cx - side // 2)
    y1 = max(0, cy - side // 2)
    x2 = min(img_w, x1 + side)
    y2 = min(img_h, y1 + side)

    # Ajustar si el recorte no tiene el lado completo
    x1 = max(0, x2 - side)
    y1 = max(0, y2 - side)

    return BoundingBox(x1, y1, x2, y2)


def remove_background(
    crop_rgb: np.ndarray, crop_mask: np.ndarray, border_size: int = 10
) -> np.ndarray:
    """
    Elimina el fondo de un recorte usando la máscara como canal alpha.

    1. Redimensiona la máscara al tamaño exacto del recorte
    2. Aplica blur para bordes suaves
    3. Multiplica píxel a píxel
    4. Agrega un borde negro alrededor (evita que el objeto quede pegado al borde)

    Devuelve la imagen sin fondo con borde negro, RGB uint8.
    """
    alpha = cv2.resize(crop_mask, (crop_rgb.shape[1], crop_rgb.shape[0]))
    alpha = cv2.GaussianBlur(alpha, (7, 7), 2)
    alpha = np.clip(alpha, 0.0, 1.0)

    foreground = (crop_rgb.astype(np.float32) * alpha[:, :, np.newaxis]).astype(np.uint8)

    # Borde negro para que AE2 no tenga que aprender bordes duros
    return cv2.copyMakeBorder(
        foreground,
        top=border_size,
        bottom=border_size,
        left=border_size,
        right=border_size,
        borderType=cv2.BORDER_CONSTANT,
        value=[0, 0, 0],
    )
