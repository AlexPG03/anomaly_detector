"""
Métricas de evaluación de calidad de reconstrucción.

Acá está el famoso "SSIM" que en realidad nunca fue SSIM
sino una métrica de fidelidad basada en RMSE. Ahora se llama
por su nombre real, y si querés agregar SSIM de verdad,
lo hacés sin romper nada.
"""

import numpy as np


def compute_fidelity(original: np.ndarray, reconstruction: np.ndarray) -> float:
    """
    Calcula la fidelidad de reconstrucción como 100 * (1 - RMSE).

    RMSE se calcula sobre imágenes en rango [0, 1].
    Fidelidad 100 = error 0 (perfecta), 0 = error máximo.

    Esto NO es SSIM. Es una métrica más simple y más estricta
    que castiga cada error individual por igual.
    """
    # Asegurar rango [0, 1]
    orig_f = original.astype(np.float32) / 255.0
    recon_f = reconstruction.astype(np.float32) / 255.0

    mse = np.mean(np.square(orig_f - recon_f))
    rmse = np.sqrt(mse)

    fidelity = (1.0 - rmse) * 100.0
    return float(np.clip(fidelity, 0.0, 100.0))


def compute_diff_map(original: np.ndarray, reconstruction: np.ndarray) -> np.ndarray:
    """
    Genera un mapa de diferencias normalizado entre original y reconstrucción.

    Cada píxel representa el error absoluto promedio entre los canales RGB,
    normalizado a [0, 1]. Esto se usa para el mapa de calor:
    0 = azul (sin error), 1 = rojo (error máximo).
    """
    orig_f = original.astype(np.float32) / 255.0
    recon_f = reconstruction.astype(np.float32) / 255.0

    diff = np.mean(np.abs(orig_f - recon_f), axis=2)

    # Normalización min-max
    dmin, dmax = diff.min(), diff.max()
    if dmax > dmin:
        diff = (diff - dmin) / (dmax - dmin + 1e-8)

    return diff
