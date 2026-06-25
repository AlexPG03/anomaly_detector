"""
Servicio de aplicación que orquesta el pipeline completo.

Esta es la clase que coordina todo: carga la imagen, la parte en parches,
corre los modelos, calcula métricas, y devuelve un PipelineResult tipado.

No sabe nada de Tkinter, no sabe nada de matplotlib.
Solo orquesta.
"""

from pathlib import Path

import cv2
import numpy as np

from anomaly_detector.domain.config import PipelineConfig, Verdict
from anomaly_detector.domain.entities import BoundingBox, PipelineResult
from anomaly_detector.domain.interfaces import SegmenterPort, ReconstructorPort
from anomaly_detector.infrastructure.image_ops import (
    extract_patches,
    find_largest_bbox,
    reconstruct_mask,
    remove_background,
    square_bbox,
)
from anomaly_detector.infrastructure.metrics import compute_diff_map, compute_fidelity


class PipelineService:
    """
    Orquestador del pipeline de detección de anomalías.

    Recibe:
      - config:  PipelineConfig con thresholds, tamaños, etc.
      - segmenter:  SegmenterPort (real o dummy)
      - reconstructor: ReconstructorPort (real o dummy)

    Uso:
      service = PipelineService(config, segmenter, reconstructor)
      result = service.run("ruta/a/imagen.jpg")
    """

    def __init__(
        self,
        config: PipelineConfig,
        segmenter: SegmenterPort,
        reconstructor: ReconstructorPort,
    ):
        self._config = config
        self._segmenter = segmenter
        self._reconstructor = reconstructor

    def run(self, image_path: str) -> PipelineResult:
        # ── 1. Cargar imagen ──────────────────────────────────────
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise FileNotFoundError(f"No se pudo cargar la imagen: {image_path}")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_h, img_w = img_rgb.shape[:2]

        # ── 2. Extraer parches y segmentar (AE1) ──────────────────
        cfg = self._config
        patches, coords, orig_hw, pad_hw = extract_patches(
            img_rgb,
            patch_size=cfg.patch_size,
            stride_ratio=cfg.stride_ratio,
        )
        masks = self._segmenter.segment_patches(patches)

        # ── 3. Reconstruir máscara completa ───────────────────────
        full_mask = reconstruct_mask(
            masks, coords, orig_hw, pad_hw, patch_size=cfg.patch_size
        )
        mask_bin = (full_mask > cfg.mask_threshold).astype(np.uint8)

        # ── 4. Bounding box ────────────────────────────────────────
        bbox = find_largest_bbox(mask_bin)

        if bbox is None:
            # Sin detección: usar toda la imagen
            bbox = BoundingBox(0, 0, img_w, img_h)

        sq_bbox = square_bbox(bbox, img_w, img_h)

        # ── 5. Recortar y eliminar fondo ──────────────────────────
        crop_rgb = img_rgb[sq_bbox.y1 : sq_bbox.y2, sq_bbox.x1 : sq_bbox.x2]
        crop_mask = full_mask[sq_bbox.y1 : sq_bbox.y2, sq_bbox.x1 : sq_bbox.x2]

        foreground = remove_background(crop_rgb, crop_mask, border_size=cfg.border_size)

        # ── 6. Redimensionar a tamaño final ────────────────────────
        inp_256 = cv2.resize(
            foreground,
            (cfg.final_size, cfg.final_size),
            interpolation=cv2.INTER_AREA,
        )

        # ── 7. Reconstruir (AE2) ──────────────────────────────────
        recon_256 = self._reconstructor.reconstruct(inp_256)

        # ── 8. Métricas ────────────────────────────────────────────
        fidelity = compute_fidelity(inp_256, recon_256)
        diff_map = compute_diff_map(inp_256, recon_256)
        verdict = cfg.thresholds.classify(fidelity)

        return PipelineResult(
            image_path=image_path,
            verdict=verdict,
            fidelity=fidelity,
            input_256=inp_256,
            recon_256=recon_256,
            full_mask=full_mask,
            diff_map=diff_map,
            orig_rgb=img_rgb,
            bbox=sq_bbox,
            heatmap=np.zeros((1, 1, 3), dtype=np.uint8),  # placeholder, lo llena la UI
            ae1_loaded=not self._segmenter.is_dummy,
            ae2_loaded=not self._reconstructor.is_dummy,
        )
