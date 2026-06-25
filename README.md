# Anomaly Detector

Aplicación de escritorio para detección de anomalías en imágenes mediante un pipeline de **doble autoencoder** con TensorFlow/Keras.

## Arquitectura

```
┌─────────────────────────────────────────────────────┐
│                   presentation/                      │
│            Tkinter GUI (App, Widgets, Theme)         │
├─────────────────────────────────────────────────────┤
│                   application/                       │
│           PipelineService — orquestador              │
├─────────────────────────────────────────────────────┤
│     domain/          │      infrastructure/          │
│   Config, Entities   │   ModelLoader, ImageOps,      │
│   Interfaces (ports) │   Metrics, ModelInference     │
├──────────────────────┤──────────────────────────────┤
│   models/            │                               │
│   autoencoder/       │   ──── modelos .keras ───→    │
│   unet/              │                               │
└──────────────────────┴───────────────────────────────┘
```

Basada en **Clean Architecture**: el dominio no sabe nada de Tkinter ni de TensorFlow.

## Pipeline

1. **AE1 (Segmentación)** — Divide la imagen en parches, genera una máscara de segmentación y extrae el objeto.
2. **AE2 (Reconstrucción)** — Reconstruye el objeto recortado; la diferencia entre entrada y salida revela anomalías.
3. **Métricas** — Fidelidad (100 × (1 − RMSE normalizado)) y mapa de diferencias.
4. **Veredicto** — `Normal` (> 97), `Sospechoso` (> 90), `Anomalía` (≤ 90).

## Requisitos

- Python ≥ 3.12
- TensorFlow ≥ 2.13
- OpenCV, NumPy, Matplotlib, scikit-image, Pillow

```bash
pip install -r requirements.txt
```

## Uso

```bash
python main.py
```

Cargá los modelos `.keras` desde el panel izquierdo o dejalos en `models/autoencoder/` y `models/unet/` para que se autodetecten. Sin modelos, el pipeline corre en **modo demo** con lógica de luminancia/ruido.

## Empaquetado

Los archivos `.spec` están listos para PyInstaller:

```bash
pyinstaller main.spec
```

## Estructura

| Capa         | Responsabilidad                                   |
| ------------ | ------------------------------------------------- |
| `domain/`    | Entidades, config, puertos (interfaces abstractas) |
| `application/` | Servicio de aplicación (PipelineService)          |
| `infrastructure/` | Modelos, OpenCV, métricas, loaders              |
| `presentation/` | UI con Tkinter, widgets, theme                  |
| `models/`    | Modelos pre-entrenados (autoencoder + unet)        |
