"""
Carga diferida de modelos TensorFlow/Keras.

TensorFlow es pesado de importar, así que lo hacemos lazy:
no se importa hasta que realmente se necesita cargar un modelo.

La búsqueda automática busca .keras, .h5 y SavedModel
en las carpetas configuradas.
"""

from pathlib import Path
from typing import Optional

# Referencia global lazy a tensorflow
_tf = None


def _get_tf():
    """Importa tensorflow una sola vez, silenciando logs verbosos."""
    global _tf
    if _tf is None:
        import tensorflow as tf
        tf.get_logger().setLevel("ERROR")
        _tf = tf
    return _tf


def _find_project_root() -> Path:
    """
    Camina hacia arriba desde este archivo hasta encontrar
    pyproject.toml o .git — así funciona desde cualquier lugar
    del árbol, incluso si movemos la carpeta.
    """
    current = Path(__file__).resolve().parent
    for _ in range(15):  # safety: nunca más de 15 niveles
        if any((current / marker).exists() for marker in ("pyproject.toml", ".git", "setup.py")):
            return current
        current = current.parent
    # fallback: el directorio de trabajo actual
    return Path.cwd()


# Se resuelve una sola vez al importar el módulo
_PROJECT_ROOT = _find_project_root()


def find_model_file(search_dirs: tuple[str, ...]) -> Optional[str]:
    """
    Busca el primer archivo .keras / .h5 / SavedModel
    en las carpetas indicadas, relativas a la raíz del proyecto.
    """
    for rel_dir in search_dirs:
        folder = _PROJECT_ROOT / rel_dir
        if not folder.exists():
            continue

        # Primero archivos .keras y .h5
        for ext in (".keras", ".h5"):
            hits = sorted(folder.glob(f"*{ext}"))
            if hits:
                return str(hits[0])

        # Después SavedModel (carpeta con saved_model.pb adentro)
        for item in sorted(folder.iterdir()):
            if item.is_dir() and (item / "saved_model.pb").exists():
                return str(item)

    return None


def load_keras_model(path: str):
    """
    Carga un modelo .keras / .h5 / SavedModel sin compilarlo
    (compile=False ahorra memoria y tiempo cuando solo inferimos).
    """
    tf = _get_tf()
    return tf.keras.models.load_model(path, compile=False)
