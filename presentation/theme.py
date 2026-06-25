"""
Paleta de colores del tema oscuro.

Extraída del archivo original, ahora en un solo lugar
para que cualquier widget pueda importarla sin repetir códigos hex.
"""

# Fondos
BG = "#0d0f14"
BG2 = "#13161e"
BG3 = "#1a1d28"
CARD = "#1e2130"

# Acentos
ACCENT = "#00e5ff"
ACCENT2 = "#7c4dff"

# Semánticos
SUCCESS = "#00e676"
WARNING = "#ffea00"
ERROR = "#ff1744"

# Texto
TEXT = "#e8eaf6"
TEXT_DIM = "#6b7280"
BORDER = "#2a2d3e"

# Mapa de colores para veredictos
VERDICT_COLORS = {
    "Normal": SUCCESS,
    "Sospechoso": WARNING,
    "Anomalía": ERROR,
}
