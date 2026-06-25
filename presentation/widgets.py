"""
Widgets reutilizables de la UI.

Componentes chicos y específicos que se usan en la ventana principal:
  - ToolTip: tooltip flotante para cualquier widget
  - StatusBar: barra inferior de estado
  - ModelIndicator: indicador de carga de modelo con punto de color
  - ResultCard: tarjeta de resultado en la lista de batch
"""

from pathlib import Path

import tkinter as tk

from anomaly_detector.presentation.theme import *


class ToolTip:
    """Tooltip que aparece al pasar el mouse sobre un widget."""

    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tip_window = None
        widget.bind("<Enter>", self._show)
        widget.bind("<Leave>", self._hide)

    def _show(self, event=None):
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.tip_window = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        tk.Label(
            tw,
            text=self.text,
            bg=CARD,
            fg=TEXT,
            font=("Consolas", 9),
            relief="flat",
            padx=6,
            pady=4,
        ).pack()

    def _hide(self, event=None):
        if self.tip_window:
            self.tip_window.destroy()
            self.tip_window = None


class StatusBar(tk.Frame):
    """Barra de estado inferior con mensaje y badge de versión."""

    def __init__(self, parent):
        super().__init__(parent, bg=BG2, height=28)
        self.pack_propagate(False)

        self._label = tk.Label(
            self,
            text="Listo — cargá modelos .keras para empezar",
            bg=BG2,
            fg=TEXT_DIM,
            font=("Consolas", 9),
            anchor="w",
        )
        self._label.pack(side="left", padx=10)

        self._badge = tk.Label(
            self,
            text="TensorFlow / Keras",
            bg=BG2,
            fg=ACCENT2,
            font=("Consolas", 9),
            anchor="e",
        )
        self._badge.pack(side="right", padx=10)

    def set(self, message, color=TEXT_DIM):
        self._label.config(text=message, fg=color)
        self._label.update_idletasks()


class ModelIndicator(tk.Frame):
    """
    Indicador visual de estado de un modelo cargado.
    Muestra un punto de color + nombre del archivo.
    """

    def __init__(self, parent, label=""):
        super().__init__(parent, bg=BG2)

        self._dot = tk.Label(
            self, text="●", bg=BG2, fg=TEXT_DIM, font=("Consolas", 12)
        )
        self._dot.pack(side="left", padx=(0, 4))

        self._label = tk.Label(
            self,
            text=f"{label}: —",
            bg=BG2,
            fg=TEXT_DIM,
            font=("Consolas", 8),
            anchor="w",
        )
        self._label.pack(side="left", fill="x", expand=True)

    def set_loaded(self, filename):
        self._dot.config(fg=SUCCESS)
        self._label.config(fg=SUCCESS, text=f"✓ {filename}")

    def set_error(self, message="error"):
        self._dot.config(fg=ERROR)
        self._label.config(fg=ERROR, text=f"✗ {message}")

    def set_demo(self):
        self._dot.config(fg=WARNING)
        self._label.config(fg=WARNING, text="▸ modo demo (sin modelo)")


class ResultCard(tk.Frame):
    """
    Tarjeta en la lista de resultados batch.
    Muestra nombre de archivo, fidelidad numérica y badge de veredicto.
    Haciendo clic se navega al resultado en el visor.
    """

    def __init__(self, parent, result, on_click):
        super().__init__(parent, bg=CARD, relief="flat", cursor="hand2")

        filename = Path(result.image_path).name
        verdict = result.verdict
        color = VERDICT_COLORS.get(verdict.value, TEXT_DIM)

        # Fila interna para que el hover funcione bien
        inner = tk.Frame(self, bg=CARD, cursor="hand2")
        inner.pack(fill="x", padx=10, pady=6)

        tk.Label(
            inner,
            text=filename,
            bg=CARD,
            fg=TEXT,
            font=("Consolas", 10),
            anchor="w",
            cursor="hand2",
        ).pack(side="left")

        tk.Label(
            inner,
            text=f"{result.fidelity:.4f}",
            bg=CARD,
            fg=color,
            font=("Consolas", 10, "bold"),
            cursor="hand2",
        ).pack(side="right", padx=(6, 0))

        tk.Label(
            inner,
            text=verdict.value,
            bg=color,
            fg=BG,
            font=("Consolas", 8, "bold"),
            padx=5,
            cursor="hand2",
        ).pack(side="right")

        # Vincular clic y hover a todos los hijos
        for widget in [self, inner] + inner.winfo_children():
            widget.bind("<Button-1>", lambda e, r=result: on_click(r))
            widget.bind("<Enter>", lambda e: self.config(bg="#252839"))
            widget.bind("<Leave>", lambda e: self.config(bg=CARD))
