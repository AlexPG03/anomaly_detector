"""
Ventana principal de la aplicación.

Esta es la clase App que maneja toda la UI con Tkinter.
Usa los servicios de la capa de aplicación para correr el pipeline
y los widgets de presentation/widgets para componentes reutilizables.

La comunicación con el hilo worker sigue siendo vía queue.Queue,
que es el patrón correcto para Tkinter + threads.
"""

import csv
import queue
import threading
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from anomaly_detector.application.pipeline import PipelineService
from anomaly_detector.domain.config import PipelineConfig
from anomaly_detector.domain.entities import PipelineResult
from anomaly_detector.infrastructure.model_inference import (
    DummyReconstructor,
    DummySegmenter,
    RealReconstructor,
    RealSegmenter,
)
from anomaly_detector.infrastructure.model_loader import find_model_file
from anomaly_detector.presentation.theme import *
from anomaly_detector.presentation.widgets import (
    ModelIndicator,
    ResultCard,
    StatusBar,
    ToolTip,
)


class App(tk.Tk):
    """Ventana principal de Anomaly Detector."""

    def __init__(self):
        super().__init__()
        self.title("Anomaly Detector — Dual Autoencoder (TF/Keras)")
        self.configure(bg=BG)
        self.geometry("1300x840")
        self.minsize(960, 640)

        # ── Estado interno ────────────────────────────────────────
        self._queue = queue.Queue()
        self._results: list[PipelineResult] = []
        self._file_list: list[str] = []
        self._running = False
        self._stop_flag = threading.Event()
        self._progress = tk.IntVar(value=0)
        self._session_id = 0

        # Servicio de pipeline (se configura cuando se cargan los modelos)
        self._config = PipelineConfig()
        self._segmenter = DummySegmenter()
        self._reconstructor = DummyReconstructor()
        self._pipeline: Optional[PipelineService] = None
        self._rebuild_pipeline()

        # ── Construir UI ─────────────────────────────────────────-
        self._build_ui()
        self._poll()

        # Precargar TF en segundo plano (no bloquear la ventana)
        threading.Thread(target=self._init_backend, daemon=True).start()

    # ──────────────────────── INICIALIZACIÓN ─────────────────────

    def _rebuild_pipeline(self):
        """Recrea el servicio de pipeline con los modelos actuales."""
        self._pipeline = PipelineService(self._config, self._segmenter, self._reconstructor)

    def _init_backend(self):
        """Carga TensorFlow y busca modelos automáticamente."""
        try:
            # Forzar import de TF para verificar que está instalado
            from anomaly_detector.infrastructure.model_loader import _get_tf
            tf = _get_tf()
            version = tf.__version__

            self._queue.put(("tf_ready", version))
            self._queue.put(("status", "Buscando modelos en carpetas predefinidas…"))
            self._autoload_models()

        except Exception as e:
            self._queue.put(("tf_error", str(e)))

    def _autoload_models(self):
        """Busca y carga AE1 y AE2 desde las carpetas de configuración."""
        # AE1 — Segmentación
        model_path = find_model_file(self._config.ae1_search_dirs)
        if model_path is not None:
            try:
                self._segmenter = RealSegmenter(model_path, batch_size=self._config.batch_size)
                self._rebuild_pipeline()
                self._queue.put(("ae1_loaded", Path(model_path).name))
            except Exception as e:
                self._queue.put(("ae1_error", str(e)))
        else:
            self._queue.put(("ae1_missing", self._config.ae1_search_dirs))

        # AE2 — Reconstrucción
        model_path = find_model_file(self._config.ae2_search_dirs)
        if model_path is not None:
            try:
                self._reconstructor = RealReconstructor(model_path)
                self._rebuild_pipeline()
                self._queue.put(("ae2_loaded", Path(model_path).name))
            except Exception as e:
                self._queue.put(("ae2_error", str(e)))
        else:
            self._queue.put(("ae2_missing", self._config.ae2_search_dirs))

    # ──────────────────────── UI ─────────────────────────────────

    def _build_ui(self):
        self._build_topbar()

        paned = tk.PanedWindow(
            self, orient="horizontal", bg=BG,
            sashwidth=6, sashpad=0, sashrelief="flat",
        )
        paned.pack(fill="both", expand=True)
        paned.add(self._build_left_panel(paned), minsize=330)
        paned.add(self._build_right_panel(paned), minsize=600)

        self._statusbar = StatusBar(self)
        self._statusbar.pack(fill="x", side="bottom")

    def _build_topbar(self):
        bar = tk.Frame(self, bg=BG2, height=56)
        bar.pack(fill="x")
        bar.pack_propagate(False)

        tk.Label(bar, text="⬡", bg=BG2, fg=ACCENT, font=("Consolas", 24)).pack(
            side="left", padx=(14, 4)
        )
        tk.Label(
            bar, text="Anomaly Detector", bg=BG2, fg=TEXT,
            font=("Consolas", 17, "bold"),
        ).pack(side="left")
        tk.Label(
            bar,
            text="Dual Autoencoder  ·  TensorFlow/Keras",
            bg=BG2, fg=TEXT_DIM, font=("Consolas", 10),
        ).pack(side="left", padx=12)

        self._tf_badge = tk.Label(
            bar,
            text=" TF … ",
            bg=BG3, fg=TEXT_DIM, font=("Consolas", 9, "bold"), padx=8,
        )
        self._tf_badge.pack(side="right", padx=14)

    def _build_left_panel(self, parent):
        frame = tk.Frame(parent, bg=BG2)

        # ── Modelos ──────────────────────────────────────────────
        self._section_label(frame, "MODELOS  .keras")

        for label_text, load_callback, attr_name in [
            ("AE1 — Segmentación  (236×236)", self._load_ae1, "_ind1"),
            ("AE2 — Reconstrucción (256×256)", self._load_ae2, "_ind2"),
        ]:
            group = tk.Frame(frame, bg=BG2)
            group.pack(fill="x", padx=12, pady=(0, 8))

            header = tk.Frame(group, bg=BG2)
            header.pack(fill="x")
            tk.Label(header, text=label_text, bg=BG2, fg=TEXT_DIM, font=("Consolas", 9)).pack(
                side="left"
            )
            self._make_button(header, "Cargar", load_callback, small=True).pack(side="right")

            indicator = ModelIndicator(group, "")
            indicator.pack(fill="x", pady=(2, 0))
            indicator.set_demo()
            setattr(self, attr_name, indicator)

        # Info de modo demo
        tk.Label(
            frame,
            text="  Sin modelos: se usa lógica demo (luminancia / ruido)",
            bg=BG2, fg=TEXT_DIM, font=("Consolas", 8), anchor="w",
        ).pack(fill="x", padx=12, pady=(0, 4))

        # ── Umbrales (informativos) ──────────────────────────────
        self._section_label(frame, "UMBRALES DE FIDELIDAD")
        info_frame = tk.Frame(frame, bg=BG3, padx=10, pady=8)
        info_frame.pack(fill="x", padx=12, pady=(0, 8))

        thresholds = self._config.thresholds
        for label, condition, color in [
            ("✓ Normal", f"> {thresholds.normal_min}", SUCCESS),
            ("⚠ Sospechoso", f"> {thresholds.suspicious_min}", WARNING),
            ("✗ Anomalía", f"≤ {thresholds.suspicious_min}", ERROR),
        ]:
            row = tk.Frame(info_frame, bg=BG3)
            row.pack(fill="x", pady=1)
            tk.Label(
                row, text=label, bg=BG3, fg=color,
                font=("Consolas", 9, "bold"), width=16, anchor="w",
            ).pack(side="left")
            tk.Label(
                row, text=condition, bg=BG3, fg=TEXT_DIM, font=("Consolas", 9),
            ).pack(side="left")

        # ── Archivos ─────────────────────────────────────────────
        self._section_label(frame, "ARCHIVOS DE ENTRADA")

        button_row = tk.Frame(frame, bg=BG2)
        button_row.pack(fill="x", padx=12, pady=(0, 4))
        self._make_button(button_row, "＋ Archivos", self._add_files).pack(
            side="left", padx=(0, 5)
        )
        self._make_button(button_row, "📁 Carpeta", self._add_folder).pack(
            side="left", padx=(0, 5)
        )
        self._make_button(button_row, "✕ Limpiar", self._clear_files, danger=True).pack(
            side="right"
        )

        self._file_count_label = tk.Label(
            frame, text="0 archivos", bg=BG2, fg=TEXT_DIM, font=("Consolas", 8),
        )
        self._file_count_label.pack(anchor="w", padx=14, pady=(0, 2))

        # Lista de archivos con scroll
        list_frame = tk.Frame(frame, bg=BG3)
        list_frame.pack(fill="both", expand=True, padx=12, pady=(0, 6))
        scrollbar = tk.Scrollbar(list_frame, bg=BG3, troughcolor=BG3)
        scrollbar.pack(side="right", fill="y")

        self._filebox = tk.Listbox(
            list_frame,
            bg=BG3, fg=TEXT_DIM, font=("Consolas", 8),
            relief="flat", selectbackground=ACCENT2, selectforeground=TEXT,
            borderwidth=0, highlightthickness=0,
            yscrollcommand=scrollbar.set,
        )
        self._filebox.pack(fill="both", expand=True, padx=4, pady=4)
        scrollbar.config(command=self._filebox.yview)
        self._filebox.bind("<Double-Button-1>", lambda e: self._run_selected())

        # ── Procesamiento ────────────────────────────────────────
        self._section_label(frame, "PROCESAMIENTO")

        # Botón PREDECIR prominente
        predict_row = tk.Frame(frame, bg=BG2)
        predict_row.pack(fill="x", padx=12, pady=(0, 6))
        predict_btn = tk.Button(
            predict_row,
            text="⚡  PREDECIR  (foto seleccionada)",
            command=self._run_selected,
            bg=ACCENT, fg=BG,
            activebackground=ACCENT2, activeforeground=TEXT,
            relief="flat",
            font=("Consolas", 11, "bold"),
            padx=12, pady=8,
            cursor="hand2", borderwidth=0,
        )
        predict_btn.pack(fill="x")
        predict_btn.bind("<Enter>", lambda e: predict_btn.config(bg=ACCENT2, fg=TEXT))
        predict_btn.bind("<Leave>", lambda e: predict_btn.config(bg=ACCENT, fg=BG))
        ToolTip(predict_btn, "Clic o doble clic en un archivo para predecir")

        # Botones secundarios
        button_row2 = tk.Frame(frame, bg=BG2)
        button_row2.pack(fill="x", padx=12, pady=(0, 4))
        self._run1_btn = self._make_button(button_row2, "▶ Seleccionado", self._run_selected)
        self._run1_btn.pack(side="left", padx=(0, 5))
        self._runall_btn = self._make_button(
            button_row2, "▶▶ Lote completo", self._run_all, accent=True
        )
        self._runall_btn.pack(side="left")
        self._stop_btn = self._make_button(button_row2, "■ Stop", self._stop, danger=True)
        self._stop_btn.pack(side="right")
        self._stop_btn.config(state="disabled")

        # Barra de progreso
        self._progress_bar = ttk.Progressbar(
            frame,
            variable=self._progress, maximum=100,
            mode="determinate", style="Accent.Horizontal.TProgressbar",
        )
        self._progress_bar.pack(fill="x", padx=12, pady=(0, 3))
        self._progress_label = tk.Label(
            frame, text="", bg=BG2, fg=TEXT_DIM, font=("Consolas", 8),
        )
        self._progress_label.pack(anchor="w", padx=14)

        return frame

    def _build_right_panel(self, parent):
        frame = tk.Frame(parent, bg=BG)

        self._notebook = ttk.Notebook(frame, style="Dark.TNotebook")
        self._notebook.pack(fill="both", expand=True, padx=8, pady=8)

        # ── Tab 1: Visor de resultado ────────────────────────────
        view_tab = tk.Frame(self._notebook, bg=BG)
        self._notebook.add(view_tab, text="  🔬 Visor de Resultado  ")

        # Badge superior con fidelidad
        self._fidelity_label = tk.Label(
            view_tab,
            text="Cargá modelos y archivos, luego ejecutá el pipeline",
            bg=BG, fg=TEXT_DIM, font=("Consolas", 11, "bold"),
        )
        self._fidelity_label.pack(pady=(6, 4))

        # Grid 2×2 de imágenes
        grid = tk.Frame(view_tab, bg=BG)
        grid.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        panel_meta = [
            ("Original", "_panel_orig"),
            ("Entrada AE2  (256²)", "_panel_inp"),
            ("Salida AE2  (256²)", "_panel_rec"),
            ("Mapa de Diferencias", "_panel_diff"),
        ]
        self._panel_labels = {}

        for idx, (title, attr) in enumerate(panel_meta):
            row, col = divmod(idx, 2)
            cell = tk.Frame(grid, bg=BG2, relief="flat")
            cell.grid(row=row, column=col, sticky="nsew", padx=4, pady=4)
            grid.grid_rowconfigure(row, weight=1)
            grid.grid_columnconfigure(col, weight=1)

            tk.Label(
                cell,
                text=title, bg=BG2, fg=ACCENT2,
                font=("Consolas", 9, "bold"), anchor="w", padx=6, pady=3,
            ).pack(fill="x")

            placeholder = "—" if idx > 0 else "Sin imagen"
            img_label = tk.Label(
                cell,
                bg=BG3, text=placeholder, fg=TEXT_DIM,
                font=("Consolas", 9), cursor="hand2",
            )
            img_label.pack(fill="both", expand=True, padx=4, pady=(0, 4))
            setattr(self, attr + "_lbl", img_label)
            self._panel_labels[attr] = img_label

        self._heatmap_lbl = self._panel_labels["_panel_orig"]

        # ── Tab 2: Resultados batch ──────────────────────────────
        results_tab = tk.Frame(self._notebook, bg=BG)
        self._notebook.add(results_tab, text="  📊 Resultados Batch  ")

        # Encabezados
        header = tk.Frame(results_tab, bg=BG2, height=38)
        header.pack(fill="x")
        header.pack_propagate(False)
        for text, side in [("Archivo", "left"), ("Estado / Fidelidad", "right")]:
            tk.Label(
                header, text=text, bg=BG2, fg=TEXT_DIM, font=("Consolas", 9),
            ).pack(side=side, padx=14, pady=9)

        # Canvas con scroll para las tarjetas de resultado
        self._results_canvas = tk.Canvas(results_tab, bg=BG, highlightthickness=0)
        scrollbar_v = tk.Scrollbar(
            results_tab, orient="vertical", command=self._results_canvas.yview
        )
        self._results_canvas.configure(yscrollcommand=scrollbar_v.set)
        scrollbar_v.pack(side="right", fill="y")
        self._results_canvas.pack(fill="both", expand=True)

        self._results_inner = tk.Frame(self._results_canvas, bg=BG)
        self._results_canvas.create_window(
            (0, 0), window=self._results_inner, anchor="nw", tags="inner",
        )
        self._results_inner.bind(
            "<Configure>",
            lambda e: self._results_canvas.configure(
                scrollregion=self._results_canvas.bbox("all")
            ),
        )
        self._results_canvas.bind(
            "<Configure>",
            lambda e: self._results_canvas.itemconfig("inner", width=e.width),
        )

        # Botones de resultados
        result_buttons = tk.Frame(results_tab, bg=BG)
        result_buttons.pack(pady=6)
        self._make_button(result_buttons, "💾 Exportar CSV", self._export_csv).pack(
            side="left", padx=4
        )
        self._make_button(result_buttons, "🗑 Limpiar resultados", self._clear_results).pack(
            side="left", padx=4
        )

        self._style_widgets()
        return frame

    # ──────────────────────── HELPERS UI ─────────────────────────

    def _section_label(self, parent, title):
        tk.Label(
            parent,
            text=f"  {title}",
            bg=BORDER, fg=ACCENT2,
            font=("Consolas", 8, "bold"), anchor="w", pady=4,
        ).pack(fill="x", pady=(10, 4))

    def _make_button(self, parent, text, command, small=False, accent=False, danger=False):
        bg_color = ACCENT if accent else (ERROR if danger else BG3)
        fg_color = BG if accent else TEXT
        button = tk.Button(
            parent,
            text=text, command=command,
            bg=bg_color, fg=fg_color,
            activebackground=ACCENT2, activeforeground=TEXT,
            relief="flat",
            font=("Consolas", 8 if small else 10, "bold"),
            padx=8 if small else 12,
            pady=4 if small else 6,
            cursor="hand2", borderwidth=0,
        )
        button.bind("<Enter>", lambda e: button.config(bg=ACCENT2, fg=TEXT))
        button.bind("<Leave>", lambda e: button.config(bg=bg_color, fg=fg_color))
        return button

    def _style_widgets(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(
            "Accent.Horizontal.TProgressbar",
            troughcolor=BG3, background=ACCENT,
            bordercolor=BG3, lightcolor=ACCENT, darkcolor=ACCENT,
        )
        style.configure("Dark.TNotebook", background=BG2, borderwidth=0)
        style.configure(
            "Dark.TNotebook.Tab",
            background=BG3, foreground=TEXT_DIM,
            padding=[12, 6], font=("Consolas", 10),
        )
        style.map(
            "Dark.TNotebook.Tab",
            background=[("selected", CARD)],
            foreground=[("selected", ACCENT)],
        )

    # ──────────────────────── ACCIONES DE USUARIO ───────────────

    def _load_ae1(self):
        path = filedialog.askopenfilename(
            title="Cargar modelo AE1 (.keras / .h5 / SavedModel)",
            filetypes=[("Keras / H5", "*.keras *.h5"), ("Todos", "*")],
        )
        if not path:
            return

        self._statusbar.set(f"Cargando AE1: {Path(path).name} …", ACCENT)
        self.update_idletasks()

        try:
            self._segmenter = RealSegmenter(path, batch_size=self._config.batch_size)
            self._rebuild_pipeline()
            self._ind1.set_loaded(Path(path).name)
            self._statusbar.set(f"AE1 cargado: {Path(path).name}", SUCCESS)
        except Exception as e:
            self._ind1.set_error(str(e)[:60])
            self._statusbar.set(f"Error AE1: {e}", ERROR)
            messagebox.showerror("Error al cargar AE1", str(e))

    def _load_ae2(self):
        path = filedialog.askopenfilename(
            title="Cargar modelo AE2 (.keras / .h5 / SavedModel)",
            filetypes=[("Keras / H5", "*.keras *.h5"), ("Todos", "*")],
        )
        if not path:
            return

        self._statusbar.set(f"Cargando AE2: {Path(path).name} …", ACCENT)
        self.update_idletasks()

        try:
            self._reconstructor = RealReconstructor(path)
            self._rebuild_pipeline()
            self._ind2.set_loaded(Path(path).name)
            self._statusbar.set(f"AE2 cargado: {Path(path).name}", SUCCESS)
        except Exception as e:
            self._ind2.set_error(str(e)[:60])
            self._statusbar.set(f"Error AE2: {e}", ERROR)
            messagebox.showerror("Error al cargar AE2", str(e))

    def _add_files(self):
        paths = filedialog.askopenfilenames(
            title="Seleccionar imágenes",
            filetypes=[
                ("Imágenes", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif *.webp"),
                ("Todos", "*"),
            ],
        )
        for p in paths:
            if p not in self._file_list:
                self._file_list.append(p)
                self._filebox.insert("end", Path(p).name)

        if paths:
            last_idx = len(self._file_list) - 1
            self._filebox.selection_clear(0, "end")
            self._filebox.selection_set(last_idx)
            self._filebox.see(last_idx)

        self._file_count_label.config(text=f"{len(self._file_list)} archivos")

    def _add_folder(self):
        folder = filedialog.askdirectory(title="Seleccionar carpeta de imágenes")
        if not folder:
            return

        added = 0
        for p in sorted(Path(folder).iterdir()):
            if p.suffix.lower() in self._config.supported_extensions and str(p) not in self._file_list:
                self._file_list.append(str(p))
                self._filebox.insert("end", p.name)
                added += 1

        self._file_count_label.config(text=f"{len(self._file_list)} archivos")
        self._statusbar.set(f"Añadidos {added} archivos desde {folder}")

    def _clear_files(self):
        self._file_list.clear()
        self._filebox.delete(0, "end")
        self._file_count_label.config(text="0 archivos")

    def _clear_results(self):
        self._results.clear()
        for widget in self._results_inner.winfo_children():
            widget.destroy()

    def _run_selected(self):
        selection = self._filebox.curselection()
        if not selection:
            if self._file_list:
                self._filebox.selection_set(0)
                self._filebox.see(0)
                selection = (0,)
            else:
                messagebox.showinfo("Sin archivos", "Añadí una imagen primero.")
                return
        self._start_batch([self._file_list[selection[0]]])

    def _run_all(self):
        if not self._file_list:
            messagebox.showinfo("Sin archivos", "Añadí archivos primero.")
            return
        self._start_batch(list(self._file_list))

    def _stop(self):
        self._stop_flag.set()
        self._statusbar.set("Deteniendo…", WARNING)
        self._running = False
        self._run1_btn.config(state="normal")
        self._runall_btn.config(state="normal")
        self._stop_btn.config(state="disabled")

    def _start_batch(self, paths):
        if self._running:
            return

        self._running = True
        self._stop_flag.clear()
        self._session_id += 1
        current_session = self._session_id

        self._run1_btn.config(state="disabled")
        self._runall_btn.config(state="disabled")
        self._stop_btn.config(state="normal")
        self._progress.set(0)

        threading.Thread(
            target=self._worker, args=(paths, current_session), daemon=True
        ).start()

    def _worker(self, paths, session_id):
        total = len(paths)
        for i, path in enumerate(paths):
            if self._stop_flag.is_set():
                break

            self._queue.put(("status", f"Procesando {i + 1}/{total}: {Path(path).name}"))
            self._queue.put(("progress", int((i / total) * 100)))

            try:
                result = self._pipeline.run(path)
                self._queue.put(("result", result))
            except Exception:
                self._queue.put(
                    ("error", f"{Path(path).name}:\n{traceback.format_exc()}")
                )

        self._queue.put(("done", (total, self._stop_flag.is_set(), session_id)))

    # ──────────────────────── POLLING ───────────────────────────

    def _poll(self):
        """Procesa mensajes de la cola en el hilo principal (Tkinter)."""
        try:
            while True:
                msg, data = self._queue.get_nowait()

                if msg == "tf_ready":
                    self._tf_badge.config(text=f" TF {data} ", bg=SUCCESS, fg=BG)
                    self._statusbar.set(f"TensorFlow {data} listo", SUCCESS)

                elif msg == "tf_error":
                    self._tf_badge.config(text=" TF error ", bg=ERROR, fg=TEXT)
                    self._statusbar.set(f"TF error: {data}", ERROR)

                elif msg == "ae1_loaded":
                    self._ind1.set_loaded(data)
                    self._statusbar.set(f"AE1 cargado: {data}", SUCCESS)

                elif msg == "ae1_error":
                    self._ind1.set_error(str(data)[:60])
                    self._statusbar.set(f"Error AE1: {data}", ERROR)

                elif msg == "ae1_missing":
                    self._statusbar.set(
                        "AE1 no encontrado — modo demo activo", WARNING
                    )

                elif msg == "ae2_loaded":
                    self._ind2.set_loaded(data)
                    self._statusbar.set(f"AE2 cargado: {data}", SUCCESS)

                elif msg == "ae2_error":
                    self._ind2.set_error(str(data)[:60])
                    self._statusbar.set(f"Error AE2: {data}", ERROR)

                elif msg == "ae2_missing":
                    self._statusbar.set(
                        "AE2 no encontrado — modo demo activo", WARNING
                    )

                elif msg == "status":
                    self._statusbar.set(data, ACCENT)

                elif msg == "progress":
                    self._progress.set(data)

                elif msg == "result":
                    self._add_result(data)
                    self._show_result(data)
                    self._progress_label.config(
                        text=f"{len(self._results)} procesadas"
                    )

                elif msg == "error":
                    line = data.splitlines()[0][:100]
                    self._statusbar.set(line, ERROR)

                elif msg == "done":
                    total, stopped, session_id = data
                    if session_id == self._session_id:
                        self._running = False
                        self._run1_btn.config(state="normal")
                        self._runall_btn.config(state="normal")
                        self._stop_btn.config(state="disabled")
                        self._progress.set(100)

                        if stopped:
                            text = f"Detenido — {len(self._results)} procesadas"
                        else:
                            text = (
                                f"Completado — {total} imagen(es), "
                                f"{len(self._results)} resultados"
                            )
                        self._statusbar.set(text, SUCCESS)

        except queue.Empty:
            pass

        self.after(50, self._poll)

    # ──────────────────────── VISUALIZACIÓN ─────────────────────

    def _show_result(self, result: PipelineResult):
        """Muestra un resultado en el visor 2×2."""
        verdict = result.verdict
        color = VERDICT_COLORS.get(verdict.value, TEXT_DIM)
        demo_note = "" if (result.ae1_loaded and result.ae2_loaded) else "  [demo]"
        self._fidelity_label.config(
            text=(
                f"Fidelidad: {result.fidelity:.4f}  {verdict.value}"
                f"{demo_note}  │  {result.filename}"
            ),
            fg=color,
        )

        # Dibujar bbox en la original
        orig_with_box = result.orig_rgb.copy()
        cv2.rectangle(
            orig_with_box,
            (result.bbox.x1, result.bbox.y1),
            (result.bbox.x2, result.bbox.y2),
            (0, 229, 255), 2,
        )

        # Mapa de diferencias a RGB
        diff_rgb = self._diff_map_to_rgb(result.diff_map)

        panels = {
            "_panel_orig": orig_with_box,
            "_panel_inp": result.input_256,
            "_panel_rec": result.recon_256,
            "_panel_diff": diff_rgb,
        }

        for attr, array in panels.items():
            label = self._panel_labels[attr]
            label.update_idletasks()
            width = max(label.winfo_width(), 100)
            height = max(label.winfo_height(), 100)

            pil_image = Image.fromarray(array)
            pil_image.thumbnail((width, height), Image.LANCZOS)
            tk_image = ImageTk.PhotoImage(pil_image)

            label.config(image=tk_image, text="")
            label._image = tk_image  # evitar garbage collection

        self._notebook.select(0)

    def _diff_map_to_rgb(self, diff_map: np.ndarray) -> np.ndarray:
        """Convierte un mapa de diferencias normalizado a RGB usando un colormap."""
        from matplotlib.colors import LinearSegmentedColormap

        cmap = LinearSegmentedColormap.from_list(
            "anomaly", ["#0d00ff", "#00ffff", "#00ff00", "#ffff00", "#ff0000"]
        )
        rgba = (cmap(diff_map) * 255).astype(np.uint8)
        return rgba[:, :, :3]

    def _add_result(self, result: PipelineResult):
        """Agrega un resultado a la lista de batch."""
        self._results.append(result)
        tk.Frame(self._results_inner, bg=BORDER, height=1).pack(fill="x")
        ResultCard(self._results_inner, result, self._show_result).pack(fill="x")

    # ──────────────────────── EXPORTACIÓN ───────────────────────

    def _export_csv(self):
        if not self._results:
            messagebox.showinfo("Sin resultados", "No hay resultados aún.")
            return

        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
        )
        if not path:
            return

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "archivo", "fidelidad", "veredicto",
                "ae1_cargado", "ae2_cargado",
            ])
            for r in self._results:
                writer.writerow([
                    r.image_path,
                    f"{r.fidelity:.6f}",
                    r.verdict.value.lower(),
                    r.ae1_loaded,
                    r.ae2_loaded,
                ])

        self._statusbar.set(
            f"Exportados {len(self._results)} resultados → {Path(path).name}",
            SUCCESS,
        )
