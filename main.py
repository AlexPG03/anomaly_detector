"""
Punto de entrada de Anomaly Detector.

Arranca la aplicación Tkinter con el pipeline de doble autoencoder.
"""

from anomaly_detector.presentation.app import App


def main():
    print("[Anomaly Detector] Iniciando…")
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
