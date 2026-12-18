"""
00_utils.py — Utilidades compartidas por los scripts del Tema 9.

Centraliza la apertura de la fuente de video (webcam o archivo) para que todos
los ejemplos tengan la misma interfaz de línea de comandos:

    python <script>.py                 -> usa la webcam (índice 0)
    python <script>.py --video ruta    -> usa un archivo de video
    python <script>.py --cam 1         -> usa otra cámara

Autor: Material de clase — Visión Computacional UNSAAC 2026-2
"""
import argparse
import sys
import cv2


def construir_parser(descripcion: str) -> argparse.ArgumentParser:
    """Parser estándar de argumentos para todos los ejemplos."""
    p = argparse.ArgumentParser(description=descripcion)
    p.add_argument("--video", type=str, default=None,
                   help="Ruta a un archivo de video. Si se omite, usa la webcam.")
    p.add_argument("--cam", type=int, default=0,
                   help="Índice de la cámara (por defecto 0).")
    return p


def abrir_fuente(args) -> cv2.VideoCapture:
    """Devuelve un VideoCapture ya abierto, o termina el programa con un mensaje."""
    fuente = args.video if args.video else args.cam
    cap = cv2.VideoCapture(fuente)
    if not cap.isOpened():
        print(f"[ERROR] No se pudo abrir la fuente de video: {fuente!r}")
        print("        Verifica la ruta del archivo o que la webcam esté disponible.")
        sys.exit(1)
    origen = args.video if args.video else f"webcam #{args.cam}"
    print(f"[OK] Fuente abierta: {origen}")
    print("     Pulsa 'q' o ESC en la ventana para salir.")
    return cap


def salir_solicitado() -> bool:
    """True si el usuario pulsó 'q' o ESC."""
    tecla = cv2.waitKey(1) & 0xFF
    return tecla == ord("q") or tecla == 27  # 27 = ESC
