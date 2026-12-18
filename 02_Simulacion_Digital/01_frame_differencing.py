"""
01_frame_differencing.py
========================
Detección de movimiento por DIFERENCIA DE FRAMES (la técnica más simple).

Teoría (ver 01_Fundamentacion_Teorica.md, sec. 1.2.1):
    D_k[i,j] = | I_k[i,j] - I_{k-1}[i,j] |
    M_k      = [ D_k > tau ]

Implementamos la variante de 3 frames para reducir la "estela" (trailing):
    M_k = ( |I_k - I_{k-1}| > tau ) AND ( |I_{k+1} - I_k| > tau )

Uso:
    python 01_frame_differencing.py                 # webcam
    python 01_frame_differencing.py --video cal.mp4 # archivo
"""
import cv2
import numpy as np
from importlib import import_module

utils = import_module("00_utils")  # el nombre empieza con dígito -> import dinámico

TAU = 25          # umbral de sensibilidad al cambio de intensidad
AREA_MIN = 500    # área mínima (px^2) de un contorno para considerarlo objeto


def preparar(frame):
    """Escala de grises + desenfoque para reducir ruido del sensor."""
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gris, (5, 5), 0)


def main():
    args = utils.construir_parser(__doc__).parse_args()
    cap = utils.abrir_fuente(args)

    # Necesitamos 3 frames consecutivos para la diferencia de 3 frames.
    ok, f0 = cap.read()
    ok, f1 = cap.read()
    if not ok:
        print("[ERROR] El video tiene menos de 2 frames.")
        return
    g0, g1 = preparar(f0), preparar(f1)

    while True:
        ok, f2 = cap.read()
        if not ok:
            break
        g2 = preparar(f2)

        # Dos diferencias absolutas consecutivas.
        d01 = cv2.absdiff(g1, g0)
        d12 = cv2.absdiff(g2, g1)

        # Umbralización binaria de cada una.
        _, m01 = cv2.threshold(d01, TAU, 255, cv2.THRESH_BINARY)
        _, m12 = cv2.threshold(d12, TAU, 255, cv2.THRESH_BINARY)

        # AND lógico -> movimiento coherente en ambas (reduce la estela).
        mascara = cv2.bitwise_and(m01, m12)

        # Limpieza morfológica: cierre para rellenar huecos + dilatación.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel, iterations=2)
        mascara = cv2.dilate(mascara, kernel, iterations=2)

        # Extraer contornos y dibujar bounding boxes sobre el frame central.
        salida = f1.copy()
        contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        n_objetos = 0
        for c in contornos:
            if cv2.contourArea(c) < AREA_MIN:
                continue
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(salida, (x, y), (x + w, y + h), (0, 255, 0), 2)
            n_objetos += 1

        cv2.putText(salida, f"Objetos en movimiento: {n_objetos}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        cv2.imshow("Frame Differencing - resultado", salida)
        cv2.imshow("Mascara de movimiento", mascara)

        # Desplazar la ventana temporal.
        g0, g1 = g1, g2
        f1 = f2

        if utils.salir_solicitado():
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
