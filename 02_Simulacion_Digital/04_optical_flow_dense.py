"""
04_optical_flow_dense.py
========================
Flujo óptico DENSO de Farnebäck (un vector por píxel, ver teoría sec. 1.2.3c).

Visualización HSV estándar del campo de flujo:
    - Tono (H)        = dirección del movimiento (ángulo del vector)
    - Valor (V)       = magnitud del movimiento (velocidad)
Así, el color indica hacia dónde se mueve cada región y el brillo cuánto.

Uso:
    python 04_optical_flow_dense.py [--video ruta.mp4]
"""
import cv2
import numpy as np
from importlib import import_module

utils = import_module("00_utils")


def main():
    args = utils.construir_parser(__doc__).parse_args()
    cap = utils.abrir_fuente(args)

    ok, frame1 = cap.read()
    if not ok:
        return
    previo = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)

    hsv = np.zeros_like(frame1)
    hsv[..., 1] = 255  # saturación al máximo

    while True:
        ok, frame2 = cap.read()
        if not ok:
            break
        siguiente = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        # Flujo denso de Farnebäck: devuelve flujo[...,0]=u, flujo[...,1]=v
        flujo = cv2.calcOpticalFlowFarneback(
            previo, siguiente, None,
            pyr_scale=0.5,   # escala entre niveles de la pirámide
            levels=3,        # niveles de la pirámide
            winsize=15,      # tamaño de la ventana de promediado
            iterations=3,
            poly_n=5,        # tamaño del vecindario para la expansión polinómica
            poly_sigma=1.2,
            flags=0)

        # Convertir a magnitud y ángulo (coordenadas polares).
        mag, ang = cv2.cartToPolar(flujo[..., 0], flujo[..., 1])
        hsv[..., 0] = ang * 180 / np.pi / 2            # tono = dirección
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)  # valor = magnitud
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        combinado = np.hstack([frame2, rgb])
        cv2.putText(combinado, "Original", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(combinado, "Flujo denso (color=direccion, brillo=velocidad)",
                    (frame2.shape[1] + 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("Flujo optico denso (Farneback)", combinado)

        previo = siguiente
        if utils.salir_solicitado():
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
