"""
03_optical_flow_lk.py
=====================
Flujo óptico DISPERSO de Lucas-Kanade con pirámides (ver teoría sec. 1.2.3a).

Flujo del algoritmo:
  1. goodFeaturesToTrack (Shi-Tomasi) -> "buenos puntos a seguir" (esquinas),
     donde la matriz de estructura A^T A está bien condicionada.
  2. calcOpticalFlowPyrLK -> rastrea esos puntos al frame siguiente resolviendo
     el sistema de mínimos cuadrados v = (A^T A)^{-1} A^T b en una pirámide.
  3. Dibuja las trayectorias (tracks) de cada punto.

Uso:
    python 03_optical_flow_lk.py [--video ruta.mp4]
    Pulsa 'r' para reiniciar los puntos a seguir.
"""
import cv2
import numpy as np
from importlib import import_module

utils = import_module("00_utils")

# Parámetros Shi-Tomasi (detección de esquinas).
FEATURE_PARAMS = dict(maxCorners=100, qualityLevel=0.3,
                      minDistance=7, blockSize=7)

# Parámetros Lucas-Kanade (tamaño de ventana, niveles de pirámide, criterio de parada).
LK_PARAMS = dict(winSize=(15, 15), maxLevel=2,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))


def main():
    args = utils.construir_parser(__doc__).parse_args()
    cap = utils.abrir_fuente(args)

    colores = np.random.randint(0, 255, (100, 3))

    ok, frame_viejo = cap.read()
    if not ok:
        return
    gris_viejo = cv2.cvtColor(frame_viejo, cv2.COLOR_BGR2GRAY)
    p0 = cv2.goodFeaturesToTrack(gris_viejo, mask=None, **FEATURE_PARAMS)
    lienzo = np.zeros_like(frame_viejo)  # capa para dibujar las trayectorias

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if p0 is not None and len(p0) > 0:
            # Núcleo de Lucas-Kanade piramidal.
            p1, estado, err = cv2.calcOpticalFlowPyrLK(
                gris_viejo, gris, p0, None, **LK_PARAMS)

            if p1 is not None:
                buenos_nuevos = p1[estado == 1]
                buenos_viejos = p0[estado == 1]

                for i, (nuevo, viejo) in enumerate(zip(buenos_nuevos, buenos_viejos)):
                    a, b = nuevo.ravel()
                    c, d = viejo.ravel()
                    color = colores[i % 100].tolist()
                    lienzo = cv2.line(lienzo, (int(a), int(b)),
                                      (int(c), int(d)), color, 2)
                    frame = cv2.circle(frame, (int(a), int(b)), 4, color, -1)

                p0 = buenos_nuevos.reshape(-1, 1, 2)

        salida = cv2.add(frame, lienzo)
        cv2.putText(salida, "Lucas-Kanade  ('r' reinicia puntos)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Flujo optico disperso (Lucas-Kanade)", salida)

        gris_viejo = gris.copy()

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q") or tecla == 27:
            break
        if tecla == ord("r") or p0 is None or len(p0) < 10:
            p0 = cv2.goodFeaturesToTrack(gris, mask=None, **FEATURE_PARAMS)
            lienzo = np.zeros_like(frame)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
