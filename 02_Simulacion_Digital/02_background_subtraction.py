"""
02_background_subtraction.py
============================
Sustracción de fondo con modelos adaptativos (ver teoría sec. 1.2.2).

Compara en paralelo TRES modelos de fondo:
  (a) Running Average  -> media móvil exponencial B_k = a*I_k + (1-a)*B_{k-1}
  (b) MOG2             -> mezcla de gaussianas (Zivkovic), detecta sombras
  (c) KNN              -> clasificación por K vecinos más cercanos

Uso:
    python 02_background_subtraction.py [--video ruta.mp4]
"""
import cv2
import numpy as np
from importlib import import_module

utils = import_module("00_utils")

ALPHA = 0.02       # tasa de aprendizaje del running average
TAU = 30           # umbral del running average
AREA_MIN = 600


def post_procesar(mascara):
    """Apertura (quita ruido) + cierre (rellena huecos) + umbral de sombras."""
    # En MOG2 las sombras se marcan con el valor 127; las quitamos.
    _, mascara = cv2.threshold(mascara, 200, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, k, iterations=1)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, k, iterations=2)
    return mascara


def dibujar_cajas(frame, mascara, color):
    salida = frame.copy()
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    for c in contornos:
        if cv2.contourArea(c) < AREA_MIN:
            continue
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(salida, (x, y), (x + w, y + h), color, 2)
    return salida


def main():
    args = utils.construir_parser(__doc__).parse_args()
    cap = utils.abrir_fuente(args)

    # Modelos de OpenCV.
    mog2 = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16,
                                              detectShadows=True)
    knn = cv2.createBackgroundSubtractorKNN(history=500, dist2Threshold=400,
                                            detectShadows=True)

    fondo = None  # acumulador float del running average

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (640, 480))
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gris = cv2.GaussianBlur(gris, (5, 5), 0)

        # --- (a) Running Average ---
        if fondo is None:
            fondo = gris.astype("float")
        cv2.accumulateWeighted(gris, fondo, ALPHA)      # B = a*I + (1-a)*B
        diff = cv2.absdiff(gris, cv2.convertScaleAbs(fondo))
        _, m_avg = cv2.threshold(diff, TAU, 255, cv2.THRESH_BINARY)
        m_avg = post_procesar(m_avg)

        # --- (b) MOG2 ---
        m_mog2 = post_procesar(mog2.apply(frame))

        # --- (c) KNN ---
        m_knn = post_procesar(knn.apply(frame))

        # Visualización lado a lado.
        v_avg = dibujar_cajas(frame, m_avg, (0, 255, 0))
        v_mog2 = dibujar_cajas(frame, m_mog2, (0, 165, 255))
        v_knn = dibujar_cajas(frame, m_knn, (255, 0, 255))
        for img, txt in [(v_avg, "Running Average"), (v_mog2, "MOG2"), (v_knn, "KNN")]:
            cv2.putText(img, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2)

        fila = np.hstack([v_avg, v_mog2, v_knn])
        cv2.imshow("Sustraccion de fondo: Running Avg | MOG2 | KNN", fila)

        if utils.salir_solicitado():
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
