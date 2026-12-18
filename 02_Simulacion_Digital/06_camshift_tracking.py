"""
06_camshift_tracking.py
=======================
Seguimiento por apariencia con MEAN-SHIFT y CAMSHIFT (ver teoría sec. 1.3.1).

Procedimiento:
  1. El usuario selecciona la ROI del objeto (ventana de selección de OpenCV).
  2. Se calcula el histograma de color (canal H en HSV) del objeto = modelo q.
  3. En cada frame se calcula la back-projection (prob. de pertenecer al objeto).
  4. CamShift desplaza y ADAPTA (tamaño + rotación) la ventana hacia el pico de
     densidad, usando los momentos de la distribución -> devuelve una elipse.

Uso:
    python 06_camshift_tracking.py [--video ruta.mp4]
    Selecciona el objeto con el ratón y pulsa ENTER/ESPACIO.
"""
import cv2
import numpy as np
from importlib import import_module

utils = import_module("00_utils")


def main():
    args = utils.construir_parser(__doc__).parse_args()
    cap = utils.abrir_fuente(args)

    ok, frame = cap.read()
    if not ok:
        return

    # 1) Selección de la ROI.
    print("[ACCION] Dibuja un recuadro sobre el objeto y pulsa ENTER o ESPACIO.")
    x, y, w, h = cv2.selectROI("Selecciona el objeto", frame, False)
    cv2.destroyWindow("Selecciona el objeto")
    if w == 0 or h == 0:
        print("[INFO] No se seleccionó ninguna región.")
        return
    ventana = (x, y, w, h)

    # 2) Histograma modelo (canal H), enmascarando píxeles poco saturados/oscuros.
    roi = frame[y:y + h, x:x + w]
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mascara = cv2.inRange(hsv_roi, np.array((0., 60., 32.)),
                          np.array((180., 255., 255.)))
    hist_roi = cv2.calcHist([hsv_roi], [0], mascara, [180], [0, 180])
    cv2.normalize(hist_roi, hist_roi, 0, 255, cv2.NORM_MINMAX)

    # Criterio de parada: 10 iteraciones o movimiento < 1 px.
    criterio = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 3) Back-projection: prob. de cada píxel según el histograma modelo.
        backproj = cv2.calcBackProject([hsv], [0], hist_roi, [0, 180], 1)

        # 4) CamShift -> elipse adaptada (rect rotado) + nueva ventana.
        rot_rect, ventana = cv2.CamShift(backproj, ventana, criterio)
        pts = cv2.boxPoints(rot_rect).astype(np.int32)
        cv2.polylines(frame, [pts], True, (0, 255, 0), 2)

        # Comparación: Mean-Shift (ventana fija, azul).
        cv2.putText(frame, "CamShift (verde): ventana adaptativa", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("CamShift tracking", frame)
        cv2.imshow("Back-projection", backproj)

        if utils.salir_solicitado():
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
