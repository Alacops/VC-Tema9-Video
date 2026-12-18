"""
05_kalman_tracking.py
=====================
Filtro de Kalman para seguir un objeto por color, demostrando cómo la
PREDICCIÓN sobrevive a las oclusiones (ver teoría sec. 1.3.2).

Estado:    x = [x, y, vx, vy]^T   (posición y velocidad)
Medición:  z = [x, y]^T           (centroide detectado por color)

Cuando el objeto se oculta (no hay medición), el filtro sigue PREDICIENDO con
el modelo de velocidad constante -> el punto rojo (predicción) continúa la
trayectoria aunque el objeto desaparezca.

Uso:
    python 05_kalman_tracking.py [--video ruta.mp4]
    Por defecto rastrea objetos de color (ajusta el rango HSV abajo).
"""
import cv2
import numpy as np
from importlib import import_module

utils = import_module("00_utils")

# Rango HSV del objeto a seguir (por defecto: tonos verdes brillantes).
HSV_BAJO = np.array([40, 70, 70])
HSV_ALTO = np.array([80, 255, 255])
AREA_MIN = 300


def crear_kalman():
    """Configura un filtro de Kalman de 4 estados y 2 mediciones."""
    kf = cv2.KalmanFilter(4, 2)
    dt = 1.0
    # Matriz de transición F (modelo de velocidad constante).
    kf.transitionMatrix = np.array([[1, 0, dt, 0],
                                    [0, 1, 0, dt],
                                    [0, 0, 1,  0],
                                    [0, 0, 0,  1]], np.float32)
    # Matriz de medición H (observamos solo posición).
    kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                     [0, 1, 0, 0]], np.float32)
    # Covarianzas de ruido (Q proceso, R medición).
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1
    kf.errorCovPost = np.eye(4, dtype=np.float32)
    return kf


def detectar_centroide(frame):
    """Devuelve el centroide (x,y) del mayor blob de color, o None."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mascara = cv2.inRange(hsv, HSV_BAJO, HSV_ALTO)
    mascara = cv2.erode(mascara, None, iterations=2)
    mascara = cv2.dilate(mascara, None, iterations=2)
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None
    c = max(contornos, key=cv2.contourArea)
    if cv2.contourArea(c) < AREA_MIN:
        return None
    M = cv2.moments(c)
    if M["m00"] == 0:
        return None
    return (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))


def main():
    args = utils.construir_parser(__doc__).parse_args()
    cap = utils.abrir_fuente(args)
    kf = crear_kalman()
    inicializado = False
    traza_medida, traza_predicha = [], []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # 1) PREDICCIÓN (siempre se ejecuta, haya o no medición).
        pred = kf.predict()
        px, py = int(pred[0]), int(pred[1])

        # 2) MEDICIÓN (puede faltar -> oclusión).
        centro = detectar_centroide(frame)

        if centro is not None:
            mx, my = centro
            medicion = np.array([[np.float32(mx)], [np.float32(my)]])
            if not inicializado:
                # Inicializa el estado con la primera medición.
                kf.statePost = np.array([[mx], [my], [0], [0]], np.float32)
                inicializado = True
            # 3) CORRECCIÓN con la medición.
            kf.correct(medicion)
            cv2.circle(frame, (mx, my), 8, (0, 255, 0), 2)      # verde = medido
            traza_medida.append((mx, my))
            estado = "MEDIDO"
        else:
            estado = "OCLUIDO -> solo prediccion"

        # Dibuja la predicción (rojo), que persiste durante la oclusión.
        if inicializado:
            cv2.circle(frame, (px, py), 6, (0, 0, 255), -1)     # rojo = predicho
            traza_predicha.append((px, py))

        # Dibuja las trayectorias acumuladas.
        for pts, col in [(traza_medida, (0, 200, 0)), (traza_predicha, (0, 0, 255))]:
            for i in range(1, len(pts)):
                cv2.line(frame, pts[i - 1], pts[i], col, 2)

        cv2.putText(frame, f"Estado: {estado}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, "Verde=medicion  Rojo=prediccion Kalman", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("Seguimiento con Filtro de Kalman", frame)

        if utils.salir_solicitado():
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
