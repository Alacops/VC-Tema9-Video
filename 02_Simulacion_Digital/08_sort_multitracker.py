"""
08_sort_multitracker.py
=======================
Tracking multi-objeto estilo SORT, autocontenido (ver teoría sec. 1.3.5-1.3.6).

Pipeline (paradigma tracking-by-detection):
    DETECCIÓN   : sustracción de fondo MOG2 -> bounding boxes por frame
    PREDICCIÓN  : un filtro de Kalman por track (velocidad constante)
    ASOCIACIÓN  : matriz de costo 1-IoU + algoritmo Húngaro (scipy)
    GESTIÓN     : altas (nuevos tracks), bajas (tracks perdidos), IDs estables

Nota: en un sistema real la DETECCIÓN sería un detector profundo (YOLO). Aquí
usamos MOG2 para que el ejemplo corra sin pesos ni GPU. La lógica de Kalman +
Húngaro es exactamente la de SORT.

Uso:
    python 08_sort_multitracker.py [--video ruta.mp4]
"""
import cv2
import numpy as np
from importlib import import_module
from scipy.optimize import linear_sum_assignment

utils = import_module("00_utils")
import visual as vz

AREA_MIN = 800
IOU_MIN = 0.3        # umbral mínimo de IoU para aceptar una asociación
MAX_PERDIDOS = 15    # frames sin medición antes de eliminar un track


# ----------------------------------------------------------------------------
def iou(a, b):
    """IoU entre dos cajas en formato (x, y, w, h)."""
    ax1, ay1, aw, ah = a; ax2, ay2 = ax1 + aw, ay1 + ah
    bx1, by1, bw, bh = b; bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class TrackKalman:
    """Un objeto seguido: filtro de Kalman + identidad + contador de perdidos."""
    _siguiente_id = 0

    def __init__(self, bbox):
        self.id = TrackKalman._siguiente_id
        TrackKalman._siguiente_id += 1
        self.bbox = bbox
        self.perdidos = 0
        self.historial = []

        cx, cy = bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.transitionMatrix = np.array([[1, 0, 1, 0],
                                             [0, 1, 0, 1],
                                             [0, 0, 1, 0],
                                             [0, 0, 0, 1]], np.float32)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                              [0, 1, 0, 0]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1
        self.kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)

    def predecir(self):
        p = self.kf.predict()
        cx, cy = float(p[0]), float(p[1])
        w, h = self.bbox[2], self.bbox[3]
        self.bbox = (int(cx - w / 2), int(cy - h / 2), w, h)
        self.historial.append((int(cx), int(cy)))
        return self.bbox

    def corregir(self, bbox):
        cx, cy = bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2
        self.kf.correct(np.array([[np.float32(cx)], [np.float32(cy)]]))
        self.bbox = bbox
        self.perdidos = 0


# ----------------------------------------------------------------------------
def detectar(mascara):
    """Devuelve bounding boxes de los blobs de primer plano."""
    _, mascara = cv2.threshold(mascara, 200, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, k)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, k, iterations=2)
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    cajas = []
    for c in contornos:
        if cv2.contourArea(c) >= AREA_MIN:
            cajas.append(cv2.boundingRect(c))
    return cajas


def asociar(tracks, detecciones):
    """
    Asocia tracks<->detecciones con IoU + algoritmo Húngaro.
    Devuelve: emparejados [(i_track, j_det)], tracks_sin, dets_sin.
    """
    if not tracks or not detecciones:
        return [], list(range(len(tracks))), list(range(len(detecciones)))

    # Matriz de costo = 1 - IoU.
    costo = np.zeros((len(tracks), len(detecciones)), dtype=np.float32)
    for i, t in enumerate(tracks):
        for j, d in enumerate(detecciones):
            costo[i, j] = 1.0 - iou(t.bbox, d)

    filas, cols = linear_sum_assignment(costo)  # algoritmo Húngaro

    emparejados, t_sin, d_sin = [], [], []
    asignados_t, asignados_d = set(), set()
    for i, j in zip(filas, cols):
        if costo[i, j] <= 1 - IOU_MIN:          # IoU suficiente
            emparejados.append((i, j))
            asignados_t.add(i); asignados_d.add(j)
    t_sin = [i for i in range(len(tracks)) if i not in asignados_t]
    d_sin = [j for j in range(len(detecciones)) if j not in asignados_d]
    return emparejados, t_sin, d_sin


# ----------------------------------------------------------------------------
def main():
    args = utils.construir_parser(__doc__).parse_args()
    cap = utils.abrir_fuente(args)
    mog2 = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25,
                                              detectShadows=True)
    tracks = []
    fps_meter = vz.FPS()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (720, 540))

        # 1) DETECCIÓN
        detecciones = detectar(mog2.apply(frame))

        # 2) PREDICCIÓN de todos los tracks.
        for t in tracks:
            t.predecir()

        # 3) ASOCIACIÓN (Húngaro sobre 1-IoU).
        emparejados, t_sin, d_sin = asociar(tracks, detecciones)

        # 4) CORRECCIÓN de los emparejados.
        for i, j in emparejados:
            tracks[i].corregir(detecciones[j])

        # 5) GESTIÓN: tracks perdidos y nuevos.
        for i in t_sin:
            tracks[i].perdidos += 1
        for j in d_sin:
            tracks.append(TrackKalman(detecciones[j]))
        tracks = [t for t in tracks if t.perdidos <= MAX_PERDIDOS]

        # 6) DIBUJO con HUD de alto impacto.
        for t in tracks:
            color = vz.color_id(t.id)
            x, y, w, h = t.bbox
            ocluido = t.perdidos > 0
            etiqueta = f"ID {t.id}" + ("  pred" if ocluido else "")
            vz.caja_elegante(frame, x, y, w, h, color, etiqueta, punteada=ocluido)
            if len(t.historial) > 1:
                vz.estela(frame, t.historial, color)

        fps = fps_meter.tick()
        vz.barra_titulo(frame, "SORT  ·  MOG2 + Kalman + Hungaro",
                        f"tracks:{len(tracks)}  det:{len(detecciones)}", fps)
        cv2.imshow("SORT (MOG2 + Kalman + Hungaro)", frame)

        if utils.salir_solicitado():
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
