"""
10_plantilla_propuesto.py
=========================
ESQUELETO DE ARRANQUE para el EJERCICIO PROPUESTO (ver 04_Ejercicio_Propuesto.md):
Radar de velocidad por vision.

Reutiliza el pipeline de 08_sort_multitracker.py (MOG2 + Kalman + Hungaro) y deja
marcados con TODO los puntos que debes completar. NO es una solucion: es un andamio.

Uso previsto:
    python 10_plantilla_propuesto.py --video trafico.mp4 --limite 40
"""
import cv2
import numpy as np
from importlib import import_module

utils = import_module("00_utils")
sort = import_module("08_sort_multitracker")

MAX_PERDIDOS = 15

# --- Calibracion (AJUSTA estos valores a tu video) ---
LINEA1_FRAC = 0.40     # posicion de la 1a linea (fraccion de altura)
LINEA2_FRAC = 0.60     # posicion de la 2a linea
DISTANCIA_REAL_M = 8.0 # TODO: distancia real entre ambas lineas, en metros (calibrar)


def main():
    parser = utils.construir_parser(__doc__)
    parser.add_argument("--limite", type=float, default=40.0,
                        help="Limite de velocidad en km/h.")
    args = parser.parse_args()

    cap = utils.abrir_fuente(args)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0   # si el archivo no reporta fps, asume 30
    print(f"[INFO] fps del video: {fps:.1f}")

    mog2 = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25,
                                              detectShadows=True)
    tracks = []
    rng = np.random.default_rng(3)
    colores = {}

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (720, 540))
        H, W = frame.shape[:2]
        y1, y2 = int(H * LINEA1_FRAC), int(H * LINEA2_FRAC)

        # Pipeline de seguimiento (igual que el ejercicio desarrollado).
        detecciones = sort.detectar(mog2.apply(frame))
        for t in tracks:
            t.predecir()
        emparejados, t_sin, d_sin = sort.asociar(tracks, detecciones)
        for i, j in emparejados:
            tracks[i].corregir(detecciones[j])
        for i in t_sin:
            tracks[i].perdidos += 1
        for j in d_sin:
            nt = sort.TrackKalman(detecciones[j])
            nt.frame_l1 = None   # frame en que cruzo la linea 1
            nt.frame_l2 = None   # frame en que cruzo la linea 2
            nt.velocidad = None
            tracks.append(nt)
        tracks = [t for t in tracks if t.perdidos <= MAX_PERDIDOS]

        # Dibuja las dos lineas de medicion.
        cv2.line(frame, (0, y1), (W, y1), (0, 255, 255), 2)
        cv2.line(frame, (0, y2), (W, y2), (0, 255, 255), 2)

        contador_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        for t in tracks:
            if not hasattr(t, "frame_l1"):
                t.frame_l1 = t.frame_l2 = t.velocidad = None
            x, y, w, h = t.bbox
            cx, cy = x + w // 2, y + h // 2

            # ---------------------------------------------------------------
            # TODO 1: detectar cruce de la LINEA 1 y guardar t.frame_l1.
            #         Usa el cambio de signo de (cy - y1) como en el ejercicio
            #         desarrollado (necesitas el centroide anterior: t.historial[-2]).
            #
            # TODO 2: detectar cruce de la LINEA 2 y guardar t.frame_l2.
            #
            # TODO 3: cuando frame_l1 y frame_l2 existan, calcular:
            #         dk = abs(t.frame_l2 - t.frame_l1)
            #         v_mps = DISTANCIA_REAL_M * fps / dk
            #         t.velocidad = v_mps * 3.6   # km/h
            #
            # TODO 4 (Nivel 3): clasificar por area (w*h) en moto/auto/camion.
            # TODO 5 (Nivel 3): registrar en CSV / guardar recorte si excede.
            # ---------------------------------------------------------------

            if t.id not in colores:
                colores[t.id] = tuple(int(c) for c in rng.integers(0, 255, 3))
            color = colores[t.id]
            # Pinta de rojo si excede el limite (cuando ya haya velocidad).
            if t.velocidad is not None and t.velocidad > args.limite:
                color = (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.circle(frame, (cx, cy), 3, color, -1)
            etiqueta = f"ID {t.id}"
            if t.velocidad is not None:
                etiqueta += f"  {t.velocidad:.0f} km/h"
            cv2.putText(frame, etiqueta, (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.putText(frame, f"Limite: {args.limite:.0f} km/h", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Plantilla - radar de velocidad (completar TODOs)", frame)
        if utils.salir_solicitado():
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
