"""
09_ejercicio_contador.py
========================
EJERCICIO DESARROLLADO (ver 03_Ejercicio_Desarrollado.md).

Contador de objetos que cruzan una línea virtual, con sentido (subiendo/bajando).
Integra todo el tema:
    Deteccion   -> MOG2
    Prediccion  -> Filtro de Kalman por track
    Asociacion  -> IoU + algoritmo Hungaro
    Conteo      -> cruce del centroide sobre la linea, una vez por identidad

Uso:
    python 09_ejercicio_contador.py --video trafico.mp4
    python 09_ejercicio_contador.py              # webcam
    Opcional: --linea 0.5  (posicion de la linea como fraccion de la altura)
"""
import cv2
import numpy as np
from importlib import import_module
from scipy.optimize import linear_sum_assignment

utils = import_module("00_utils")
sort = import_module("08_sort_multitracker")  # reutiliza TrackKalman, iou, detectar, asociar
import visual as vz

MAX_PERDIDOS = 15


def chequear_cruce(track, linea_y, conteo):
    """Cuenta el objeto si su centroide cruzo la linea. Devuelve el sentido o None."""
    if len(track.historial) < 2 or getattr(track, "contado", False):
        return None
    y_prev = track.historial[-2][1]
    y_act = track.historial[-1][1]
    if (y_prev - linea_y) * (y_act - linea_y) < 0:   # cambio de lado
        sentido = "bajando" if y_act > y_prev else "subiendo"
        conteo[sentido] += 1
        track.contado = True
        return sentido
    return None


def main():
    parser = utils.construir_parser(__doc__)
    parser.add_argument("--linea", type=float, default=0.5,
                        help="Posicion de la linea (fraccion de la altura, 0-1).")
    args = parser.parse_args()

    cap = utils.abrir_fuente(args)
    mog2 = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25,
                                              detectShadows=True)
    tracks = []
    conteo = {"subiendo": 0, "bajando": 0}
    fps_meter = vz.FPS()
    flash = 0  # frames restantes de "destello" al contar un cruce

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (720, 540))
        H = frame.shape[0]
        linea_y = int(H * args.linea)

        # 1) DETECCION
        detecciones = sort.detectar(mog2.apply(frame))

        # 2) PREDICCION
        for t in tracks:
            t.predecir()

        # 3) ASOCIACION (Hungaro sobre 1-IoU)
        emparejados, t_sin, d_sin = sort.asociar(tracks, detecciones)

        # 4) CORRECCION
        for i, j in emparejados:
            tracks[i].corregir(detecciones[j])

        # 5) GESTION de altas/bajas
        for i in t_sin:
            tracks[i].perdidos += 1
        for j in d_sin:
            nuevo = sort.TrackKalman(detecciones[j])
            nuevo.contado = False
            tracks.append(nuevo)
        tracks = [t for t in tracks if t.perdidos <= MAX_PERDIDOS]

        # 6) CONTEO + DIBUJO con HUD
        W = frame.shape[1]
        for t in tracks:
            if not hasattr(t, "contado"):
                t.contado = False
            if chequear_cruce(t, linea_y, conteo):
                flash = 6  # dispara el destello de la línea

            color = vz.color_id(t.id)
            x, y, w, h = t.bbox
            cx, cy = x + w // 2, y + h // 2
            ocluido = t.perdidos > 0
            vz.caja_elegante(frame, x, y, w, h, color, f"ID {t.id}",
                             punteada=ocluido)
            cv2.circle(frame, (cx, cy), 4, color, -1, cv2.LINE_AA)
            if len(t.historial) > 1:
                vz.estela(frame, t.historial, color)

        # Línea de conteo (destella en verde al registrar un cruce).
        col_linea = vz.VERDE if flash > 0 else vz.WARN
        grosor = 4 if flash > 0 else 2
        cv2.line(frame, (0, linea_y), (W, linea_y), col_linea, grosor, cv2.LINE_AA)
        vz.chip(frame, "LINEA DE CONTEO", (14, linea_y - 10), col_linea, 0.42)
        flash = max(0, flash - 1)

        # Panel de conteo + HUD superior.
        vz.panel(frame, (W - 215, 86), (W - 12, 168), alpha=0.55, borde=vz.VERDE)
        vz.chip(frame, "AFORO", (W - 200, 112), vz.VERDE, 0.42)
        vz.texto(frame, f"SUBIENDO  {conteo['subiendo']:>3}", (W - 200, 138),
                 vz.VERDE, 0.6, 2)
        vz.texto(frame, f"BAJANDO   {conteo['bajando']:>3}", (W - 200, 160),
                 vz.WARN, 0.6, 2)

        fps = fps_meter.tick()
        vz.barra_titulo(frame, "Contador de cruces de linea",
                        f"tracks:{len(tracks)}", fps)

        cv2.imshow("Ejercicio: contador de cruces de linea", frame)
        if utils.salir_solicitado():
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[RESULTADO] Subiendo: {conteo['subiendo']} | "
          f"Bajando: {conteo['bajando']}")


if __name__ == "__main__":
    main()
