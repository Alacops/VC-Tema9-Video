"""
07_opencv_trackers.py
=====================
Trackers de "caja única" de OpenCV basados en filtros de correlación y otros
(ver teoría sec. 1.3.4). Permite elegir el algoritmo por línea de comandos.

Disponibles (según versión de opencv-contrib):
    KCF    -> Kernelized Correlation Filter (rápido, buen equilibrio)
    CSRT   -> Channel & Spatial Reliability (más preciso, más lento)
    MOSSE  -> el más rápido, menos preciso
    MIL, BOOSTING, MEDIANFLOW, TLD -> clásicos

Uso:
    python 07_opencv_trackers.py --tracker CSRT [--video ruta.mp4]
    Selecciona el objeto con el ratón y pulsa ENTER.
"""
import cv2
from importlib import import_module

utils = import_module("00_utils")


def crear_tracker(nombre):
    """Devuelve una instancia del tracker pedido (maneja varias versiones de API)."""
    nombre = nombre.upper()
    # En OpenCV >= 4.5 los clásicos están en cv2.legacy.
    fabricas = {
        "KCF": lambda: cv2.TrackerKCF_create(),
        "CSRT": lambda: cv2.TrackerCSRT_create(),
        "MIL": lambda: cv2.TrackerMIL_create(),
    }
    legacy = {
        "MOSSE": lambda: cv2.legacy.TrackerMOSSE_create(),
        "BOOSTING": lambda: cv2.legacy.TrackerBoosting_create(),
        "MEDIANFLOW": lambda: cv2.legacy.TrackerMedianFlow_create(),
        "TLD": lambda: cv2.legacy.TrackerTLD_create(),
    }
    try:
        if nombre in fabricas:
            return fabricas[nombre]()
        if nombre in legacy:
            return legacy[nombre]()
    except AttributeError:
        pass
    raise ValueError(f"Tracker {nombre!r} no disponible en tu versión de OpenCV. "
                     f"Prueba KCF o CSRT y usa opencv-contrib-python.")


def main():
    parser = utils.construir_parser(__doc__)
    parser.add_argument("--tracker", default="CSRT",
                        help="KCF | CSRT | MOSSE | MIL | MEDIANFLOW ...")
    args = parser.parse_args()

    cap = utils.abrir_fuente(args)
    ok, frame = cap.read()
    if not ok:
        return

    bbox = cv2.selectROI("Selecciona el objeto", frame, False)
    cv2.destroyWindow("Selecciona el objeto")
    if bbox[2] == 0 or bbox[3] == 0:
        return

    tracker = crear_tracker(args.tracker)
    tracker.init(frame, bbox)
    print(f"[OK] Tracker {args.tracker.upper()} inicializado.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        t0 = cv2.getTickCount()
        exito, bbox = tracker.update(frame)
        fps = cv2.getTickFrequency() / (cv2.getTickCount() - t0)

        if exito:
            x, y, w, h = [int(v) for v in bbox]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{args.tracker.upper()}  {fps:.0f} FPS",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "OBJETO PERDIDO", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("Trackers de OpenCV", frame)
        if utils.salir_solicitado():
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
