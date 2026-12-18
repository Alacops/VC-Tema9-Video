# 2. Simulación Digital — Scripts

Implementaciones ejecutables de cada método del Tema 9 con **Python + OpenCV**.

## Instalación

```bash
pip install -r requirements.txt
```

> Usa `opencv-contrib-python` (no `opencv-python`) para disponer de los trackers `cv2.legacy`.

## Scripts

| Script | Método | Rúbrica / Teoría |
|--------|--------|------------------|
| [`01_frame_differencing.py`](01_frame_differencing.py) | Diferencia de 3 frames | Detección — sec. 1.2.1 |
| [`02_background_subtraction.py`](02_background_subtraction.py) | Running Average vs MOG2 vs KNN | Detección — sec. 1.2.2 |
| [`03_optical_flow_lk.py`](03_optical_flow_lk.py) | Lucas-Kanade (flujo disperso) | Detección — sec. 1.2.3a |
| [`04_optical_flow_dense.py`](04_optical_flow_dense.py) | Farnebäck (flujo denso, HSV) | Detección — sec. 1.2.3c |
| [`05_kalman_tracking.py`](05_kalman_tracking.py) | Filtro de Kalman + oclusión | Seguimiento — sec. 1.3.2 |
| [`06_camshift_tracking.py`](06_camshift_tracking.py) | Mean-Shift / CamShift | Seguimiento — sec. 1.3.1 |
| [`07_opencv_trackers.py`](07_opencv_trackers.py) | KCF / CSRT / MOSSE | Seguimiento — sec. 1.3.4 |
| [`08_sort_multitracker.py`](08_sort_multitracker.py) | SORT: Kalman + IoU + Húngaro | Seguimiento MOT — sec. 1.3.5-6 |
| [`09_ejercicio_contador.py`](09_ejercicio_contador.py) | Contador de cruces de línea | Ejercicio desarrollado |
| [`10_plantilla_propuesto.py`](10_plantilla_propuesto.py) | Andamio del radar de velocidad | Ejercicio propuesto |
| [`00_utils.py`](00_utils.py) | Utilidades (fuente de video, CLI) | — |
| [`visual.py`](visual.py) | **HUD profesional** (paneles, FPS, estelas, IDs) | — |

> **Demos de alto impacto.** Los scripts `08` y `09` usan [`visual.py`](visual.py):
> un HUD con paneles translúcidos redondeados, cajas con esquinas tipo *target*,
> cajas **punteadas** cuando el objeto está en predicción (oclusión), **estelas**
> de trayectoria con desvanecido, colores de ID por razón áurea, **medidor de
> FPS** y un destello en la línea al contar un cruce. Ideal para proyectar.

## Interfaz común

Todos los scripts comparten los mismos argumentos:

```bash
python 01_frame_differencing.py                  # webcam por defecto
python 02_background_subtraction.py --video a.mp4 # archivo de video
python 07_opencv_trackers.py --tracker KCF        # (07 admite --tracker)
```

Pulsa **`q`** o **ESC** en la ventana para salir.

## Orden sugerido para la clase

1. `01` → intuición básica: el movimiento es cambio de intensidad.
2. `02` → por qué necesitamos un modelo de fondo adaptativo.
3. `03` y `04` → medir *cómo* se mueven las cosas (flujo óptico).
4. `05` → el corazón matemático del tracking (Kalman, predicción/corrección).
5. `06` y `07` → trackers de un solo objeto listos para usar.
6. `08` → el sistema completo multi-objeto (cierra el tema).

> **Sin webcam ni video a mano:** descarga un clip de tráfico o personas (p. ej. de *pixabay* / *pexels*, libres) y pásalo con `--video`. Los métodos de fondo (`02`, `08`) lucen mejor con cámara fija.
