# Tema 9 — VIDEO: Detección de objetos en movimiento y Seguimiento

> **Curso:** Visión Computacional — UNSAAC 2026-2
> Material desarrollado bajo la rúbrica de calificación oficial del curso.

Este tema estudia cómo pasar del análisis de **imágenes estáticas** al análisis de **secuencias de video**, donde la variable *tiempo* introduce dos problemas fundamentales:

1. **Detección de objetos en movimiento** — *¿qué partes de la escena se mueven?*
2. **Seguimiento (tracking)** — *¿a dónde va cada objeto a lo largo del tiempo y cuál es cuál?*

---

## 📑 Estructura del material (según rúbrica)

| # | Criterio de la rúbrica | Archivo |
|---|------------------------|---------|
| 1 | **Fundamentación teórica y matemática** | [`01_Fundamentacion_Teorica.md`](01_Fundamentacion_Teorica.md) |
| 2 | **Simulación digital** | [`02_Simulacion_Digital/`](02_Simulacion_Digital/) (scripts Python + OpenCV) |
| 3 | **Ejercicio ejemplo desarrollado y explicado** | [`03_Ejercicio_Desarrollado.md`](03_Ejercicio_Desarrollado.md) |
| 4 | **Ejercicio propuesto** | [`04_Ejercicio_Propuesto.md`](04_Ejercicio_Propuesto.md) |
| 5 | **Ronda de preguntas** | [`05_Ronda_Preguntas.md`](05_Ronda_Preguntas.md) |
| ★ | **Diapositivas para la exposición** | [`Diapositivas_Tema9_Video.html`](Diapositivas_Tema9_Video.html) |

### 🎞️ Diapositivas (abrir en el navegador)

Presentación interactiva de 14 slides en formato 16:9 con el mismo sistema de
diseño del curso. **Doble clic** en [`Diapositivas_Tema9_Video.html`](Diapositivas_Tema9_Video.html)
(no requiere internet). Controles:

| Tecla | Acción | Tecla | Acción |
|-------|--------|-------|--------|
| `←` `→` | Navegar | `O` | Índice panorámico |
| `F` | Pantalla completa | `T` | Cronómetro |
| `↑` `↓` | Fases del ciclo (slide interactivo) | `◐` | Tema claro/oscuro |

Incluye **diagramas SVG** (problema de apertura, mezcla de gaussianas, ciclo
predicción/corrección de Kalman, IoU) y componentes interactivos (pipeline
circular, gráfico de barras con tooltips, línea de tiempo SORT→DeepSORT→ByteTrack).

---

## 🗺️ Mapa conceptual del tema

```
                         VIDEO = I(x, y, t)
                               │
          ┌────────────────────┴────────────────────┐
          ▼                                          ▼
 DETECCIÓN DE MOVIMIENTO                       SEGUIMIENTO (TRACKING)
 (¿qué se mueve?)                              (¿a dónde va cada objeto?)
          │                                          │
  ┌───────┼─────────┐                    ┌───────────┼─────────────┐
  ▼       ▼         ▼                    ▼           ▼             ▼
 Frame   Sustrac-  Flujo               Métodos     Filtros      Tracking-by-
 diff.   ción de   óptico              por         (Kalman,     detection
         fondo     (Lucas-Kanade,      apariencia  partículas)  (SORT, DeepSORT,
         (MOG2,    Horn-Schunck,       (Mean-Shift,              ByteTrack)
          KNN)     Farnebäck)          CamShift, KCF,
                                        CSRT)
```

## 🚀 Puesta en marcha rápida

```bash
cd 02_Simulacion_Digital
pip install -r requirements.txt
python 01_frame_differencing.py        # usa la webcam (o pasa --video ruta.mp4)
```

Todos los scripts aceptan `--video <ruta>` para usar un archivo, o usan la **webcam** por defecto.

## 🎯 Objetivos de aprendizaje

Al finalizar este tema, el estudiante será capaz de:

- Modelar un video como una función `I(x, y, t)` y plantear la **ecuación de restricción del flujo óptico**.
- Implementar y comparar técnicas de **sustracción de fondo** (frame differencing, running average, MOG2, KNN).
- Deducir y aplicar **Lucas-Kanade** y el flujo denso de **Farnebäck**.
- Formular el **Filtro de Kalman** (predicción/corrección) para seguimiento.
- Explicar la asociación de datos mediante **IoU + algoritmo Húngaro** y el paradigma **tracking-by-detection** moderno.
- Evaluar sistemas de tracking con métricas **MOTA / MOTP / IDF1**.
```
