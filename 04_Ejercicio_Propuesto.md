# 4. Ejercicio Propuesto

## 🚗 Radar de velocidad y clasificación de tráfico por visión

> **Contexto.** La Municipalidad del Cusco quiere un prototipo de **radar de
> velocidad por cámara** para una avenida. Partiendo del contador de la clase
> (ejercicio desarrollado), deberás extenderlo para **estimar la velocidad** de
> cada vehículo y **marcar a los que exceden un límite**.

---

## 📋 Requisitos

Construye un programa `radar_velocidad.py` que, sobre un video de tráfico de
cámara fija:

### Nivel 1 — Base (obligatorio)
1. Detecte y siga los vehículos con el pipeline **MOG2 + Kalman + Húngaro**
   (reutiliza las clases de [`08_sort_multitracker.py`](02_Simulacion_Digital/08_sort_multitracker.py)).
2. Dibuje **dos líneas horizontales** separadas por una distancia real conocida
   $d$ (en metros), que el usuario define por calibración.
3. Mida, para cada track, el **número de frames** $\Delta k$ entre el cruce de la
   primera y la segunda línea.

### Nivel 2 — Velocidad (obligatorio)
4. Calcule la velocidad de cada vehículo con:

$$ v = \frac{d \cdot \text{fps}}{\Delta k} \;\; [\text{m/s}] \qquad v_{\text{km/h}} = 3.6 \cdot v $$

   Obtén los `fps` con `cap.get(cv2.CAP_PROP_FPS)`.
5. Muestre la velocidad sobre cada vehículo y pinte de **rojo** la caja si supera
   un límite configurable (p. ej. `--limite 40` km/h).

### Nivel 3 — Extensiones (elige al menos una)
6. **Clasificación por tamaño:** usa el área de la caja para clasificar
   `moto / auto / camión` (umbrales simples) y lleva un conteo por clase.
7. **Registro (log):** guarda en un `CSV` cada vehículo con `ID, clase, velocidad,
   timestamp, ¿excedió?`.
8. **Captura de infractores:** cuando un vehículo exceda el límite, guarda un
   recorte de su imagen (`cv2.imwrite`) como "evidencia".
9. **Flujo óptico (opcional avanzado):** valida la dirección del movimiento con
   flujo denso de Farnebäck para descartar objetos que se mueven en sentido
   contrario al esperado.

---

## 🧮 Pistas matemáticas

- **Calibración píxel↔metro.** Si no tienes medidas reales, aproxima: elige dos
  referencias en el video cuya separación real conozcas (líneas de la vía ≈ 3–5 m)
  y mide su separación en píxeles. La distancia entre tus dos líneas de conteo en
  metros es $d = (\text{px entre líneas}) \times (\text{m/px})$.

- **Momento del cruce.** Registra el frame $k$ exacto en que el centroide cruza
  cada línea (misma condición de cambio de signo del ejercicio desarrollado).
  Guarda `track.frame_linea1` y `track.frame_linea2`; cuando ambos existan,
  calcula $\Delta k$.

- **Robustez.** Promedia la velocidad sobre varios vehículos o descarta medidas
  con $\Delta k$ muy pequeño (objeto muy rápido / detección ruidosa).

---

## ✅ Criterios de evaluación (autoevaluación)

| Criterio | Puntos |
|----------|:------:|
| Detección y seguimiento con identidades estables | 4 |
| Medición correcta de $\Delta k$ entre las dos líneas | 3 |
| Cálculo y visualización de velocidad (km/h) | 4 |
| Marcado de infractores sobre el límite | 3 |
| Al menos una extensión del Nivel 3 | 4 |
| Informe: supuestos de calibración, fuentes de error, resultados | 2 |
| **Total** | **20** |

---

## 📦 Entregables

1. `radar_velocidad.py` funcional y comentado.
2. Un video o GIF corto de demostración.
3. Informe breve (1–2 páginas) que responda:
   - ¿Cómo calibraste píxeles↔metros? ¿Qué error introduce?
   - ¿Qué pasa si dos vehículos se ocultan mutuamente al cruzar? ¿Cómo lo maneja
     (o no) tu sistema?
   - ¿Por qué la perspectiva de la cámara hace que la velocidad medida arriba de la
     imagen sea menos fiable que abajo? (pista: un píxel representa más metros a lo
     lejos).

---

## 💡 Reto extra (bonus)

Reemplaza el detector MOG2 por **YOLOv8** (`pip install ultralytics`) y el
asociador por **ByteTrack** (incluido en ultralytics: `model.track(..., tracker="bytetrack.yaml")`).
Compara cualitativamente: ¿mejoran las identidades? ¿se reducen los falsos
positivos por sombras? Discute el costo computacional (FPS con y sin GPU).

> **Esqueleto de arranque** disponible en
> [`02_Simulacion_Digital/10_plantilla_propuesto.py`](02_Simulacion_Digital/10_plantilla_propuesto.py).
