# 3. Ejercicio Ejemplo Desarrollado y Explicado en Clase

## 🎯 Problema: Contador de objetos que cruzan una línea

> **Enunciado.** A partir del video de una cámara fija (p. ej. tráfico vehicular o
> personas en un pasillo), construir un sistema que **detecte**, **siga** y
> **cuente** automáticamente cuántos objetos cruzan una línea virtual, distinguiendo
> el sentido de cruce (**subiendo** / **bajando**).

Este es el ejercicio canónico de la industria (conteo de vehículos, aforo de
personas, control de inventario en bandas transportadoras) porque **integra todo
el tema**: detección de movimiento + seguimiento multi-objeto + lógica de conteo.

---

## 🧩 Descomposición del problema

Combinamos las piezas ya estudiadas:

| Etapa | Técnica | De dónde |
|-------|---------|----------|
| 1. Detección | Sustracción de fondo MOG2 → bounding boxes | sec. 1.2.2 |
| 2. Predicción | Filtro de Kalman por objeto | sec. 1.3.2 |
| 3. Asociación | IoU + algoritmo Húngaro | sec. 1.3.5 |
| 4. Conteo | Cruce del **centroide** sobre una línea | lógica nueva |

**Idea del conteo:** cada track tiene una identidad estable y un historial de
centroides. Un objeto "cruza" cuando su centroide pasa de un lado de la línea al
otro **entre dos frames**. Usamos la identidad para **contar cada objeto una sola
vez** (sin ella, el mismo objeto se contaría en cada frame).

---

## 🔢 Fundamento matemático del cruce de línea

Sea la línea horizontal de conteo en $y = L$. Para un track con centroide
$c_k = (x_k, y_k)$ en el frame $k$:

$$ \text{cruce} \iff \operatorname{sgn}(y_{k-1} - L) \neq \operatorname{sgn}(y_k - L) $$

Es decir, el signo de la distancia a la línea **cambia** entre frames consecutivos.
El **sentido** se obtiene del signo de la velocidad vertical:

$$ \Delta y = y_k - y_{k-1} \quad\Rightarrow\quad
\begin{cases} \text{BAJANDO} & \Delta y > 0 \\ \text{SUBIENDO} & \Delta y < 0 \end{cases} $$

(En coordenadas de imagen, $y$ crece hacia **abajo**.)

Para una línea arbitraria con vector normal $\mathbf n$ y punto $\mathbf p_0$, el
lado se decide con el signo de $\mathbf n \cdot (\mathbf c_k - \mathbf p_0)$.

---

## 💻 Implementación completa

El código está en
[`02_Simulacion_Digital/09_ejercicio_contador.py`](02_Simulacion_Digital/09_ejercicio_contador.py).
Reutiliza las clases del tracker SORT (`08`) y añade la lógica de conteo.

### Fragmento clave — detección del cruce

```python
def chequear_cruce(track, linea_y, conteo):
    """Cuenta el objeto si su centroide cruzó la línea entre dos frames."""
    if len(track.historial) < 2 or track.contado:
        return
    y_prev = track.historial[-2][1]
    y_act  = track.historial[-1][1]
    # ¿cambió de lado respecto a la línea?
    if (y_prev - linea_y) * (y_act - linea_y) < 0:
        if y_act > y_prev:
            conteo["bajando"] += 1
        else:
            conteo["subiendo"] += 1
        track.contado = True   # marcar para no volver a contarlo
```

### ¿Por qué funciona `(y_prev - L) * (y_act - L) < 0`?

El producto de las dos distancias (con signo) es **negativo** solo cuando una es
positiva y la otra negativa → el objeto estaba a un lado y ahora está al otro. Es
la forma compacta de `sgn(a) != sgn(b)` evitando la función signo.

El flag `track.contado` implementa la regla *"cada identidad se cuenta una vez"*:
sin el seguimiento multi-objeto (que da identidades estables), esto sería
imposible.

---

## ▶️ Ejecución

```bash
cd 02_Simulacion_Digital
python 09_ejercicio_contador.py --video trafico.mp4
# o con webcam apuntando a una escena con movimiento:
python 09_ejercicio_contador.py
```

En pantalla verás:
- Cajas de color por objeto con su `ID`.
- La **línea de conteo** (amarilla).
- Un marcador con los conteos **SUBIENDO** y **BAJANDO**.

---

## 🔬 Análisis y discusión (lo que se explica en clase)

1. **¿Por qué MOG2 y no frame differencing?** El differencing produce "estela" y
   huecos; MOG2 da blobs más sólidos y maneja sombras → cajas más estables, lo
   que mejora la asociación por IoU.

2. **¿Por qué Kalman si ya detectamos cada frame?** Durante oclusiones parciales
   (dos objetos se cruzan) o cuando MOG2 parpadea, Kalman **predice** la posición
   y mantiene vivo el track → la identidad no se pierde y el conteo no se duplica.

3. **El rol del algoritmo Húngaro.** Con varios objetos simultáneos, asignar
   "greedy" (el más cercano primero) puede equivocarse. El Húngaro minimiza el
   **costo global** → asociación óptima, menos *ID switches*.

4. **Fuentes de error y cómo mitigarlas:**
   - *Objeto contado dos veces* → el flag `contado` + línea no muy cerca del borde.
   - *Objetos que se fusionan* (un blob por dos personas juntas) → limitación de
     la detección por fondo; se resuelve con un detector profundo (YOLO).
   - *Sombras contadas como objeto* → `detectShadows=True` + umbral de sombra.

5. **Camino a producción:** sustituir MOG2 por **YOLOv8** y el asociador por
   **ByteTrack** → el mismo esquema de conteo funciona, con robustez de estado del
   arte. La *lógica de cruce de línea no cambia*.

---

## 📈 Extensión opcional — estimación de velocidad

Si conocemos la relación **píxeles↔metros** (calibración) y los **fps**, con dos
cruces de líneas separadas una distancia $d$ real:

$$ v = \frac{d}{\Delta k \cdot \Delta t} = \frac{d \cdot \text{fps}}{\Delta k} \quad [\text{m/s}] $$

donde $\Delta k$ es el número de frames que el objeto tardó entre ambas líneas.
Esto conecta directamente con el **ejercicio propuesto**.

> **Siguiente:** aplica lo aprendido en [`04_Ejercicio_Propuesto.md`](04_Ejercicio_Propuesto.md).
