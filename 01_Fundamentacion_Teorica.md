# 1. Fundamentación Teórica y Matemática

**Tema 9 — Video: Detección de objetos en movimiento y Seguimiento**
Visión Computacional · UNSAAC 2026-2

---

## 1.1 El video como señal espacio-temporal

Una imagen en escala de grises es una función escalar de dos variables espaciales:

$$ I(x, y), \qquad I : \Omega \subset \mathbb{R}^2 \to [0, 255] $$

Un **video** añade la dimensión temporal. Es una función de tres variables:

$$ I(x, y, t), \qquad I : \Omega \times \mathbb{R}^{+} \to [0, 255] $$

En la práctica el video está **muestreado**:

- Espacialmente, en una grilla de píxeles de tamaño $W \times H$.
- Temporalmente, a una tasa de cuadros **fps** (frames per second). El intervalo entre cuadros es $\Delta t = 1/\text{fps}$.

Así, un video digital es una secuencia de matrices (frames):

$$ \{ I_k \}_{k=0}^{N-1}, \qquad I_k[i, j] = I(j, i, k\,\Delta t) $$

> **Idea central del tema.** Toda la información de *movimiento* está codificada en cómo cambia $I$ con $t$. Las dos grandes familias de técnicas explotan esto de forma distinta:
> - **Detección de movimiento:** compara intensidades entre frames → *regiones que cambian*.
> - **Seguimiento:** sigue la *identidad* y *trayectoria* de un objeto en el tiempo.

---

## 1.2 Detección de objetos en movimiento

El objetivo es producir, para cada frame, una **máscara binaria de primer plano** (foreground mask):

$$ M_k[i,j] = \begin{cases} 1 & \text{si el píxel } (i,j) \text{ pertenece a un objeto en movimiento} \\ 0 & \text{si pertenece al fondo (background)} \end{cases} $$

### 1.2.1 Diferencia de frames (Frame Differencing)

La técnica más simple: un píxel es "movimiento" si su intensidad cambia apreciablemente entre dos frames consecutivos.

$$ D_k[i,j] = \big| I_k[i,j] - I_{k-1}[i,j] \big| $$

$$ M_k[i,j] = \begin{cases} 1 & D_k[i,j] > \tau \\ 0 & \text{en otro caso} \end{cases} $$

donde $\tau$ es un **umbral** de sensibilidad.

**Ventajas:** trivial, rápido, no necesita modelo de fondo, se adapta de inmediato a cambios de iluminación.
**Problemas:**
- **Agujeros (ghosting):** el interior de un objeto de color uniforme que se mueve apenas produce diferencia → se detecta solo el borde.
- **Estela (trailing):** aparece movimiento tanto en la posición nueva como en la vieja del objeto.
- Un objeto que se detiene **desaparece** de la detección.

**Diferencia de 3 frames** (reduce la estela): se exige movimiento *coherente* en dos diferencias consecutivas:

$$ M_k = \big( |I_{k} - I_{k-1}| > \tau \big) \;\wedge\; \big( |I_{k+1} - I_{k}| > \tau \big) $$

### 1.2.2 Sustracción de fondo (Background Subtraction)

Idea: mantener un **modelo del fondo** $B_k$ y comparar cada frame contra él.

$$ M_k[i,j] = \big[\, | I_k[i,j] - B_k[i,j] | > \tau \,\big] $$

El reto es **estimar y actualizar** $B_k$ cuando el fondo cambia lentamente (sombras, nubes, hojas que se mueven, cambio de luz).

**(a) Media móvil exponencial (Running Average).** Actualizamos el fondo como un promedio ponderado recursivo:

$$ B_k = \alpha\, I_k + (1-\alpha)\, B_{k-1}, \qquad 0 < \alpha \ll 1 $$

$\alpha$ es la **tasa de aprendizaje**: grande → el fondo se adapta rápido (pero "absorbe" objetos que se detienen); pequeño → fondo estable pero lento a cambios reales de iluminación.

**(b) Mezcla de Gaussianas — MOG / MOG2 (Stauffer & Grimson, 1999).** En escenas reales un píxel del fondo no tiene un solo valor (p. ej. hojas moviéndose, agua, una pantalla). Se modela la **distribución** de intensidad de cada píxel como una **mezcla de $K$ gaussianas** (típicamente $K=3$ a $5$):

$$ P(I_t) = \sum_{m=1}^{K} \omega_{m,t}\; \mathcal{N}\!\big(I_t \,\big|\, \mu_{m,t},\, \Sigma_{m,t}\big) $$

donde $\omega_{m,t}$ son los pesos ($\sum_m \omega_{m,t}=1$). Para cada nuevo valor $I_t$:

1. Se busca la gaussiana $m$ que **empareja** con él: $|I_t - \mu_{m,t}| < 2.5\,\sigma_{m,t}$.
2. Si empareja, se actualizan sus parámetros:
$$ \omega_{m,t} = (1-\alpha)\,\omega_{m,t-1} + \alpha $$
$$ \mu_{m,t} = (1-\rho)\,\mu_{m,t-1} + \rho\, I_t, \qquad \rho = \alpha\,\mathcal{N}(I_t\mid \mu_m,\sigma_m) $$
$$ \sigma_{m,t}^2 = (1-\rho)\,\sigma_{m,t-1}^2 + \rho\,(I_t-\mu_{m,t})^2 $$
3. Las gaussianas con **más peso y menor varianza** (ordenadas por $\omega/\sigma$) se consideran *fondo*; las demás, *primer plano*.

**MOG2** (Zivkovic, 2004) mejora el método seleccionando automáticamente el número de componentes por píxel y detectando **sombras**. Es el estándar en OpenCV (`cv2.createBackgroundSubtractorMOG2`).

**(c) KNN** (`cv2.createBackgroundSubtractorKNN`): clasifica un píxel como fondo si la mayoría de sus $K$ vecinos más cercanos (en el historial de valores) están cerca. Bueno cuando el número de píxeles de primer plano es bajo.

**Post-procesamiento morfológico** (común a todos). La máscara cruda tiene ruido. Se limpia con:
- **Apertura** (erosión + dilatación): elimina puntos de ruido aislados.
- **Cierre** (dilatación + erosión): rellena huecos dentro de los objetos.

$$ M_{\text{limpia}} = \big( (M \ominus b) \oplus b \big) \quad\text{(apertura)}, \qquad \big( (M \oplus b) \ominus b \big)\quad\text{(cierre)} $$

Luego se extraen **contornos / componentes conexas** y se filtran por área para obtener las *bounding boxes* de los objetos.

### 1.2.3 Flujo óptico (Optical Flow)

El flujo óptico es el campo vectorial $\vec{v}(x,y) = (u, v)$ que describe el **movimiento aparente** de cada píxel entre dos frames. No mide el movimiento real 3D, sino el **cambio de patrón de brillo** en el plano imagen.

**Hipótesis de constancia del brillo (Brightness Constancy).** Un punto de la escena conserva su intensidad al desplazarse un pequeño $(\mathrm dx, \mathrm dy)$ en un tiempo $\mathrm dt$:

$$ I(x, y, t) = I(x + \mathrm dx,\; y + \mathrm dy,\; t + \mathrm dt) $$

Expandiendo el lado derecho en **serie de Taylor** de primer orden:

$$ I(x+\mathrm dx, y+\mathrm dy, t+\mathrm dt) \approx I(x,y,t) + \frac{\partial I}{\partial x}\mathrm dx + \frac{\partial I}{\partial y}\mathrm dy + \frac{\partial I}{\partial t}\mathrm dt $$

Igualando y cancelando $I(x,y,t)$, luego dividiendo por $\mathrm dt$:

$$ \boxed{\; I_x\, u + I_y\, v + I_t = 0 \;} \qquad \text{(Ecuación de restricción del flujo óptico, OFCE)} $$

donde $u = \mathrm dx/\mathrm dt$, $v = \mathrm dy/\mathrm dt$, y $I_x, I_y, I_t$ son las derivadas parciales (gradiente espacial y temporal), que se estiman por diferencias finitas.

En forma compacta: $\nabla I \cdot \vec{v} = -I_t$.

> **El problema de apertura.** Una sola ecuación con **dos incógnitas** $(u,v)$ está *subdeterminada*. Solo podemos recuperar la componente del movimiento **paralela al gradiente** (perpendicular a los bordes). La componente a lo largo del borde es invisible localmente. Por eso todos los métodos añaden una **suposición extra**.

**(a) Lucas–Kanade (método local, flujo disperso).** Suposición: el flujo es **constante dentro de una ventana** $\mathcal{W}$ de $n = w\times w$ píxeles alrededor del punto. Esto da $n$ ecuaciones para 2 incógnitas (sistema sobredeterminado):

$$
\underbrace{\begin{bmatrix} I_x(p_1) & I_y(p_1) \\ \vdots & \vdots \\ I_x(p_n) & I_y(p_n) \end{bmatrix}}_{A}
\begin{bmatrix} u \\ v \end{bmatrix}
= \underbrace{-\begin{bmatrix} I_t(p_1) \\ \vdots \\ I_t(p_n) \end{bmatrix}}_{b}
$$

Se resuelve por **mínimos cuadrados** ($\min \|A\vec v - b\|^2$), cuya solución es la ecuación normal:

$$ \vec{v} = (A^\top A)^{-1} A^\top b $$

$$
\begin{bmatrix} u \\ v \end{bmatrix} =
\begin{bmatrix} \sum I_x^2 & \sum I_x I_y \\ \sum I_x I_y & \sum I_y^2 \end{bmatrix}^{-1}
\begin{bmatrix} -\sum I_x I_t \\ -\sum I_y I_t \end{bmatrix}
$$

La matriz $A^\top A$ es la **matriz de estructura** (la misma del detector de esquinas de Harris). El sistema es resoluble solo si es **invertible y bien condicionada**, es decir, cuando sus dos autovalores $\lambda_1, \lambda_2$ son grandes → **esquinas**. Por eso Lucas-Kanade se aplica sobre *buenos puntos a seguir* (`cv2.goodFeaturesToTrack`, método Shi-Tomasi).

**Pirámides.** La aproximación de Taylor solo vale para desplazamientos **pequeños** (≈1 px). Para movimientos grandes se usa una **pirámide de imágenes** (multi-resolución): se estima el flujo en la escala más gruesa y se refina hacia la más fina (`cv2.calcOpticalFlowPyrLK`).

**(b) Horn–Schunck (método global, flujo denso).** En vez de una ventana, impone **suavidad global**: el campo de flujo debe variar poco entre píxeles vecinos. Minimiza un funcional de energía con un término de datos (OFCE) y uno de regularización:

$$ E(u,v) = \iint \underbrace{(I_x u + I_y v + I_t)^2}_{\text{datos}} + \underbrace{\lambda\,\big( \|\nabla u\|^2 + \|\nabla v\|^2 \big)}_{\text{suavidad}} \; \mathrm dx\, \mathrm dy $$

$\lambda$ regula el peso de la suavidad. Minimizando con cálculo de variaciones (ecuaciones de Euler-Lagrange) se obtiene un esquema **iterativo** de Gauss-Seidel:

$$ u^{(n+1)} = \bar{u}^{(n)} - \frac{I_x(I_x \bar u^{(n)} + I_y \bar v^{(n)} + I_t)}{\lambda^{2} + I_x^2 + I_y^2} $$
$$ v^{(n+1)} = \bar{v}^{(n)} - \frac{I_y(I_x \bar u^{(n)} + I_y \bar v^{(n)} + I_t)}{\lambda^{2} + I_x^2 + I_y^2} $$

donde $\bar u, \bar v$ son promedios locales. Produce flujo **denso** (un vector por píxel).

**(c) Farnebäck (flujo denso práctico).** Aproxima el vecindario de cada píxel con un **polinomio cuadrático** $I(\mathbf x) \approx \mathbf x^\top A \mathbf x + \mathbf b^\top \mathbf x + c$ y estima el desplazamiento comparando los coeficientes polinomiales entre frames. Es el flujo denso estándar de OpenCV (`cv2.calcOpticalFlowFarneback`). El campo se visualiza con **HSV**: el *tono* codifica la dirección del movimiento y la *saturación/valor* su magnitud.

---

## 1.3 Seguimiento (Tracking)

Detectar movimiento no basta: necesitamos **asignar una identidad** a cada objeto y seguir su **trayectoria** $\{(x_k, y_k)\}$. Problema formal:

> Dado el estado de uno o varios objetos en el frame $k$, estimar su estado en el frame $k+1$, manteniendo la **identidad** consistente pese a oclusiones, cambios de apariencia y ruido.

Dos grandes enfoques:

- **Generativo / por apariencia:** modela la apariencia del objeto y busca en el frame siguiente la región más parecida (Mean-Shift, CamShift, filtros de correlación KCF/CSRT).
- **Por estimación de estado (filtrado Bayesiano):** modela la *dinámica* del objeto y predice su posición (Kalman, filtro de partículas), corrigiendo con las observaciones.

### 1.3.1 Mean-Shift y CamShift

**Mean-Shift** es un algoritmo de ascenso de gradiente que busca el **máximo local de una densidad**. En tracking, la "densidad" es un **histograma de color** (p. ej. del canal H en HSV) del objeto. Pasos:

1. En el primer frame se toma la región del objeto y se calcula su histograma modelo $q$.
2. En el frame nuevo se calcula la **back-projection**: para cada píxel, la probabilidad de pertenecer al objeto según $q$.
3. Mean-Shift desplaza iterativamente la ventana hacia el **centroide** de esa probabilidad:

$$ \mathbf{x}^{(n+1)} = \frac{\sum_{i \in \mathcal{W}} \mathbf{x}_i\, w(\mathbf{x}_i)}{\sum_{i \in \mathcal{W}} w(\mathbf{x}_i)} $$

hasta converger ($\|\mathbf x^{(n+1)} - \mathbf x^{(n)}\| < \epsilon$).

**Limitación:** la ventana tiene **tamaño fijo**. Si el objeto se acerca/aleja, falla.

**CamShift** (*Continuously Adaptive Mean-Shift*) resuelve esto: tras converger, **adapta el tamaño y la orientación** de la ventana usando los **momentos** de la distribución:

$$ M_{00} = \sum_{x}\sum_{y} I(x,y), \quad M_{10} = \sum\sum x\,I, \quad M_{01} = \sum\sum y\,I $$

$$ x_c = \frac{M_{10}}{M_{00}}, \qquad y_c = \frac{M_{01}}{M_{00}} $$

El tamaño se escala con $\sqrt{M_{00}}$ y la orientación se obtiene de los momentos de segundo orden. Devuelve una **elipse rotada**.

### 1.3.2 Filtro de Kalman

El **filtro de Kalman** (Kalman, 1960) es el estimador óptimo (mínimo error cuadrático medio) para un sistema **lineal** con ruido **gaussiano**. Es la columna vertebral de casi todos los trackers modernos.

**Modelo de estado.** Definimos un vector de estado; para seguir un punto con velocidad constante:

$$ \mathbf{x}_k = \begin{bmatrix} x \\ y \\ \dot{x} \\ \dot{y} \end{bmatrix} \quad \text{(posición y velocidad)} $$

**Ecuación de transición (modelo de movimiento):**

$$ \mathbf{x}_k = F\,\mathbf{x}_{k-1} + \mathbf{w}_k, \qquad \mathbf{w}_k \sim \mathcal{N}(0, Q) $$

con matriz de transición de **velocidad constante** ($\Delta t$ = tiempo entre frames):

$$ F = \begin{bmatrix} 1 & 0 & \Delta t & 0 \\ 0 & 1 & 0 & \Delta t \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix} $$

**Ecuación de medición (lo que observa el detector — solo posición):**

$$ \mathbf{z}_k = H\,\mathbf{x}_k + \mathbf{r}_k, \qquad \mathbf{r}_k \sim \mathcal{N}(0, R), \qquad H = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \end{bmatrix} $$

- $Q$: covarianza del **ruido de proceso** (incertidumbre del modelo de movimiento).
- $R$: covarianza del **ruido de medición** (cuánto confiamos en el detector).

El filtro alterna dos fases en un ciclo perpetuo:

```mermaid
flowchart LR
    subgraph PRED["🔮 PREDICCIÓN (time update)"]
        P1["x̂⁻ = F·x̂"]
        P2["P⁻ = F·P·Fᵀ + Q"]
    end
    subgraph CORR["✔️ CORRECCIÓN (measurement update)"]
        C1["K = P⁻Hᵀ (HP⁻Hᵀ + R)⁻¹"]
        C2["x̂ = x̂⁻ + K·(z − Hx̂⁻)"]
        C3["P = (I − KH)·P⁻"]
    end
    PRED -->|"estado a priori x̂⁻"| CORR
    CORR -->|"estado a posteriori x̂"| PRED
    Z[["medición z<br/>(del detector)"]] --> CORR
    OCL["oclusión:<br/>sin z → solo predice"] -.-> PRED
```

**🔮 Predicción (time update):**

$$ \hat{\mathbf{x}}_k^{-} = F\,\hat{\mathbf{x}}_{k-1} $$
$$ P_k^{-} = F\,P_{k-1}\,F^\top + Q $$

**✔️ Corrección (measurement update):**

$$ K_k = P_k^{-} H^\top \big( H P_k^{-} H^\top + R \big)^{-1} \qquad \text{(ganancia de Kalman)} $$
$$ \hat{\mathbf{x}}_k = \hat{\mathbf{x}}_k^{-} + K_k\,\big( \mathbf{z}_k - H\hat{\mathbf{x}}_k^{-} \big) $$
$$ P_k = (I - K_k H)\,P_k^{-} $$

**Interpretación de la ganancia $K_k$:** pondera cuánto corregir la predicción con la nueva medición.
- Si el detector es muy fiable ($R$ pequeño) → $K$ grande → se confía en la medición.
- Si el detector es ruidoso ($R$ grande) → $K$ pequeño → se confía en el modelo de movimiento (predicción).

El término $\mathbf{z}_k - H\hat{\mathbf x}_k^-$ es la **innovación** (residuo): la diferencia entre lo medido y lo predicho.

> **Por qué importa:** durante una **oclusión** el detector no da medición; el filtro **sigue prediciendo** con $F$, manteniendo viva la trayectoria hasta que el objeto reaparece. Para movimiento no lineal se usan el **EKF** (Kalman extendido) o **UKF** (unscented).

### 1.3.3 Filtro de partículas (mención)

Cuando la dinámica o el ruido **no son gaussianos**, el filtro de partículas (Condensation) representa la distribución de estado con un conjunto de **muestras ponderadas** (partículas) que se propagan, se pesan según la verosimilitud de la observación y se **remuestrean**. Más general que Kalman, pero computacionalmente más caro.

### 1.3.4 Filtros de correlación (KCF, MOSSE, CSRT)

Trackers modernos de "caja única" muy rápidos. Aprenden un **filtro de correlación** $h$ tal que su correlación con la región del objeto produce un pico. Explotan el **teorema de correlación** para operar en el dominio de Fourier:

$$ g = h \star f \quad\Longleftrightarrow\quad G = H^{*} \odot F $$

(correlación = producto elemento a elemento en frecuencia). En el frame nuevo, el **pico** de la respuesta indica la nueva posición. **KCF** usa el *kernel trick* con matrices circulantes para entrenar sobre miles de muestras desplazadas con muy bajo costo. **CSRT** es más preciso (usa canales HOG + Color Names y confiabilidad espacial) pero más lento. OpenCV los provee en `cv2.legacy.TrackerKCF_create()`, `TrackerCSRT_create()`, etc.

### 1.3.5 Tracking multi-objeto (MOT) y asociación de datos

Seguir **varios** objetos simultáneamente añade el problema de **asociación de datos**: en el frame $k+1$ hay $N$ predicciones (tracks) y $M$ detecciones nuevas → *¿cuál detección corresponde a cuál track?*

**(a) Métrica de solape — IoU (Intersection over Union).** Mide cuánto se superponen dos cajas:

$$ \text{IoU}(A, B) = \frac{\text{Área}(A \cap B)}{\text{Área}(A \cup B)} \in [0, 1] $$

**(b) Matriz de costo.** Se construye una matriz $C \in \mathbb{R}^{N\times M}$ donde $C_{ij}$ es el costo de asociar el track $i$ con la detección $j$, p. ej. $C_{ij} = 1 - \text{IoU}_{ij}$ (o la distancia de Mahalanobis + distancia de apariencia en DeepSORT).

**(c) Algoritmo Húngaro (Kuhn–Munkres).** Encuentra la asignación de **costo total mínimo** en tiempo polinómico $O(n^3)$:

$$ \min_{X}\; \sum_{i}\sum_{j} C_{ij}\,X_{ij}, \qquad X_{ij}\in\{0,1\},\ \sum_j X_{ij}\le 1,\ \sum_i X_{ij}\le 1 $$

En Python: `scipy.optimize.linear_sum_assignment`.

### 1.3.6 Paradigma moderno: Tracking-by-Detection

El ciclo que ejecuta un tracker multi-objeto en **cada frame**:

```mermaid
flowchart LR
    A[Frame k] --> B[DETECCIÓN<br/>MOG2 o YOLO]
    B --> D{ASOCIACIÓN<br/>IoU + Húngaro}
    C[Tracks k-1] --> P[PREDICCIÓN<br/>Kalman: x̂⁻ = F·x̂]
    P --> D
    D -->|emparejado| E[CORRECCIÓN<br/>x̂ = x̂⁻ + K·innovación]
    D -->|detección sin track| F[ALTA<br/>nuevo ID]
    D -->|track sin detección| G[perdidos++ / BAJA]
    E --> H[Tracks k<br/>IDs estables]
    F --> H
    G --> H
    H -.realimenta.-> C
```

Los sistemas estado-del-arte **separan** detección y seguimiento:

1. Un **detector profundo** (YOLO, Faster R-CNN, RT-DETR) localiza objetos en **cada frame**.
2. Un **asociador** vincula las detecciones entre frames para formar trayectorias con identidad.

**SORT** (*Simple Online and Realtime Tracking*, 2016): Kalman (velocidad constante) para predecir + IoU + Húngaro para asociar. Muy rápido, pero pierde identidades tras oclusiones largas.

**DeepSORT** (2017): añade un **descriptor de apariencia** (una CNN de re-identificación que produce un embedding por objeto). La asociación combina:
- distancia de **movimiento** (Mahalanobis sobre el estado de Kalman), y
- distancia de **apariencia** (coseno entre embeddings).

Esto permite recuperar la identidad tras oclusiones → mucho menos *ID switches*.

**ByteTrack** (2021): observación clave — **no descartar las detecciones de baja confianza**. Asocia primero las de alta confianza y luego usa las de baja confianza para recuperar objetos ocluidos/parcialmente detectados. Simple y estado del arte en MOTA.

### 1.3.7 Evaluación de tracking (métricas MOT)

- **MOTP** (*Multiple Object Tracking Precision*): precisión de localización, promedio del solape de los emparejamientos correctos.
- **MOTA** (*Multiple Object Tracking Accuracy*): penaliza los tres tipos de error acumulados en el tiempo:

$$ \text{MOTA} = 1 - \frac{\sum_k \big( \text{FN}_k + \text{FP}_k + \text{IDSW}_k \big)}{\sum_k \text{GT}_k} $$

donde FN = falsos negativos, FP = falsos positivos, IDSW = cambios de identidad, GT = objetos reales.
- **IDF1**: F1 sobre la identidad correctamente asignada (mide la *consistencia* de las identidades a lo largo del video, no solo la detección por frame).

---

## 1.4 Tabla comparativa de métodos

| Técnica | Tipo | Salida | Ventaja | Limitación |
|---------|------|--------|---------|-----------|
| Frame differencing | Detección | Máscara | Trivial, rápido, adaptable | Ghosting, estela; falla si el objeto se detiene |
| Running average | Detección | Máscara | Simple, poca memoria | Absorbe objetos lentos; sensible a luz |
| MOG2 / KNN | Detección | Máscara | Modela fondos multimodales y sombras | Costo; "fantasmas" iniciales |
| Lucas-Kanade | Flujo disperso | Vectores en esquinas | Preciso en buenos puntos; rápido | Solo movimientos pequeños; problema de apertura |
| Horn-Schunck / Farnebäck | Flujo denso | Campo por píxel | Movimiento completo de la escena | Costoso; difuso en bordes |
| Mean-Shift / CamShift | Tracking apariencia | Ventana/elipse | Rápido, robusto a deformación | Depende del color; falla con fondos similares |
| KCF / CSRT | Tracking correlación | Caja | Muy rápido (KCF) / preciso (CSRT) | Single-object; se pierde en oclusión larga |
| Filtro de Kalman | Estimación de estado | Estado (pos+vel) | Óptimo lineal-gaussiano; sobrevive oclusiones | Supone dinámica lineal/gaussiana |
| SORT | MOT | Trayectorias+ID | Tiempo real, simple | ID switches en oclusiones |
| DeepSORT / ByteTrack | MOT | Trayectorias+ID | Robusto a oclusión; SOTA | Requiere detector y (DeepSORT) red de Re-ID |

---

## 1.5 Síntesis

1. Un video es una señal $I(x,y,t)$; el movimiento está en su variación temporal.
2. **Detectar movimiento** = separar primer plano de fondo (differencing → running average → MOG2/KNN) o estimar el **flujo óptico** (Lucas-Kanade local, Farnebäck denso), ambos derivados de la **hipótesis de constancia del brillo** y su ecuación $I_x u + I_y v + I_t = 0$.
3. **Seguir** = estimar estado en el tiempo. El **Filtro de Kalman** (predicción/corrección) es la pieza matemática central; la **asociación de datos** (IoU + Húngaro) extiende el seguimiento a múltiples objetos.
4. El estado del arte (**SORT → DeepSORT → ByteTrack**) sigue el paradigma *tracking-by-detection*: detector profundo por frame + asociación robusta con movimiento y apariencia.

> **Continúa en:** [`02_Simulacion_Digital/`](02_Simulacion_Digital/) para ver cada método funcionando en código.
