# 5. Ronda de Preguntas sobre el Tema

Banco de preguntas para la exposición. Las **respuestas** están plegadas tras cada
pregunta (bloque *Respuesta*) para usarlas como autoevaluación o como guía del
expositor. Organizadas por nivel.

---

## 🟢 Nivel conceptual (calentamiento)

**P1. ¿Qué diferencia hay entre "detección de movimiento" y "seguimiento"?**

> **Respuesta.** La detección de movimiento responde *qué* regiones de la escena
> cambian en cada frame (produce una máscara o cajas, sin identidad). El
> seguimiento responde *a dónde va cada objeto y cuál es cuál a lo largo del
> tiempo* (asigna una **identidad persistente** y reconstruye la **trayectoria**).
> Detectar es por-frame; seguir es a-lo-largo-del-tiempo.

**P2. ¿Por qué la diferencia de frames (frame differencing) falla cuando un
objeto se detiene?**

> **Respuesta.** Porque solo detecta *cambios* de intensidad entre frames
> consecutivos. Un objeto quieto no produce diferencia → su máscara es cero y
> "desaparece", aunque siga presente en la escena. La sustracción de fondo lo
> resuelve comparando contra un modelo del fondo, no contra el frame anterior.

**P3. ¿Qué es el "ghosting" o estela en el frame differencing?**

> **Respuesta.** Al restar dos frames aparece movimiento tanto en la posición
> **nueva** como en la **vieja** del objeto (una "sombra" fantasma), y el interior
> de objetos de color uniforme no se detecta (solo los bordes). La diferencia de
> **3 frames** mitiga la estela exigiendo movimiento coherente en dos diferencias.

---

## 🟡 Nivel técnico

**P4. Escribe la ecuación de restricción del flujo óptico y explica de dónde sale.**

> **Respuesta.** $I_x u + I_y v + I_t = 0$. Sale de la **hipótesis de constancia
> del brillo** ($I(x,y,t)=I(x+dx,y+dy,t+dt)$) aplicando una expansión de **Taylor**
> de primer orden y dividiendo por $dt$. Relaciona el gradiente espacial
> $(I_x,I_y)$ y temporal $I_t$ con el vector de flujo $(u,v)$.

**P5. ¿Qué es el "problema de apertura" y cómo lo resuelve Lucas-Kanade?**

> **Respuesta.** La OFCE es **una** ecuación con **dos** incógnitas → está
> subdeterminada; localmente solo se mide la componente del movimiento
> perpendicular a los bordes (la paralela es invisible). Lucas-Kanade **añade la
> suposición** de que el flujo es constante en una ventana de $n$ píxeles, lo que
> da $n$ ecuaciones para 2 incógnitas y se resuelve por **mínimos cuadrados**:
> $v=(A^\top A)^{-1}A^\top b$.

**P6. ¿Por qué Lucas-Kanade se aplica sobre esquinas y no sobre regiones planas o
bordes?**

> **Respuesta.** Porque el sistema necesita que la matriz de estructura $A^\top A$
> sea **invertible y bien condicionada**, lo que ocurre cuando sus dos autovalores
> son grandes → esto define justamente una **esquina** (criterio de Harris/
> Shi-Tomasi). En regiones planas ambos autovalores son ~0 (sin información) y en
> bordes uno es ~0 (problema de apertura).

**P7. Diferencia entre flujo óptico disperso y denso. Da un método de cada uno.**

> **Respuesta.** *Disperso*: estima el flujo solo en un conjunto de puntos
> seleccionados (esquinas) → **Lucas-Kanade**. *Denso*: estima un vector por
> **cada píxel** → **Farnebäck** o **Horn-Schunck**. El disperso es rápido y
> preciso en buenos puntos; el denso da el campo completo pero es más costoso y
> difuso en bordes.

**P8. En sustracción de fondo, ¿qué controla la tasa de aprendizaje $\alpha$ del
running average y qué pasa en los extremos?**

> **Respuesta.** $\alpha$ controla qué tan rápido el modelo de fondo incorpora el
> frame actual ($B_k=\alpha I_k+(1-\alpha)B_{k-1}$). Si $\alpha$ es **grande**, el
> fondo se adapta rápido a cambios de luz pero **"absorbe"** objetos que se mueven
> lento o se detienen. Si es **pequeño**, el fondo es estable pero reacciona
> lento y deja "fantasmas" cuando la escena cambia.

**P9. ¿Por qué MOG2 modela cada píxel con *varias* gaussianas en lugar de una sola?**

> **Respuesta.** Porque muchos fondos reales son **multimodales**: un píxel puede
> alternar entre varios valores legítimos (hojas que se mueven, agua, una pantalla
> parpadeando, luz intermitente). Una sola gaussiana marcaría esas variaciones
> como primer plano; una **mezcla** de gaussianas captura todos esos modos como
> fondo válido.

---

## 🟠 Nivel seguimiento / Kalman

**P10. Explica las dos fases del filtro de Kalman.**

> **Respuesta.** *(1) Predicción:* usando el modelo de movimiento $F$ se estima el
> estado y su incertidumbre antes de ver la medición ($\hat x^- = F\hat x$,
> $P^-=FPF^\top+Q$). *(2) Corrección:* al llegar la medición $z$, se combina con
> la predicción ponderando por la **ganancia de Kalman** $K$ ($\hat x = \hat x^- +
> K(z-H\hat x^-)$). Alterna predecir ↔ corregir en cada frame.

**P11. ¿Qué representa la ganancia de Kalman $K$ y de qué depende?**

> **Respuesta.** Pondera **cuánto confiar en la medición frente a la predicción**.
> Depende de las covarianzas de ruido: si la medición es fiable ($R$ pequeño), $K$
> es grande y se sigue la medición; si el detector es ruidoso ($R$ grande), $K$ es
> pequeño y se confía en el modelo de movimiento.

**P12. ¿Por qué el filtro de Kalman es tan útil durante oclusiones?**

> **Respuesta.** Durante una oclusión **no hay medición**, pero la fase de
> **predicción** sigue ejecutándose: el filtro proyecta la posición con la
> velocidad estimada y mantiene vivo el track. Cuando el objeto reaparece, la
> corrección reengancha la medición → la identidad y la trayectoria sobreviven.
> (Se ve en el script `05_kalman_tracking.py`.)

**P13. Mean-Shift vs CamShift: ¿cuál es la mejora clave?**

> **Respuesta.** Mean-Shift usa una ventana de **tamaño fijo**, así que falla si el
> objeto se acerca o aleja. CamShift (*Continuously Adaptive Mean-Shift*)
> **adapta el tamaño y la orientación** de la ventana en cada frame usando los
> **momentos** de la distribución de probabilidad (back-projection), devolviendo
> una elipse rotada.

---

## 🔴 Nivel multi-objeto / moderno

**P14. En tracking multi-objeto, ¿qué es la "asociación de datos" y cómo se
resuelve de forma óptima?**

> **Respuesta.** Es el problema de decidir **qué detección del frame actual
> corresponde a qué track existente**. Se construye una **matriz de costo** (p. ej.
> $C_{ij}=1-\text{IoU}$) y se resuelve con el **algoritmo Húngaro**
> (Kuhn-Munkres), que encuentra la asignación de **costo total mínimo** en
> $O(n^3)$ (`scipy.optimize.linear_sum_assignment`).

**P15. Define IoU y por qué sirve como costo de asociación.**

> **Respuesta.** $\text{IoU}=\dfrac{\text{área}(A\cap B)}{\text{área}(A\cup B)}\in[0,1]$.
> Mide el **solape** entre dos cajas. Dos cajas del mismo objeto en frames
> consecutivos se solapan mucho (IoU alto); usando $1-\text{IoU}$ como costo, el
> emparejamiento de menor costo es el de mayor solape → la misma identidad.

**P16. ¿Qué significa "tracking-by-detection" y qué ventaja tiene?**

> **Respuesta.** Separar el problema en dos: un **detector** (típicamente profundo,
> YOLO) encuentra objetos en **cada frame**, y un **asociador** los enlaza entre
> frames. Ventaja: aprovecha detectores muy precisos y desacopla "qué hay" de
> "cómo se enlaza", permitiendo mejorar cada parte por separado. Es el paradigma de
> SORT, DeepSORT y ByteTrack.

**P17. ¿Qué añade DeepSORT sobre SORT y qué problema resuelve?**

> **Respuesta.** DeepSORT añade un **descriptor de apariencia** (embedding de una
> CNN de re-identificación) a la asociación, que SORT hace solo con movimiento
> (Kalman + IoU). Esto resuelve los **ID switches** tras oclusiones largas: aunque
> el objeto reaparezca lejos de donde se predijo, su apariencia permite
> reconocerlo y recuperar su identidad.

**P18. ¿Cuál es la idea central de ByteTrack?**

> **Respuesta.** **No descartar las detecciones de baja confianza.** Primero asocia
> las detecciones de alta confianza; luego, con las de baja confianza (objetos
> parcialmente ocluidos o borrosos), intenta recuperar los tracks que quedaron sin
> emparejar. Simple, sin red de apariencia, y logra MOTA de estado del arte.

**P19. Nombra las tres componentes de error que penaliza la métrica MOTA.**

> **Respuesta.** Falsos negativos (**FN**, objetos reales no detectados), falsos
> positivos (**FP**, detecciones espurias) y cambios de identidad (**IDSW**, un
> track que cambia de ID). $\text{MOTA}=1-\frac{\sum(FN+FP+IDSW)}{\sum GT}$.

---

## 💭 Preguntas abiertas / de discusión (sin respuesta única)

**P20.** Si tuvieras que contar personas en el **mercado de San Pedro** (cámara
alta, mucha gente, oclusiones constantes), ¿elegirías MOG2+SORT o YOLO+ByteTrack?
Justifica en términos de oclusión, densidad y costo computacional.

**P21.** Una cámara en exteriores sufre cambios de iluminación (nubes), sombras y
hojas que se mueven con el viento. ¿Qué técnicas y parámetros del tema ayudarían a
que el sistema de detección no genere falsos positivos?

**P22.** El flujo óptico asume **constancia del brillo**. ¿En qué situaciones reales
se viola esa hipótesis y cómo afectaría a Lucas-Kanade? (pistas: cambios de luz,
reflejos, objetos sin textura).

**P23.** ¿Por qué un sistema de velocidad por cámara mide peor la velocidad de los
objetos **lejanos** (parte alta de la imagen) que los cercanos? Relaciónalo con la
perspectiva y la resolución espacial (metros por píxel).

---

### 📝 Sugerencia para la exposición
Usa las preguntas **P1–P3** para abrir (enganchar a la clase), desarrolla **P4–P13**
mientras muestras los scripts corriendo en vivo, reserva **P14–P19** para la parte
moderna, y cierra con **una** pregunta abierta (P20–P23) como debate.
