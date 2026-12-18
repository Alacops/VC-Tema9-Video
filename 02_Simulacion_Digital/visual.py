"""
visual.py — Utilidades de VISUALIZACIÓN para demos de alto impacto.

Añade un HUD (heads-up display) de aspecto profesional a cualquier demo:
paneles translúcidos con esquinas redondeadas, medidor de FPS, chips de texto,
estelas (trails) con desvanecido y una paleta coherente con las diapositivas.

Importar en cualquier script:
    import visual as vz
    hud = vz.FPS()
    ...
    vz.panel(frame, (10, 10), (260, 90), alpha=0.55)
    vz.chip(frame, "SORT", (20, 20), vz.OCEAN)
    fps = hud.tick()

Paleta alineada con Diapositivas_Tema9_Video.html (tema "ocean/verde").
Colores en BGR (formato de OpenCV).
"""
import cv2
import numpy as np
import time
import colorsys

# --- Paleta (BGR) ---
OCEAN = (196, 162, 23)     # #17A2C4
VERDE = (142, 201, 54)     # #36C98E
WARN = (65, 179, 224)      # #E0B341
BAD = (90, 106, 224)       # #E06A5A
INK = (247, 245, 234)      # #EAF5F7
MUTED = (190, 178, 143)    # #8FB2BE
DEEP = (94, 74, 10)        # #0A4A5E


def panel(img, p1, p2, color=(28, 18, 7), alpha=0.55, radius=14, borde=OCEAN):
    """Dibuja un panel translúcido con esquinas redondeadas y borde fino."""
    x1, y1 = p1
    x2, y2 = p2
    overlay = img.copy()
    _rect_redondeado(overlay, (x1, y1), (x2, y2), color, -1, radius)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    _rect_redondeado(img, (x1, y1), (x2, y2), borde, 1, radius)


def _rect_redondeado(img, p1, p2, color, grosor, r):
    x1, y1 = p1
    x2, y2 = p2
    if grosor < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, grosor)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, grosor)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, grosor)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, grosor)
    for cx, cy, a in [(x1 + r, y1 + r, 180), (x2 - r, y1 + r, 270),
                      (x2 - r, y2 - r, 0), (x1 + r, y2 - r, 90)]:
        cv2.ellipse(img, (cx, cy), (r, r), a, 0, 90, color,
                    grosor if grosor > 0 else -1)


def chip(img, texto, org, color=VERDE, escala=0.5):
    """Etiqueta tipo 'chip' con contorno: texto en MAYÚSCULAS sobre fondo tenue."""
    x, y = org
    (w, h), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, 1)
    cv2.rectangle(img, (x - 6, y - h - 7), (x + w + 6, y + 6),
                  (color[0] // 5, color[1] // 5, color[2] // 5), -1)
    cv2.rectangle(img, (x - 6, y - h - 7), (x + w + 6, y + 6), color, 1)
    cv2.putText(img, texto, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, 1,
                cv2.LINE_AA)


def texto(img, s, org, color=INK, escala=0.6, grosor=2, sombra=True):
    """Texto antialiased con sombra para legibilidad sobre cualquier fondo."""
    x, y = org
    if sombra:
        cv2.putText(img, s, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX, escala,
                    (0, 0, 0), grosor + 1, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, grosor,
                cv2.LINE_AA)


def caja_elegante(img, x, y, w, h, color, label=None, grosor=2, punteada=False):
    """Bounding box con esquinas resaltadas (estilo 'target') y etiqueta."""
    l = max(12, min(w, h) // 4)  # largo de las esquinas
    if punteada:
        _rect_punteado(img, x, y, w, h, color, grosor)
    else:
        for (xa, ya, xb, yb) in [
            (x, y, x + l, y), (x, y, x, y + l),
            (x + w - l, y, x + w, y), (x + w, y, x + w, y + l),
            (x, y + h - l, x, y + h), (x, y + h, x + l, y + h),
            (x + w - l, y + h, x + w, y + h), (x + w, y + h - l, x + w, y + h)]:
            cv2.line(img, (xa, ya), (xb, yb), color, grosor, cv2.LINE_AA)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 1, cv2.LINE_AA)
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x, y - th - 8), (x + tw + 10, y), color, -1)
        cv2.putText(img, label, (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1, cv2.LINE_AA)


def _rect_punteado(img, x, y, w, h, color, grosor, paso=8):
    for i in range(x, x + w, paso * 2):
        cv2.line(img, (i, y), (min(i + paso, x + w), y), color, grosor)
        cv2.line(img, (i, y + h), (min(i + paso, x + w), y + h), color, grosor)
    for j in range(y, y + h, paso * 2):
        cv2.line(img, (x, j), (x, min(j + paso, y + h)), color, grosor)
        cv2.line(img, (x + w, j), (x + w, min(j + paso, y + h)), color, grosor)


def estela(img, puntos, color, grosor_max=4):
    """Dibuja una trayectoria con desvanecido: más reciente = más grueso/opaco."""
    n = len(puntos)
    for i in range(1, n):
        frac = i / n
        g = max(1, int(grosor_max * frac))
        c = tuple(int(ci * (0.3 + 0.7 * frac)) for ci in color)
        cv2.line(img, puntos[i - 1], puntos[i], c, g, cv2.LINE_AA)


def color_id(idx):
    """Color BGR distinto y vivo por identidad (rueda HSV determinista)."""
    h = (idx * 0.61803398875) % 1.0           # razón áurea → buena separación
    r, g, b = colorsys.hsv_to_rgb(h, 0.65, 1.0)
    return (int(b * 255), int(g * 255), int(r * 255))


class FPS:
    """Medidor de FPS suavizado (media móvil exponencial)."""
    def __init__(self, suavizado=0.9):
        self._t = time.time()
        self._fps = 0.0
        self._s = suavizado

    def tick(self):
        ahora = time.time()
        dt = ahora - self._t
        self._t = ahora
        if dt > 0:
            inst = 1.0 / dt
            self._fps = self._s * self._fps + (1 - self._s) * inst if self._fps else inst
        return self._fps


def barra_titulo(img, titulo, subtitulo="", fps=None):
    """Franja superior con título del demo, subtítulo y FPS (opcional)."""
    w = img.shape[1]
    panel(img, (10, 10), (min(w - 10, 430), 74), alpha=0.5, borde=OCEAN)
    chip(img, "TEMA 9 · VIDEO", (24, 36), VERDE, 0.42)
    texto(img, titulo, (24, 62), INK, 0.62, 2)
    if subtitulo:
        texto(img, subtitulo, (200, 36), MUTED, 0.42, 1)
    if fps is not None:
        col = VERDE if fps >= 20 else (WARN if fps >= 10 else BAD)
        texto(img, f"{fps:4.1f} FPS", (w - 130, 44), col, 0.6, 2)
