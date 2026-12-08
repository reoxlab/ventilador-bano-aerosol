#!/usr/bin/env python3
"""Render del vídeo Reox Lab ventilador-bano-aerosol v1.0.0 (1080×1920, 45 s, 30 fps).

Lee los campos de tinte de los dos casos AeroJAX (campos_off.npz,
campos_on.npz) y los números medidos, y compone el vídeo: panel
de código con el script real, el cuarto con sus medidas, los dos
paneles lado a lado con la gráfica animada (0-60 s), el fotograma
final con los números medidos y la tarjeta de suscripción.

Uso: python3 render.py
Escribe video/ventilador-bano-aerosol-9x16-v100.mp4 (con la música
de audio.py) y frames/codigo_mostrado.json (líneas mostradas).
"""

import json
import os
import subprocess
import sys

import numpy as np
import pygame

# --- Parámetros del vídeo ---
ANCHO, ALTO = 1080, 1920
FPS = 30
DURACION = 45.0
N_FRAMES = int(FPS * DURACION)

# --- Colores de marca Reox Lab ---
VINO = (128, 0, 30)
DORADO = (204, 167, 87)
CARBON = (19, 19, 21)
BLANCO = (255, 255, 255)
GRIS = (180, 180, 180)
GRIS_OSCURO = (110, 110, 110)
VERDE = (0, 200, 100)
ROJO = (255, 60, 60)
ROSA_BANDA = (255, 170, 190)
AMARILLO_BANDA = (255, 220, 120)
TEAL_BANDA = (120, 220, 200)

# --- Escala de color del aerosol (compartida por los dos paneles) ---
# Concentración en x10^3 partículas/L, 0-10 (igual que la gráfica).
C_MAX_ESCALA = 10.0
C_REF = 120.0  # x10^3/L cuando c = 1 (núcleo de la pluma)


def mapa_color(conc):
    """Mapa de color del aerosol: azul (0) → cian → verde → amarillo → naranja → rojo (10).

    conc: matriz de concentración en x10^3/L. Devuelve RGB uint8.
    Es la misma escala en los dos paneles (SPEC test 1 y 6).
    """
    v = np.clip(np.asarray(conc) / C_MAX_ESCALA, 0.0, 1.0)
    puntos = [(0.0, (10, 40, 140)), (0.15, (0, 120, 220)),
              (0.35, (0, 200, 160)), (0.55, (140, 210, 40)),
              (0.7, (255, 220, 0)), (0.85, (255, 120, 0)),
              (1.0, (255, 30, 30))]
    rgb = np.zeros(v.shape + (3,), dtype=np.uint8)
    for canal in range(3):
        xp = [p[0] for p in puntos]
        fp = [p[1][canal] for p in puntos]
        rgb[..., canal] = np.interp(v, xp, fp).astype(np.uint8)
    return rgb


def cargar_caso(ruta):
    """Carga un .npz de la simulación (tiempos, medias, campos, números)."""
    d = np.load(ruta, allow_pickle=False)
    numeros = json.loads(str(d["numeros"]))
    return {"tiempos": d["tiempos"], "medias": d["medias"],
            "campos": d["campos"], "t_campos": d["t_campos"],
            "numeros": numeros}


def texto(surf, cadena, fuente, color, centro):
    """Dibuja un texto centrado en una posición."""
    img = fuente.render(cadena, True, color)
    rect = img.get_rect(center=centro)
    surf.blit(img, rect)
    return rect


def dibujar_cuarto(surf, campo_c, x0, y0, ancho_px, alto_px, resaltar_vent):
    """Dibuja un panel del cuarto con el campo de aerosol.

    campo_c: tinte c (0..1) en (nx, ny). El panel es el corte 2D
    del cuarto (2,5 m de ancho x 2,0 m de alto). Dibuja el suelo,
    el inodoro (blanco), el extractor (blanco, en el techo) y el
    campo de color. resaltar_vent: si True, marca el extractor en
    verde (encendido); si no, en gris (apagado).
    """
    nx, ny = campo_c.shape
    conc = np.asarray(campo_c, dtype=np.float64) * C_REF
    rgb = mapa_color(conc)
    # La matriz es (x, y): pygame la quiere (ancho, alto) con y
    # hacia abajo, así que se invierte el eje vertical.
    rgb = rgb[:, ::-1, :]
    img = pygame.surfarray.make_surface(rgb)
    img = pygame.transform.smoothscale(img, (ancho_px, alto_px))
    surf.blit(img, (x0, y0))
    # Marco del cuarto.
    pygame.draw.rect(surf, BLANCO, (x0, y0, ancho_px, alto_px), 3)
    # Suelo (madera).
    pygame.draw.rect(surf, (150, 100, 50),
                     (x0, y0 + alto_px - 14, ancho_px, 14))
    # Inodoro: taza blanca centrada abajo + cisterna detrás.
    ix0 = x0 + int(1.02 / 2.5 * ancho_px)
    ix1 = x0 + int(1.48 / 2.5 * ancho_px)
    iy_taza = y0 + alto_px - int(0.42 / 2.0 * alto_px)
    pygame.draw.rect(surf, BLANCO, (ix0, iy_taza, ix1 - ix0,
                                    y0 + alto_px - iy_taza))
    pygame.draw.ellipse(surf, (230, 230, 230),
                        (ix0, iy_taza - 12, ix1 - ix0, 24))
    pygame.draw.rect(surf, BLANCO, (ix0, iy_taza - 42, 26, 42))
    # Extractor: rejilla blanca en el centro del techo.
    ex0 = x0 + int(1.15 / 2.5 * ancho_px)
    ex1 = x0 + int(1.35 / 2.5 * ancho_px)
    color_vent = VERDE if resaltar_vent else GRIS
    pygame.draw.rect(surf, (240, 240, 240), (ex0, y0, ex1 - ex0, 18))
    pygame.draw.rect(surf, color_vent, (ex0, y0, ex1 - ex0, 18), 3)
    return


def dibujar_grafica(surf, off, on, t_sim, x0, y0, ancho_px, alto_px,
                    fuente_eje, fuente_leyenda):
    """Dibuja la gráfica animada de concentración 0-60 s.

    off/on: dicts de caso con tiempos y medias. t_sim: tiempo de
    simulación actual (s). Bandas: HIGH (>4, rosa), ELEVATED
    (1-4, amarillo), LOW (<1, teal). Curvas OFF (rojo) y ON
    (verde) hasta t_sim, con la línea FLUSH al inicio y el cursor.
    """
    # Fondo y bandas.
    surf.fill((30, 30, 36), (x0, y0, ancho_px, alto_px))
    def a_y(v):
        """Valor de concentración (0-10) a píxel vertical."""
        return y0 + alto_px - 40 - int(v / 10.0 * (alto_px - 70))
    def a_x(t):
        """Tiempo de simulación (0-60 s) a píxel horizontal."""
        return x0 + 70 + int(t / 60.0 * (ancho_px - 90))
    pygame.draw.rect(surf, (60, 30, 40),
                     (a_x(0), a_y(10), a_x(60) - a_x(0), a_y(4) - a_y(10)))
    pygame.draw.rect(surf, (70, 60, 20),
                     (a_x(0), a_y(4), a_x(60) - a_x(0), a_y(1) - a_y(4)))
    pygame.draw.rect(surf, (20, 60, 55),
                     (a_x(0), a_y(1), a_x(60) - a_x(0), a_y(0) - a_y(1)))
    # Etiquetas de las bandas.
    texto(surf, "HIGH", fuente_leyenda, ROSA_BANDA,
          (a_x(57), a_y(7)))
    texto(surf, "ELEVATED", fuente_leyenda, AMARILLO_BANDA,
          (a_x(55), a_y(2.5)))
    texto(surf, "LOW", fuente_leyenda, TEAL_BANDA,
          (a_x(57), a_y(0.5)))
    # Ejes y marcas.
    pygame.draw.line(surf, GRIS, (a_x(0), a_y(0)), (a_x(60), a_y(0)), 2)
    pygame.draw.line(surf, GRIS, (a_x(0), a_y(0)), (a_x(0), a_y(10)), 2)
    for v in (0, 1, 4, 10):
        texto(surf, "%d" % v, fuente_eje, GRIS, (x0 + 35, a_y(v)))
    for t in (0, 20, 40, 60):
        texto(surf, "%d s" % t, fuente_eje, GRIS, (a_x(t), y0 + alto_px - 18))
    texto(surf, "aerosol en el aire (x10³ partículas/L)",
          fuente_leyenda, GRIS, (x0 + ancho_px // 2, y0 + 22))
    # Línea FLUSH (descarga) al inicio.
    pygame.draw.line(surf, BLANCO, (a_x(0), a_y(0)), (a_x(0), a_y(10)), 2)
    texto(surf, "FLUSH", fuente_leyenda, BLANCO, (a_x(4), a_y(9.2)))
    # Curvas hasta t_sim.
    for caso, color in ((off, ROJO), (on, VERDE)):
        ts = caso["tiempos"]
        ms = caso["medias"]
        idx = ts <= t_sim
        if np.sum(idx) < 2:
            continue
        pts = [(a_x(tt), a_y(mm)) for tt, mm in zip(ts[idx], ms[idx])]
        pygame.draw.lines(surf, color, False, pts, 4)
    # Cursor del tiempo actual.
    pygame.draw.line(surf, BLANCO, (a_x(t_sim), a_y(0)),
                     (a_x(t_sim), a_y(10)), 2)
    # Valores en vivo junto al cursor.
    v_off = float(np.interp(t_sim, off["tiempos"], off["medias"]))
    v_on = float(np.interp(t_sim, on["tiempos"], on["medias"]))
    texto(surf, "OFF %.1f" % v_off, fuente_leyenda, ROJO,
          (a_x(min(t_sim + 8, 52)), a_y(8.6)))
    texto(surf, "ON %.1f" % v_on, fuente_leyenda, VERDE,
          (a_x(min(t_sim + 8, 52)), a_y(7.6)))
    # Cociente en vivo.
    if v_on > 0.05:
        texto(surf, "OFF/ON = %.1fx" % (v_off / v_on), fuente_leyenda,
              DORADO, (a_x(30), a_y(9.2)))


def main():
    """Compone los 1.350 fotogramas y monta el vídeo con ffmpeg."""
    off = cargar_caso("campos_off.npz")
    on = cargar_caso("campos_on.npz")
    res_off = off["numeros"]
    res_on = on["numeros"]

    pygame.init()
    pygame.font.init()

    def cargar_fuente(rutas, tamano, negrita=False):
        """Carga la primera fuente existente de la lista."""
        for ruta in rutas:
            if os.path.exists(ruta):
                return pygame.font.Font(ruta, tamano)
        return pygame.font.SysFont("sans", tamano, bold=negrita)

    montserrat = ["/home/rixuko/.fonts/Montserrat-Variable.ttf",
                  "/usr/share/fonts/truetype/montserrat/"
                  "Montserrat-Bold.ttf"]
    fuente_titulo = cargar_fuente(montserrat, 62, negrita=True)
    fuente_grande = cargar_fuente(montserrat, 50, negrita=True)
    fuente_texto = cargar_fuente(montserrat, 38)
    fuente_chica = cargar_fuente(montserrat, 30)
    fuente_eje = cargar_fuente(montserrat, 26)
    fuente_leyenda = cargar_fuente(montserrat, 28, negrita=True)
    fuente_codigo = cargar_fuente(
        ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"], 25)

    logo = None
    for ruta_logo in ("assets-logo-v2.png", "../assets-logo-v2.png",
                      "/home/rixuko/flor-mandala-neon/assets/logo-v2.png"):
        if os.path.exists(ruta_logo):
            logo = pygame.image.load(ruta_logo)
            logo = pygame.transform.smoothscale(logo, (90, 90))
            break

    # Código fuente real (simulacion.py) para el panel 0-12 s.
    with open("simulacion.py", encoding="utf-8") as f:
        lineas_codigo = f.read().splitlines()
    # Colapsa las líneas larguísimas del docstring inicial.
    items_codigo = [("cabecera", "simulacion.py — AeroJAX LBM D2Q9 + LES")]
    for linea in lineas_codigo:
        items_codigo.append(("codigo", linea))

    os.makedirs("frames", exist_ok=True)
    os.makedirs("video", exist_ok=True)
    lineas_mostradas = set()
    manifiesto = {"escala_color_max": C_MAX_ESCALA, "c_ref": C_REF,
                  "paneles_misma_escala": True}

    def cabecera(surf, titulo):
        """Cabecera común: logo + REOX LAB + título del vídeo."""
        if logo is not None:
            surf.blit(logo, (30, 25))
        texto(surf, "REOX LAB", fuente_titulo, DORADO, (ANCHO // 2, 70))
        texto(surf, titulo, fuente_texto, BLANCO, (ANCHO // 2, 130))

    def pie_credito(surf):
        """Crédito de la herramienta en la parte inferior."""
        texto(surf, "Simulado con AeroJAX", fuente_texto, GRIS,
              (ANCHO // 2, ALTO - 55))

    def campo_en(t_sim, caso):
        """Campo de tinte del caso en el tiempo de simulación dado."""
        idx = int(np.clip(t_sim / 0.5, 0, len(caso["t_campos"]) - 1))
        return caso["campos"][idx]

    for i in range(N_FRAMES):
        t = i / FPS
        surf = pygame.Surface((ANCHO, ALTO))
        surf.fill(CARBON)

        if t < 12.0:
            # Panel de código: todo simulacion.py, con desplazamiento.
            cabecera(surf, "VENTILADOR DEL BAÑO: APAGADO vs ENCENDIDO")
            texto(surf, "El caso AeroJAX completo", fuente_grande,
                  BLANCO, (ANCHO // 2, 200))
            # El desplazamiento completa en 11 s para que el último
            # fotograma del panel muestre las últimas líneas.
            progreso = min(t / 11.0, 1.0)
            lineas_por_pantalla = 46
            max_inicio = max(len(items_codigo) - lineas_por_pantalla, 1)
            inicio = int(progreso * max_inicio)
            y = 260
            for k, (tipo, contenido) in enumerate(
                    items_codigo[inicio:inicio + lineas_por_pantalla]):
                if y >= ALTO - 120:
                    break
                if tipo == "cabecera":
                    texto(surf, "— " + contenido + " —", fuente_codigo,
                          DORADO, (ANCHO // 2, y))
                    y += 34
                else:
                    # El ítem 0 es la cabecera; el resto son líneas
                    # del archivo (índice 0-based = ítem - 1).
                    lineas_mostradas.add(inicio + k - 1)
                    img = fuente_codigo.render(
                        "  " + contenido[:80], True, BLANCO)
                    surf.blit(img, (36, y))
                    y += 30
            pie_credito(surf)
        elif t < 14.0:
            # El cuarto y sus medidas declaradas.
            cabecera(surf, "VENTILADOR DEL BAÑO: APAGADO vs ENCENDIDO")
            campo_vacio = np.zeros((200, 160), dtype=np.float16)
            dibujar_cuarto(surf, campo_vacio, 140, 220, 800, 640, False)
            texto(surf, "EL CUARTO", fuente_titulo, BLANCO,
                  (ANCHO // 2, 960))
            filas = [
                ("Volumen", "12,5 m³  (2,5 × 2,0 × 2,5 m)"),
                ("Extractor", "90 m³/h  ·  7,2 renovaciones/h"),
                ("Rejilla", "200 × 200 mm, en el techo"),
                ("Inodoro", "centrado, bajo el extractor"),
                ("Aerosol", "gotas ~10 µm  ·  0,003 m/s"),
            ]
            y = 1080
            for etiqueta, valor in filas:
                texto(surf, etiqueta, fuente_texto, GRIS,
                      (ANCHO // 2, y))
                texto(surf, valor, fuente_grande, DORADO,
                      (ANCHO // 2, y + 58))
                y += 150
            pie_credito(surf)
        elif t < 38.0:
            # Dos paneles + gráfica animada (simulación 0-60 s).
            t_sim = (t - 14.0) / 24.0 * 60.0
            cabecera(surf, "VENTILADOR DEL BAÑO: APAGADO vs ENCENDIDO")
            dibujar_grafica(surf, off, on, t_sim, 40, 190, 1000, 470,
                            fuente_eje, fuente_leyenda)
            # Paneles lado a lado.
            dibujar_cuarto(surf, campo_en(t_sim, off), 40, 700, 490, 392,
                           False)
            dibujar_cuarto(surf, campo_en(t_sim, on), 550, 700, 490, 392,
                           True)
            texto(surf, "VENTILADOR APAGADO", fuente_leyenda, ROJO,
                  (285, 1140))
            texto(surf, "VENTILADOR ENCENDIDO", fuente_leyenda, VERDE,
                  (795, 1140))
            v_off = float(np.interp(t_sim, off["tiempos"], off["medias"]))
            v_on = float(np.interp(t_sim, on["tiempos"], on["medias"]))
            texto(surf, "%.1f x10³/L" % v_off, fuente_grande, ROJO,
                  (285, 1200))
            texto(surf, "%.1f x10³/L" % v_on, fuente_grande, VERDE,
                  (795, 1200))
            texto(surf, "t = %.0f s tras la descarga" % t_sim,
                  fuente_texto, GRIS, (ANCHO // 2, 1300))
            if v_on > 0.05:
                texto(surf, "el encendido lleva %.1fx menos aerosol"
                      % (v_off / v_on), fuente_grande, DORADO,
                      (ANCHO // 2, 1400))
            texto(surf, "La pluma sube igual al principio: el ventilador",
                  fuente_texto, GRIS, (ANCHO // 2, 1520))
            texto(surf, "no la detiene, pero limpia el aire después",
                  fuente_texto, GRIS, (ANCHO // 2, 1580))
            # Barra de color de la escala.
            barra = pygame.Surface((1000, 26))
            for bx in range(1000):
                color = mapa_color(np.array([[bx / 1000.0 * 10.0]]))[0, 0]
                barra.fill(tuple(int(c) for c in color),
                           (bx, 0, 1, 26))
            surf.blit(barra, (40, 1660))
            texto(surf, "0", fuente_eje, GRIS, (40, 1710))
            texto(surf, "aerosol (x10³ partículas/L)", fuente_eje, GRIS,
                  (ANCHO // 2, 1710))
            texto(surf, "10", fuente_eje, GRIS, (1040, 1710))
            pie_credito(surf)
        elif t < 42.0:
            # Fotograma final a 60 s con los números medidos.
            cabecera(surf, "VENTILADOR DEL BAÑO: APAGADO vs ENCENDIDO")
            dibujar_cuarto(surf, campo_en(60.0, off), 40, 220, 490, 392,
                           False)
            dibujar_cuarto(surf, campo_en(60.0, on), 550, 220, 490, 392,
                           True)
            texto(surf, "APAGADO: %.1f" % res_off["c_60s"],
                  fuente_leyenda, ROJO, (285, 660))
            texto(surf, "ENCENDIDO: %.1f" % res_on["c_60s"],
                  fuente_leyenda, VERDE, (795, 660))
            texto(surf, "A LOS 60 S", fuente_titulo, BLANCO,
                  (ANCHO // 2, 780))
            cociente = (res_off["c_60s"] / res_on["c_60s"]
                        if res_on["c_60s"] > 0.05 else float("inf"))
            filas = [
                ("Pico (primeros 10 s)",
                 "OFF %.1f   ·   ON %.1f" % (res_off["pico_10s"],
                                            res_on["pico_10s"])),
                ("A los 24 s",
                 "OFF %.1f   ·   ON %.1f" % (res_off["c_24s"],
                                            res_on["c_24s"])),
                ("A los 30 s",
                 "OFF %.1f   ·   ON %.1f" % (res_off["c_30s"],
                                            res_on["c_30s"])),
                ("A los 60 s",
                 "OFF %.1f   ·   ON %.1f" % (res_off["c_60s"],
                                            res_on["c_60s"])),
                ("Cociente OFF/ON a 60 s",
                 "%.1fx menos aerosol con el ventilador" % cociente),
            ]
            y = 900
            for etiqueta, valor in filas:
                texto(surf, etiqueta, fuente_texto, GRIS,
                      (ANCHO // 2, y))
                texto(surf, valor, fuente_grande, DORADO,
                      (ANCHO // 2, y + 58))
                y += 150
            banda_off = ("HIGH" if res_off["c_60s"] > 4 else
                         "ELEVATED" if res_off["c_60s"] > 1 else "LOW")
            banda_on = ("HIGH" if res_on["c_60s"] > 4 else
                        "ELEVATED" if res_on["c_60s"] > 1 else "LOW")
            # En dos líneas: la frase completa no cabe en 1080 px.
            texto(surf, "A 60 s: apagado en %s" % banda_off,
                  fuente_grande, BLANCO, (ANCHO // 2, 1660))
            texto(surf, "encendido en %s" % banda_on, fuente_grande,
                  BLANCO, (ANCHO // 2, 1720))
            pie_credito(surf)
        else:
            # Tarjeta de suscripción (solo al final) + resultado.
            if logo is not None:
                surf.blit(pygame.transform.smoothscale(logo, (200, 200)),
                          (ANCHO // 2 - 100, 420))
            texto(surf, "REOX LAB", fuente_titulo, DORADO,
                  (ANCHO // 2, 720))
            texto(surf, "Ciencia y tecnología sin humo", fuente_grande,
                  BLANCO, (ANCHO // 2, 840))
            texto(surf, "@reoxlab", fuente_grande, DORADO,
                  (ANCHO // 2, 940))
            cociente = (res_off["c_60s"] / res_on["c_60s"]
                        if res_on["c_60s"] > 0.05 else float("inf"))
            texto(surf, "El ventilador deja %.1fx menos aerosol a 60 s"
                  % cociente, fuente_texto, GRIS, (ANCHO // 2, 1080))
            texto(surf, "Pico %.1f x10³/L en ambos casos: la pluma"
                  % res_off["pico_10s"], fuente_texto, GRIS,
                  (ANCHO // 2, 1160))
            texto(surf, "sube igual; la limpieza viene después",
                  fuente_texto, GRIS, (ANCHO // 2, 1220))
            pie_credito(surf)

        pygame.image.save(surf, "frames/f%04d.png" % i)

    # Manifiesto y líneas de código mostradas (para los tests).
    with open("frames/codigo_mostrado.json", "w",
              encoding="utf-8") as f:
        json.dump({"lineas_mostradas": sorted(lineas_mostradas),
                   "total_lineas_codigo": len(lineas_codigo),
                   "archivo": "simulacion.py"}, f)
    with open("frames/manifiesto.json", "w", encoding="utf-8") as f:
        json.dump(manifiesto, f)
    print("fotogramas: %d, líneas de código mostradas: %d de %d"
          % (N_FRAMES, len(lineas_mostradas), len(lineas_codigo)))

    # Montaje con ffmpeg (música CC0 propia).
    cmd = ["ffmpeg", "-y", "-framerate", str(FPS),
           "-i", "frames/f%04d.png",
           "-i", "audio/ventilador-bano-aerosol-musica.wav",
           "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k",
           "-shortest", "video/ventilador-bano-aerosol-9x16-v100.mp4"]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    print("vídeo escrito: video/ventilador-bano-aerosol-9x16-v100.mp4")


if __name__ == "__main__":
    main()
