#!/usr/bin/env python3
"""Tests del vídeo ventilador-bano-aerosol v1.0.0 (los 10 del SPEC).

Se corren en HAL, en el repo, con los .npz de la simulación y el
vídeo ya montado: pytest test_ventilador_bano_aerosol.py
"""

import json
import subprocess

import numpy as np
import pytest
from PIL import Image

VIDEO = "video/ventilador-bano-aerosol-9x16-v100.mp4"


def cargar_caso(ruta):
    """Carga un .npz de la simulación con sus números medidos."""
    d = np.load(ruta, allow_pickle=False)
    numeros = json.loads(str(d["numeros"]))
    return {"tiempos": d["tiempos"], "medias": d["medias"],
            "campos": d["campos"], "t_campos": d["t_campos"],
            "numeros": numeros}


def ffprobe(ruta):
    """Metadatos del vídeo por ffprobe (JSON)."""
    out = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_streams", "-show_format", ruta],
        capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def fotograma(segundo):
    """Extrae un fotograma del vídeo a un array RGB (PIL)."""
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(segundo), "-i", VIDEO,
         "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
        capture_output=True, check=True)
    import io
    return np.asarray(Image.open(io.BytesIO(out.stdout)).convert("RGB"))


def pixeles_dorados(img, x0, x1, y0, y1):
    """Cuenta píxeles dorados del logo v2 en una región.

    El dorado del logo es (224, 192, 96-128); tras escalarlo y
    comprimir en H.264 se detecta con R>150, G>100, B<160 y
    R>B+30. Las bandas de la gráfica son oscuras y no disparan
    este criterio (verificado: 0 px en la gráfica a t=30 s).
    """
    region = img[y0:y1, x0:x1].astype(int)
    r, g, b = region[..., 0], region[..., 1], region[..., 2]
    return int(np.sum((r > 150) & (g > 100) & (b < 160)
                      & (r > b + 30)))


# --- Test 1: misma geometría, misma fuente, misma escala de color ---
def test_misma_geometria_y_fuente():
    off = cargar_caso("campos_off.npz")
    on = cargar_caso("campos_on.npz")
    assert off["campos"].shape == on["campos"].shape
    assert off["campos"].shape[1:] == (200, 160)
    assert np.allclose(off["t_campos"], on["t_campos"])
    # Misma fuente: a t=1 s (la pluma aún no llega al extractor)
    # la masa total de tinte es la misma en los dos casos.
    masa_off = float(np.sum(off["campos"][2].astype(float)))
    masa_on = float(np.sum(on["campos"][2].astype(float)))
    assert abs(masa_off - masa_on) / masa_off < 0.01
    # La escala de color es una sola, compartida por los dos paneles.
    with open("frames/manifiesto.json", encoding="utf-8") as f:
        manifiesto = json.load(f)
    assert manifiesto["paneles_misma_escala"] is True
    assert manifiesto["escala_color_max"] == 10.0


# --- Test 2: caudal 90 m³/h en ON, 0 en OFF ---
def test_caudal():
    off = cargar_caso("campos_off.npz")
    on = cargar_caso("campos_on.npz")
    assert off["numeros"]["caudal_m3_h"] == 0.0
    assert on["numeros"]["caudal_m3_h"] == 90.0
    assert on["numeros"]["renovaciones_h"] == pytest.approx(7.2, abs=0.05)


# --- Test 3: el pico de los primeros 10 s difiere <10 % entre casos ---
def test_pico_primeros_10s():
    off = cargar_caso("campos_off.npz")
    on = cargar_caso("campos_on.npz")
    pico_off = off["numeros"]["pico_10s"]
    pico_on = on["numeros"]["pico_10s"]
    assert pico_off > 0
    assert abs(pico_off - pico_on) / pico_off < 0.10


# --- Test 4: a 60 s, el encendido tiene menos aerosol que el apagado ---
def test_on_menor_que_off_a_60s():
    off = cargar_caso("campos_off.npz")
    on = cargar_caso("campos_on.npz")
    assert on["numeros"]["c_60s"] < off["numeros"]["c_60s"]
    assert off["numeros"]["c_60s"] / on["numeros"]["c_60s"] > 1.0


# --- Test 5: la gráfica cubre 0-60 s y tiene las bandas ---
def test_grafica_0_60_con_bandas():
    off = cargar_caso("campos_off.npz")
    on = cargar_caso("campos_on.npz")
    assert off["tiempos"][0] <= 0.05
    assert off["tiempos"][-1] >= 59.9
    assert on["tiempos"][-1] >= 59.9
    # Las bandas están definidas en el render (umbrales 1 y 4).
    with open("render.py", encoding="utf-8") as f:
        fuente = f.read()
    assert "HIGH" in fuente and "ELEVATED" in fuente and "LOW" in fuente
    assert "a_y(4)" in fuente and "a_y(1)" in fuente
    # En un fotograma de la fase de gráfica se ven las dos curvas.
    img = fotograma(25.0)
    region = img[190:660, 40:1040].astype(int)
    r, g, b = region[..., 0], region[..., 1], region[..., 2]
    rojos = np.sum((r > 200) & (g < 120) & (b < 120))
    verdes = np.sum((r < 80) & (g > 150) & (b < 150))
    assert rojos > 200, "la curva OFF (roja) no se ve en la gráfica"
    assert verdes > 200, "la curva ON (verde) no se ve en la gráfica"


# --- Test 6: mismo mapa de color en los dos paneles ---
def test_mismo_mapa_color():
    with open("render.py", encoding="utf-8") as f:
        fuente = f.read()
    # Una sola función de mapa de color, usada por los dos paneles.
    assert fuente.count("def mapa_color") == 1
    assert fuente.count("dibujar_cuarto(surf, campo_en(t_sim, off)") == 1
    assert fuente.count("dibujar_cuarto(surf, campo_en(t_sim, on)") == 1
    # Los dos paneles de un fotograma comparten la misma escala:
    # la barra de color aparece una sola vez en el vídeo.
    img = fotograma(25.0)
    barra = img[1660:1686, 40:1040]
    assert barra.shape == (26, 1000, 3)
    # La barra va de azul (izquierda) a rojo (derecha).
    assert barra[13, 10, 2] > 100, "la barra no empieza en azul"
    assert barra[13, 990, 0] > 200, "la barra no termina en rojo"


# --- Test 7: vídeo 45,0 s, 1080x1920, 30 fps, con audio ---
def test_video():
    info = ffprobe(VIDEO)
    streams = {s["codec_type"]: s for s in info["streams"]}
    assert "video" in streams and "audio" in streams
    v = streams["video"]
    assert v["width"] == 1080 and v["height"] == 1920
    assert v["r_frame_rate"] == "30/1"
    duracion = float(info["format"]["duration"])
    assert abs(duracion - 45.0) < 0.1
    # El audio es real (no silencio): nivel medio por encima de -40 dB.
    out = subprocess.run(
        ["ffmpeg", "-i", VIDEO, "-af", "volumedetect", "-vn", "-sn",
         "-dn", "-f", "null", "-"],
        capture_output=True, text=True, check=True)
    for linea in out.stderr.splitlines():
        if "mean_volume" in linea:
            nivel = float(linea.split(":")[1].strip().replace(" dB", ""))
            assert nivel > -40.0, "el audio es casi silencio"
            return
    raise AssertionError("volumedetect no devolvió mean_volume")


# --- Test 8: logo v2 y «Simulado con AeroJAX» presentes por píxeles ---
def test_logo_y_credito_por_pixeles():
    img = fotograma(20.0)
    # Logo v2 dorado en la cabecera (esquina superior izquierda).
    # Medido: 66 px dorados en el logo de 90x90.
    assert pixeles_dorados(img, 30, 120, 25, 115) > 30
    # Crédito de la herramienta en el pie (texto gris sobre carbón).
    # Tras H.264 el gris queda en 100-180: se cuentan los píxeles
    # con los tres canales por encima de 100 (medido: 831).
    pie = img[1840:1890, 0:1080].astype(int)
    claros = np.sum((pie[..., 0] > 100) & (pie[..., 1] > 100)
                    & (pie[..., 2] > 100))
    assert claros > 200, "el crédito del pie no se ve"


# --- Test 9: la tarjeta de suscripción solo en los últimos 3 s ---
def test_tarjeta_solo_ultimos_3s():
    # A 43 s: el logo grande de la tarjeta, centrado (medido: 302).
    img_final = fotograma(43.0)
    assert pixeles_dorados(img_final, 440, 640, 420, 620) > 150
    # A 30 s: en esa misma región no hay logo (es la gráfica).
    img_medio = fotograma(30.0)
    assert pixeles_dorados(img_medio, 440, 640, 420, 620) < 50
    # A 13 s: tampoco (es el panel del cuarto).
    img_medidas = fotograma(13.0)
    assert pixeles_dorados(img_medidas, 440, 640, 420, 620) < 50


# --- Test 10: el código mostrado es el archivo fuente real y completo ---
def test_codigo_mostrado_completo():
    with open("frames/codigo_mostrado.json", encoding="utf-8") as f:
        registro = json.load(f)
    assert registro["archivo"] == "simulacion.py"
    with open("simulacion.py", encoding="utf-8") as f:
        total = len(f.read().splitlines())
    assert registro["total_lineas_codigo"] == total
    mostradas = set(registro["lineas_mostradas"])
    assert len(mostradas) >= 0.95 * total
    assert 0 in mostradas, "la primera línea del archivo no se mostró"
    assert total - 1 in mostradas, "la última línea no se mostró"
