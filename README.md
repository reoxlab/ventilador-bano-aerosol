# Ventilador del baño: ¿cuánto aerosol queda tras la descarga?

Vídeo Reox Lab (45 s, 1080×1920, 30 fps) que compara la concentración
de aerosol en un baño de 12,5 m³ tras una descarga, con el extractor
apagado y encendido. Simulación AeroJAX (LBM D2Q9 + LES Smagorinsky)
en CPU, en HAL.

## El caso

- Cuarto de 2,5 × 2,0 × 2,5 m (12,5 m³), corte 2D de 200×160 celdas.
- Inodoro centrado en la pared trasera, bajo el extractor.
- Extractor rectangular de 200×200 mm en el centro del techo:
  90 m³/h (≈7,2 renovaciones/h) en ON, 0 en OFF.
- Descarga en t=0: la pluma es una fuente de momento (no inyecta
  masa: un inodoro no añade aire al cuarto) y el aerosol es un
  campo escalar pasivo (tinte). La gravedad sedimenta el aerosol
  (0,003 m/s, gotas ~10 µm) y lo pierde en el suelo; las paredes
  verticales y el techo solo tienen depósito turbulento
  (0,0001 m/s). La advección del tinte es upwind en forma de
  flujo (conservativa, sin flujo a través de las paredes): el
  esquema semi-lagrangiano del repo no conserva la masa con
  gradientes fuertes (sumidero de ~0,025/s con los sólidos a
  c=0; creaba masa con los sólidos rellenados) e invertía el
  orden ON/OFF en dos corridas previas (se corrigió y se repitió;
  la tasa se recalibró: 0,000507).
- Concentración en ×10³ partículas/L; bandas HIGH (>4), ELEVATED
  (1–4), LOW (<1).

## Archivos

- `simulacion.py` — caso AeroJAX (dos casos idénticos salvo el
  extractor; calibración de la tasa de tinte incluida).
- `render.py` — composición del vídeo con pygame + ffmpeg.
- `audio.py` — música CC0 propia (síntesis, sin muestras).
- `test_ventilador_bano_aerosol.py` — los 10 tests del SPEC.
- `campos_off.npz`, `campos_on.npz` — campos y series temporales.
- `video/ventilador-bano-aerosol-9x16-v100.mp4` — el vídeo.

## Números medidos

- Pico en los primeros 10 s: OFF 8,8 · ON 8,3 (a t=6 s; difieren
  6,1 %, dentro del 10 %: la pluma sube igual en los dos casos)
- A 24 s: OFF 8,5 · ON 6,6
- A 30 s: OFF 8,5 · ON 6,2
- A 60 s: OFF 8,4 · ON 5,0
- Cociente OFF/ON a 60 s: 1,7x
- Bandas a 60 s: OFF HIGH · ON HIGH (los dos siguen por encima
  de 4 x10³/L: en 60 s el extractor solo renueva el 12 % del aire;
  para limpiar el cuarto hacen falta minutos)

## Publicación

Vie 12 feb 2027, 19:00 CST, en las 5 redes (Facebook, Instagram,
Threads, YouTube y X). Texto en `texto-publicacion.md`.

## Nota

Los valores del reel original son referencia, no objetivo: este
vídeo reporta lo medido. La fuente del reel queda solo en el SPEC
interno; el vídeo y el texto no llevan leyenda de crédito.
