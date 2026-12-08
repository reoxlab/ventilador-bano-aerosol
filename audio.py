#!/usr/bin/env python3
"""Música CC0 propia para ventilador-bano-aerosol (45 s, estéreo 44,1 kHz).

Colchón de 55 Hz + 82,41 Hz (La menor), arpegio de La menor con
semilla propia, y un retumbo de ruido rosa filtrado que acompaña
la descarga (14-16 s) y la fase del ventilador (16-38 s).
Generada por síntesis, sin muestras de terceros.
"""

import numpy as np
from scipy.io import wavfile

FS = 44100
DURACION = 45.0


def ruido_rosa(n, rng):
    """Genera ruido rosa por el método de Voss-McCartney simplificado."""
    # Filtrado por integración de ruido blanco con decaimiento.
    blanco = rng.standard_normal(n)
    rosa = np.cumsum(blanco)
    rosa -= np.linspace(rosa[0], rosa[-1], n)
    rosa /= np.max(np.abs(rosa))
    return rosa


def main():
    """Sintetiza la pista y la escribe en audio/ventilador-bano-aerosol-musica.wav."""
    n = int(FS * DURACION)
    t = np.arange(n) / FS
    rng = np.random.default_rng(20270212)

    # Colchón: 55 Hz (A1) y 82,41 Hz (E2), con envolvente suave.
    envolvente = 0.5 * (1.0 - np.cos(2.0 * np.pi * t / DURACION))
    pad = (0.18 * np.sin(2.0 * np.pi * 55.0 * t)
           + 0.12 * np.sin(2.0 * np.pi * 82.41 * t))
    pad *= (0.6 + 0.4 * envolvente)

    # Arpegio de La menor (A2, C3, E3, A3, E3, C3), una nota por 0,75 s.
    notas = [110.0, 130.81, 164.81, 220.0, 164.81, 130.81]
    arpegio = np.zeros(n)
    dur_nota = 0.75
    for i in range(int(DURACION / dur_nota)):
        f = notas[i % len(notas)]
        inicio = int(i * dur_nota * FS)
        fin = min(n, inicio + int(dur_nota * FS))
        tt = np.arange(fin - inicio) / FS
        env = np.exp(-tt * 2.5)
        arpegio[inicio:fin] += 0.12 * np.sin(2.0 * np.pi * f * tt) * env

    # Retumbo: ruido rosa filtrado (paso bajo por media móvil) que
    # sube con la descarga (14 s) y se mantiene durante el vídeo.
    rosa = ruido_rosa(n, rng)
    # Media móvil de 200 muestras ~ paso bajo de ~220 Hz.
    kernel = np.ones(200) / 200.0
    retumbo = np.convolve(rosa, kernel, mode="same")
    retumbo /= np.max(np.abs(retumbo)) + 1e-9
    subida = np.clip((t - 13.5) / 1.5, 0.0, 1.0)
    bajada = np.clip((45.0 - t) / 2.0, 0.0, 1.0)
    retumbo *= 0.30 * subida * bajada

    mezcla = pad + arpegio + retumbo
    # Normalización a -3 dB de pico.
    mezcla /= np.max(np.abs(mezcla)) + 1e-9
    mezcla *= 0.7
    estereo = np.column_stack([mezcla, mezcla * 0.98])
    wav = (estereo * 32767).astype(np.int16)
    import os
    os.makedirs("audio", exist_ok=True)
    wavfile.write("audio/ventilador-bano-aerosol-musica.wav", FS, wav)
    print("audio escrito: audio/ventilador-bano-aerosol-musica.wav "
          "(%.1f s, %d muestras)" % (DURACION, n))


if __name__ == "__main__":
    main()
