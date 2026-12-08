#!/usr/bin/env python3
"""Simulación AeroJAX del baño con extractor (Reox Lab, ventilador-bano-aerosol v1.0.0).

Dos casos idénticos salvo el extractor: OFF (cuarto sellado) y ON
(extracción en el techo). El cuarto es 2,5 m x 2,0 m (12,5 m3) en
corte 2D; el inodoro está centrado en el suelo y el extractor,
de 200 x 200 mm, en el centro del techo, sobre el inodoro.

Física (AeroJAX LBM D2Q9 BGK + LES Smagorinsky, CPU):
- La descarga NO inyecta masa: un inodoro no añade aire al
  cuarto, transfiere momento al aire que ya está. La pluma se
  modela como una fuente de momento (zona pluma sobre la taza,
  0-3 s) que acelera el aire hacia arriba; el retorno baja por
  los lados. El aerosol es un campo escalar pasivo (tinte) que
  se advecta con la velocidad física, se difunde, se deposita
  en las paredes y sedimenta. La advección del tinte se hace a
  mano (semi-lagrangiana + difusión explícita): la advección
  interna del solver toma la velocidad de red como si fuera m/s
  y movería el tinte 12,5x más lento que el flujo.
- El extractor (caso ON) es otra fuente de momento (zona
  ventilador, 90 m3/h) más un sumidero de tinte: el aire que lo
  atraviesa sale del cuarto y vuelve limpio por el suelo.
- El caudal declarado es 90 m3/h (≈7,2 renovaciones/h); el
  cociente OFF/ON a 60 s NO se fuerza: emerge y se reporta medido.

Calibración de la fuente (orden de magnitud, no valor exacto):
la descarga libera la masa de aerosol cuya mezcla completa daría
≈9 x 10^3 partículas/L (el orden del pico del original). La
concentración física es c * C_REF, con C_REF = 120 x 10^3/L
(concentración del núcleo de la pluma: el caudal de la pluma,
≈0,18 m3/s, lleva la masa liberada en ~5 s, así que el núcleo es
~13x más denso que la media del cuarto). Como la ecuación del
tinte es lineal en c, la calibración solo fija la escala absoluta;
la forma de las curvas y el cociente OFF/ON no dependen de ella.

Uso:
    python3 simulacion.py --caso off --salida campos_off.npz
    python3 simulacion.py --caso on --salida campos_on.npz
    python3 simulacion.py --caso off --pasos 5000 --calibrar
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# --- Geometría y rejilla (todo en metros y segundos) ---
NX, NY = 200, 160          # celdas (x, y)
LX, LY = 2.5, 2.0          # cuarto 2,5 m x 2,0 m (12,5 m3 con 2,5 m de fondo)
DX = LX / NX               # 0,0125 m por celda
VOLUMEN_M3 = 12.5          # volumen del cuarto
VOLUMEN_L = VOLUMEN_M3 * 1000.0

# --- Escala de velocidad y paso de tiempo ---
U_INF = 1.0                # velocidad característica, m/s
U_LATTICE = 0.08           # velocidad de red que fija el solver (clip mínimo)
ESCALA_VEL = U_INF / U_LATTICE  # 12,5: de unidades de red a m/s
DT = DX * U_LATTICE / U_INF  # 1,0e-3 s por paso: el tinte y la red comparten escala
TAU = 0.55                 # tiempo de relajación LBM (BGK)
DYE_DIFFUSIVITY = 0.002    # difusividad turbulenta del aerosol, m2/s
SMAGORINSKY = 0.17         # constante de Smagorinsky (LES)

# --- Inodoro (sólido) ---
# Taza: x 1,02-1,48 m, y 0-0,42 m. La boca queda en y = 0,425 m.
TAZA_X0, TAZA_X1 = 1.02, 1.48
TAZA_Y1 = 0.42

# --- Pluma de la descarga (fuente de momento, no de masa) ---
# Zona: x 1,05-1,45 m, y 0,43-1,20 m. Velocidad vertical de 0,7 m/s
# en la base a 0,5 m/s arriba; activa 0-3 s (rampa 0,3 s, caída 0,5 s).
PLUMA_X0, PLUMA_X1 = 1.05, 1.45
PLUMA_Y0, PLUMA_Y1 = 0.43, 1.20
V_PLUMA_BASE = 0.7         # m/s en la base de la pluma
V_PLUMA_ARRIBA = 0.5       # m/s en lo alto de la zona
T_PLUMA_S = 3.0            # duración de la fuente de momento, s
T_INYECCION_S = 6.0        # la descarga libera aerosol 6 s (el agua se agita)

# --- Extractor (caso ON) ---
CAUDAL_M3_H = 90.0         # caudal declarado del extractor, m3/h
CAUDAL_M3_S = CAUDAL_M3_H / 3600.0
ANCHO_REJILLA_M = 0.20     # rejilla 200 x 200 mm
FONDO_M = 2.5              # fondo del cuarto (la tercera dimensión)
AREA_REJILLA_M2 = ANCHO_REJILLA_M * FONDO_M
V_VENTILADOR = CAUDAL_M3_S / AREA_REJILLA_M2  # 0,05 m/s por la rejilla
RENOVACIONES_H = CAUDAL_M3_S * 3600.0 / VOLUMEN_M3  # ≈7,2
# Zona ventilador: x 1,15-1,35 m, y 1,70-1,99 m (bajo el techo).
VENT_X0, VENT_X1 = 1.15, 1.35
VENT_Y0, VENT_Y1 = 1.70, 1.99

# --- Aerosol: calibración, depósito y sedimentación ---
C_REF = 120.0              # x10^3 partículas/L cuando c = 1 (núcleo de la pluma)
MEDIA_MEZCLA_OBJETIVO = 9.0 / C_REF  # 0,075: mezcla completa -> 9,0 x10^3/L
V_DEPOSITO_PARED = 0.0001  # depósito turbulento en paredes verticales y techo, m/s
V_SEDIMENTACION = 0.003    # velocidad de sedimentación (Stokes, gotas ~10 µm), m/s

# --- Tiempo de simulación ---
T_FINAL_S = 60.0           # eje de la gráfica: 0-60 s tras la descarga
PASOS_TOTAL = int(T_FINAL_S / DT)  # 60.000 pasos
GUARDAR_CADA = 500         # guardar el campo cada 0,5 s
MEDIR_CADA = 10            # medir la media cada 0,01 s


def construir_mascaras():
    """Construye la máscara de fluido y las zonas de la simulación.

    Devuelve (fluido, entrada_vacia, adyacente_pared, zona_vent,
    zona_pluma, v_pluma_lat, parche_tinte): fluido es 1 en aire y
    0 en sólido (muros y taza); entrada_vacia es una máscara nula
    que fuerza la ruta de contornos personalizados del solver sin
    imponer ninguna entrada de masa; adyacente_pared marca las
    celdas de aire pegadas a una pared vertical o al techo
    (depósito turbulento); zona_vent y
    zona_pluma marcan el extractor y la pluma; v_pluma_lat es la
    velocidad objetivo de la pluma en unidades de red por celda;
    parche_tinte marca donde se inyecta el aerosol.
    """
    fluido = np.ones((NX, NY), dtype=np.float64)
    # Anillo de muros: el cuarto es el dominio, las paredes son sólidas.
    fluido[0, :] = 0.0
    fluido[-1, :] = 0.0
    fluido[:, 0] = 0.0
    fluido[:, -1] = 0.0
    # Taza del inodoro: bloque sólido sobre el suelo.
    ix0, ix1 = int(TAZA_X0 / DX), int(TAZA_X1 / DX)
    iy1 = int(TAZA_Y1 / DX)
    fluido[ix0:ix1, 0:iy1] = 0.0
    # Sin entrada de masa: máscara nula (fuerza la ruta personalizada).
    entrada_vacia = np.zeros((NX, NY), dtype=np.float64)
    # Celdas de aire adyacentes a una pared vertical o al techo
    # (para el depósito turbulento). Las celdas con un sólido
    # DEBAJO (suelo y tapa del inodoro) NO llevan depósito aparte:
    # la gravedad ya las limpia con la deriva de sedimentación
    # (el tinte cae y se pierde en el suelo). Aplicar la velocidad
    # de Stokes (0,003 m/s) a todas las paredes sobrestimaba el
    # depósito ~20x y, al mezclarse con el ventilador, invertía
    # el orden ON/OFF (el encendido decaía más lento).
    solido = fluido < 0.5
    ady = np.zeros((NX, NY), dtype=bool)
    ady[1:-1, 1:-1] = (solido[:-2, 1:-1] | solido[2:, 1:-1]
                       | solido[1:-1, 2:])
    ady &= fluido > 0.5
    # Zona del extractor (sumidero de tinte y fuente de momento).
    zona_vent = np.zeros((NX, NY), dtype=bool)
    vx0, vx1 = int(VENT_X0 / DX), int(VENT_X1 / DX)
    vy0, vy1 = int(VENT_Y0 / DX), int(VENT_Y1 / DX)
    zona_vent[vx0:vx1, vy0:vy1] = True
    # Zona de la pluma (fuente de momento) con perfil vertical.
    zona_pluma = np.zeros((NX, NY), dtype=bool)
    px0, px1 = int(PLUMA_X0 / DX), int(PLUMA_X1 / DX)
    py0, py1 = int(PLUMA_Y0 / DX), int(PLUMA_Y1 / DX)
    zona_pluma[px0:px1, py0:py1] = True
    v_pluma = np.zeros((NX, NY), dtype=np.float64)
    ys = (np.arange(NY) + 0.5) * DX
    perfil = V_PLUMA_BASE + (V_PLUMA_ARRIBA - V_PLUMA_BASE) * (
        (ys - PLUMA_Y0) / (PLUMA_Y1 - PLUMA_Y0))
    v_pluma[:, :] = perfil[None, :] * (DT / DX)  # a unidades de red
    v_pluma[~zona_pluma] = 0.0
    # Parche de inyección del aerosol (boca de la taza, varias filas).
    parche = np.zeros((NX, NY), dtype=bool)
    qx0, qx1 = int(1.05 / DX), int(1.45 / DX)
    qy0, qy1 = int(0.425 / DX), int(0.75 / DX)
    parche[qx0:qx1, qy0:qy1] = True
    return (fluido, entrada_vacia, ady, zona_vent, zona_pluma,
            v_pluma, parche)


def crear_solver(fluido, entrada_vacia):
    """Crea el solver LBM de AeroJAX con las máscaras del cuarto.

    fluido: máscara 1 = aire, 0 = sólido. entrada_vacia: máscara
    nula que fuerza la ruta de contornos personalizados sin
    imponer entrada de masa. Devuelve el solver listo (tau y LES
    ya ajustados, tinte interno desactivado).
    """
    sys.path.insert(0, os.environ.get("AEROJAX", str(Path.home() / "aerojax")))
    import jax
    jax.config.update("jax_platform_name", "cpu")
    from lbm.solver import LBMSolver
    from solver import FlowParams, GeometryParams, GridParams, SimulationParams

    grid = GridParams(nx=NX, ny=NY, lx=LX, ly=LY)
    flow = FlowParams(U_inf=U_INF, Re=4000.0, L_char=1.0)
    sim = SimulationParams(solver_type="lattice_boltzmann",
                           flow_type="von_karman")
    sim.obstacle_type = "custom"
    sim.custom_fluid_mask = fluido
    sim.custom_inlet_mask = entrada_vacia
    sim.custom_inlet_angle = 90.0
    sim.custom_inlet_velocity = 0.0
    solver = LBMSolver(grid, flow, GeometryParams(2.5, 2.0, 0.5), sim,
                       dt=DT, seed=42)
    assert abs(float(solver.U_lattice) - U_LATTICE) < 1e-6, \
        "U_lattice=%.4f, se esperaba %.4f" % (float(solver.U_lattice), U_LATTICE)
    solver.set_tau(TAU)
    solver.lbm_params.use_les = True
    solver.lbm_params.smagorinsky_constant = SMAGORINSKY
    solver.lbm_params.use_mrt = False
    # El tinte interno del solver NO se usa: su advección toma la
    # velocidad de red como si fuera m/s y el tinte se movería
    # 12,5x más lento que el flujo. Se advecta a mano (advectar_tinte)
    # con la velocidad física (red x U_INF/U_LATTICE).
    solver.lbm_params.enable_dye = False
    solver.lbm_params.enable_startup_ramp = False
    solver.lbm_params.enable_thermal = False
    return solver


def rellenar_solidos(c, fluido):
    """Extiende el tinte a las celdas sólidas (condición de Neumann).

    Rellena cada celda sólida con la MEDIA de sus vecinas de aire:
    impone gradiente nulo en la pared. Se usa solo para el
    laplaciano de la difusión, para que el tinte no se pierda
    hacia los sólidos. (La primera versión usaba el MÁXIMO de las
    vecinas y CREABA masa en la advección semi-lagrangiana; la
    media no sobreestima, y la advección ahora es en forma de
    flujo y no interpola en los sólidos.)
    """
    import jax.numpy as jnp
    aire = jnp.where(fluido > 0.5, 1.0, 0.0)
    c_aire = c * aire
    suma = (jnp.roll(c_aire, 1, axis=0) + jnp.roll(c_aire, -1, axis=0)
            + jnp.roll(c_aire, 1, axis=1) + jnp.roll(c_aire, -1, axis=1))
    cuenta = (jnp.roll(aire, 1, axis=0) + jnp.roll(aire, -1, axis=0)
              + jnp.roll(aire, 1, axis=1) + jnp.roll(aire, -1, axis=1))
    media = suma / jnp.maximum(cuenta, 1.0)
    return jnp.where(fluido > 0.5, c, media)


def advectar_tinte(c, u_lat, v_lat, fluido):
    """Advecta y difunde el tinte con la velocidad física.

    u_lat, v_lat: velocidad LBM (unidades de red). Se convierten
    a m/s (x U_INF/U_LATTICE).

    La advección es upwind de primer orden EN FORMA DE FLUJO: el
    flujo que sale de una celda entra en la vecina, así que la
    masa se conserva salvo los sumideros físicos (depósito,
    sedimentación, extractor). El esquema semi-lagrangiano del
    repo NO conserva la masa con gradientes fuertes: con los
    sólidos a c=0 actuaba como sumidero de ~0,025/s, y con los
    sólidos rellenados CREABA masa (el tinte subía de 10,3 a 12,2
    sin fuente). Por eso no se usa aquí. Las caras pegadas a un
    sólido no transportan (sin flujo a través de las paredes).
    La difusión es explícita con gradiente nulo en las paredes
    (el campo se extiende a los sólidos antes del laplaciano).
    Devuelve el campo nuevo.
    """
    import jax.numpy as jnp
    u = u_lat * ESCALA_VEL
    v = v_lat * ESCALA_VEL
    # Caras en x (entre la celda i y la i+1) y en y (entre j y j+1).
    u_cara = 0.5 * (u + jnp.roll(u, -1, axis=0))
    c_izq = c
    c_der = jnp.roll(c, -1, axis=0)
    flujo_x = jnp.where(u_cara > 0, u_cara * c_izq, u_cara * c_der)
    v_cara = 0.5 * (v + jnp.roll(v, -1, axis=1))
    c_abajo = c
    c_arriba = jnp.roll(c, -1, axis=1)
    flujo_y = jnp.where(v_cara > 0, v_cara * c_abajo, v_cara * c_arriba)
    # Sin flujo a través de las caras pegadas a un sólido.
    cara_x_aire = (fluido > 0.5) & (jnp.roll(fluido, -1, axis=0) > 0.5)
    cara_y_aire = (fluido > 0.5) & (jnp.roll(fluido, -1, axis=1) > 0.5)
    flujo_x = jnp.where(cara_x_aire, flujo_x, 0.0)
    flujo_y = jnp.where(cara_y_aire, flujo_y, 0.0)
    c_new = c - (DT / DX) * (flujo_x - jnp.roll(flujo_x, 1, axis=0)
                             + flujo_y - jnp.roll(flujo_y, 1, axis=1))
    # Difusión explícita con gradiente nulo en las paredes.
    c_ext = rellenar_solidos(c_new, fluido)
    cp = jnp.pad(c_ext, ((1, 1), (1, 1)), mode="edge")
    lap = (cp[2:, 1:-1] + cp[:-2, 1:-1] + cp[1:-1, 2:]
           + cp[1:-1, :-2] - 4.0 * c_ext) / (DX * DX)
    c_new = c_new + DYE_DIFFUSIVITY * DT * lap
    return jnp.clip(c_new, 0.0, 1.0)


def imponer_velocidad(solver, zona, v_objetivo_lat, mezcla=0.5):
    """Impone una velocidad vertical en una zona (fuente de momento).

    Relaja las distribuciones de la zona hacia el equilibrio con
    velocidad vertical v_objetivo_lat (unidades de red, matriz por
    celda o escalar) y horizontal nula. La mezcla por paso impone
    la velocidad sin choques numéricos; fuera de la zona el flujo
    no se toca. Sirve igual para la pluma y para el extractor.
    """
    import jax.numpy as jnp
    from lbm.collision import equilibrium
    v_obj = jnp.asarray(v_objetivo_lat)
    u_mod = jnp.where(zona, 0.0, solver.u)
    v_mod = jnp.where(zona, v_obj, solver.v)
    f_eq = equilibrium(solver.rho, u_mod, v_mod,
                       solver.lattice.get_cx(), solver.lattice.get_cy(),
                       solver.lattice.w, solver.lattice.cs_squared)
    solver.f = (1.0 - mezcla) * solver.f + mezcla * f_eq


def aplicar_deposito(solver, ady, k_dep):
    """Deposita el aerosol de las celdas pegadas a paredes y techo.

    Cada paso, las celdas de aire adyacentes a una pared vertical
    o al techo pierden la fracción k_dep = v_dep * dt / dx de su
    tinte: es el flujo de depósito turbulento hacia la pared
    (v_dep = 0,0001 m/s, muy menor que la velocidad de Stokes,
    porque la gravedad no deposita en superficies verticales).
    El suelo y la tapa del inodoro no llevan depósito aparte: la
    deriva de sedimentación ya los limpia.
    """
    import jax.numpy as jnp
    solver.c = jnp.where(ady, solver.c * (1.0 - k_dep), solver.c)


def concentracion_media(solver, fluido):
    """Concentración media de aerosol en el aire, en x10^3/L.

    Media de c sobre las celdas de aire por C_REF. Es la magnitud
    de la gráfica del original.
    """
    import jax.numpy as jnp
    c_aire = jnp.where(fluido > 0.5, solver.c, 0.0)
    return float(jnp.sum(c_aire) / float(np.sum(fluido > 0.5))) * C_REF


def diagnosticar(solver, fluido, t):
    """Imprime el estado de la pluma y el tinte (para depurar).

    Velocidad máxima, perfil vertical de v en la columna de la
    pluma (x = 1,25 m) y masa de tinte por bandas de altura.
    """
    u = np.asarray(solver.u) * ESCALA_VEL
    v = np.asarray(solver.v) * ESCALA_VEL
    c = np.asarray(solver.c)
    ix = int(1.25 / DX)
    print("  [diag t=%.1f s] vmax=%.2f m/s v_columna(x=1,25m) y=0,5/1,0/1,5 m: "
          "%.2f / %.2f / %.2f m/s" % (
              t, float(np.max(np.sqrt(u ** 2 + v ** 2))),
              float(v[ix, int(0.5 / DX)]), float(v[ix, int(1.0 / DX)]),
              float(v[ix, int(1.5 / DX)])), flush=True)
    for y0 in (0.0, 0.5, 1.0, 1.5):
        banda = (np.arange(NY) * DX >= y0) & (np.arange(NY) * DX < y0 + 0.5)
        masa = float(np.sum(c[:, banda] * (fluido[:, banda] > 0.5)))
        print("    banda y=%.1f-%.1f m: masa tinte=%.0f c·celdas, "
              "c_max=%.2f" % (y0, y0 + 0.5, masa,
                              float(np.max(c[:, banda]))), flush=True)


def simular_caso(caso, tasa, pasos, salida, calibrar=False,
                 diagnostico=False):
    """Corre un caso (off/on) y guarda campos y serie temporal.

    caso: 'off' (sellado) u 'on' (extractor). tasa: masa de tinte
    por paso y celda del parche (unidades c). pasos: número de
    pasos LBM. salida: ruta del .npz con campos y serie. Si
    calibrar es True, corre solo hasta el fin de la inyección y
    devuelve la masa total inyectada para ajustar la tasa.
    Devuelve un diccionario con los números medidos.
    """
    import jax.numpy as jnp
    (fluido, entrada_vacia, ady, zona_vent, zona_pluma, v_pluma,
     parche) = construir_mascaras()
    solver = crear_solver(fluido, entrada_vacia)
    zona_j = jnp.asarray(zona_vent)
    zona_p = jnp.asarray(zona_pluma)
    v_pluma_j = jnp.asarray(v_pluma)
    parche_j = jnp.asarray(parche)
    ady_j = jnp.asarray(ady)
    fluido_j = jnp.asarray(fluido)
    k_dep = V_DEPOSITO_PARED * DT / DX
    v_vent_lat = V_VENTILADOR * DT / DX  # 0,05 m/s en unidades de red
    pasos_inyeccion = int(T_INYECCION_S / DT)
    pasos_pluma = int(T_PLUMA_S / DT)
    con_ventilador = (caso == "on")

    tiempos = []
    medias = []
    campos = []
    t_campos = []
    t0 = time.time()
    for paso in range(1, pasos + 1):
        t = paso * DT
        solver.step()
        # Advección y difusión del tinte con la velocidad física.
        solver.c = advectar_tinte(solver.c, solver.u, solver.v,
                                  fluido_j)
        # Fuente de momento de la pluma (0-3 s, con rampa y caída).
        if paso <= pasos_pluma:
            if t < 0.3:
                factor = t / 0.3
            elif t > T_PLUMA_S - 0.5:
                factor = max(0.0, (T_PLUMA_S - t) / 0.5)
            else:
                factor = 1.0
            if factor > 0.0:
                imponer_velocidad(solver, zona_p, v_pluma_j * factor)
        # Inyección del aerosol durante la descarga (0-6 s).
        if paso <= pasos_inyeccion:
            solver.c = solver.c.at[parche_j].add(tasa)
        # El tinte no vive en los sólidos.
        solver.c = jnp.where(fluido_j > 0.5, solver.c, 0.0)
        # Depósito en paredes (ambos casos).
        aplicar_deposito(solver, ady_j, k_dep)
        if con_ventilador:
            # El extractor toma el aire y saca el aerosol.
            imponer_velocidad(solver, zona_j, v_vent_lat)
            solver.c = solver.c.at[zona_j].set(0.0)
        if paso % MEDIR_CADA == 0:
            tiempos.append(t)
            medias.append(concentracion_media(solver, fluido))
        if diagnostico and paso in (1000, 2000, 4000, 6000):
            diagnosticar(solver, fluido, t)
        if paso % GUARDAR_CADA == 0 or paso == pasos:
            # Sedimentación: baja el tinte 0,003 m/s (Stokes).
            # Se aplica como un desplazamiento fraccionario hacia
            # abajo en cada campo guardado (0,5 s -> 0,12 celdas);
            # lo que llega al suelo se pierde (depósito).
            c_np = np.asarray(solver.c, dtype=np.float64)
            desp = V_SEDIMENTACION * (GUARDAR_CADA * DT) / DX
            c_sed = np.zeros_like(c_np)
            c_sed[:, :-1] = ((1.0 - desp) * c_np[:, :-1]
                             + desp * c_np[:, 1:])
            c_sed[:, -1] = (1.0 - desp) * c_np[:, -1]
            solver.c = jnp.asarray(c_sed)
            campos.append(np.asarray(solver.c, dtype=np.float16))
            t_campos.append(t)
        if paso % 2000 == 0:
            print("  %s paso %d/%d t=%.1f s media=%.3f x10^3/L "
                  "(%.0f s de cómputo)" % (
                      caso, paso, pasos, t, medias[-1] if medias else 0.0,
                      time.time() - t0), flush=True)
    medias = np.array(medias)
    tiempos = np.array(tiempos)
    masa_total = float(np.sum(np.asarray(solver.c, dtype=np.float64)
                              * (fluido > 0.5)))
    print("  %s terminado en %.0f s de cómputo" % (caso, time.time() - t0),
          flush=True)
    if calibrar:
        return {"masa_inyectada_c_celdas": masa_total,
                "media_final": float(medias[-1]) if len(medias) else 0.0}
    # Números medidos de la serie.
    def en(seg):
        """Valor de la media en el segundo dado (interpolado)."""
        return float(np.interp(seg, tiempos, medias))
    idx10 = tiempos <= 10.0
    pico = float(np.max(medias[idx10])) if np.any(idx10) else 0.0
    t_pico = float(tiempos[idx10][np.argmax(medias[idx10])]) \
        if np.any(idx10) else 0.0
    numeros = {
        "caso": caso,
        "caudal_m3_h": CAUDAL_M3_H if con_ventilador else 0.0,
        "renovaciones_h": RENOVACIONES_H if con_ventilador else 0.0,
        "pico_10s": pico,
        "t_pico_s": t_pico,
        "c_24s": en(24.0),
        "c_30s": en(30.0),
        "c_60s": en(60.0),
        "masa_final_c_celdas": masa_total,
        "pasos": pasos,
    }
    np.savez(salida, tiempos=tiempos, medias=medias,
             campos=np.array(campos), t_campos=np.array(t_campos),
             numeros=json.dumps(numeros))
    print("  guardado %s" % salida, flush=True)
    return numeros


def main():
    """Punto de entrada: un caso por llamada."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caso", choices=("off", "on"), required=True)
    parser.add_argument("--salida", required=True)
    parser.add_argument("--pasos", type=int, default=PASOS_TOTAL)
    parser.add_argument("--tasa", type=float, default=None)
    parser.add_argument("--calibrar", action="store_true")
    parser.add_argument("--diagnostico", action="store_true")
    args = parser.parse_args()
    fluido, _, _, _, _, _, parche = construir_mascaras()
    n_fluido = float(np.sum(fluido > 0.5))
    n_parche = float(np.sum(parche))
    masa_objetivo = MEDIA_MEZCLA_OBJETIVO * n_fluido
    tasa_def = masa_objetivo / (int(T_INYECCION_S / DT) * n_parche)
    tasa = args.tasa if args.tasa is not None else tasa_def
    print("caso=%s pasos=%d tasa=%.6f c/paso/celda (def %.6f)"
          % (args.caso, args.pasos, tasa, tasa_def), flush=True)
    print("n_fluido=%.0f n_parche=%.0f masa_objetivo=%.0f c·celdas"
          % (n_fluido, n_parche, masa_objetivo), flush=True)
    if args.calibrar:
        res = simular_caso(args.caso, tasa, args.pasos, args.salida,
                           calibrar=True, diagnostico=args.diagnostico)
        factor = masa_objetivo / max(res["masa_inyectada_c_celdas"], 1e-9)
        print("CALIBRACION masa_inyectada=%.0f objetivo=%.0f "
              "factor=%.3f tasa_corregida=%.6f"
              % (res["masa_inyectada_c_celdas"], masa_objetivo,
                 factor, tasa * factor), flush=True)
        print(json.dumps(res), flush=True)
        return
    numeros = simular_caso(args.caso, tasa, args.pasos, args.salida,
                           diagnostico=args.diagnostico)
    print(json.dumps(numeros, indent=2), flush=True)


if __name__ == "__main__":
    main()
