"""
physics.py
Datos del enunciado y resolución de los apartados 1-6 (y el extra Max Q).
Cada apartado se resuelve con numpy (np_) y con nuestras funciones (my_) de maths.py.
"""

import numpy as np

from maths import (
    np_sistema_lineal, my_gauss, my_lu, my_lu_solve, my_jacobi, my_gauss_seidel,
    my_es_diagonal_dominante,
    np_regresion_lineal, my_linear_regression, my_r2,
    np_trapecio, my_trapecio, my_trapecio_acumulado, my_simpson,
    np_interp_lineal, np_polinomio_interpolante,
    my_interp_lineal, my_vandermonde, my_polyval, my_lagrange,
    np_derivada, my_derivada_centrada, my_derivada_adelantada, my_derivada_retrasada,
    my_derivada_numerica,
    np_raiz_cambio_signo, my_newton, my_biseccion,
)


# =============================================================================
# DATOS DEL ENUNCIADO
# =============================================================================
G0 = 9.80665              # gravedad [m/s^2]
TOLERANCIA = 1e-10        # tolerancia de los métodos iterativos
V_TARGET_DEFECTO = 340.0  # velocidad diana por defecto: Mach 1 a nivel del mar [m/s]
V_TARGET_MIN, V_TARGET_MAX = 300.0, 1000.0   # rango del Slider [m/s]

# Calibración del tubo Pitot: voltaje [V] y presión [kPa]
V_sensor = np.array([0.5, 1.2, 2.3, 3.1, 4.0, 4.8])
P_sensor = np.array([10.1, 25.5, 48.0, 65.2, 83.9, 101.3])

# Tabla atmosférica: altitud [m] y densidad [kg/m^3]
altitudes_tab = np.array([0, 5000, 10000, 15000, 20000, 25000, 30000])
densidades_tab = np.array([1.225, 0.736, 0.413, 0.194, 0.088, 0.040, 0.018])

# Telemetría: tiempo [s] (1 dato por segundo durante 2 min) y velocidad [m/s]
t_vuelo = np.linspace(0, 120, 121)
v_vuelo = 2500 * (1 / (1 + np.exp(-0.05 * (t_vuelo - 60)))) - 118

# Balance de masas de propelente:
#   m1 + m2 + m3 = 50000  |  m1 + m2 - m3 = 15000  |  m1 - 2 m2 = 0
A_masas = np.array([[1.0,  1.0,  1.0],
                    [1.0,  1.0, -1.0],
                    [1.0, -2.0,  0.0]])
b_masas = np.array([50000.0, 15000.0, 0.0])

# Sistema equivalente para Jacobi y Gauss-Seidel: T combina las filas de A·m = b para que
# la diagonal sea dominante. La solución no cambia porque det(T) = 1.
T_EQUIVALENTE = np.array([[1.0, 0.5, 0.5],     # fila 1 nueva = F1 + 0,5·F2 + 0,5·F3
                          [0.0, 0.0, 1.0],     # fila 2 nueva = F3
                          [1.0, -0.5, 0.0]])   # fila 3 nueva = F1 - 0,5·F2


# =============================================================================
# SOLUCIÓN EXACTA (para medir el error de los métodos)
# =============================================================================
def velocidad_teorica(t):
    """v(t) [m/s]"""
    return 2500.0 / (1.0 + np.exp(-0.05 * (t - 60.0))) - 118.0


def aceleracion_teorica(t):
    """a(t) = dv/dt [m/s^2]"""
    e = np.exp(-0.05 * (t - 60.0))
    return 2500.0 * 0.05 * e / (1.0 + e) ** 2


def altitud_teorica(t):
    """h(t) = integral de v(t) entre 0 y t [m]"""
    return (2500.0 / 0.05) * (np.log(1.0 + np.exp(0.05 * (t - 60.0)))
                              - np.log(1.0 + np.exp(-3.0))) - 118.0 * t


# =============================================================================
# APARTADO 1: SISTEMA LINEAL - masas de propelente
# =============================================================================
def resolver_apartado_1(A, b):
    """A·m = b con numpy, Gauss, LU, Jacobi y Gauss-Seidel."""
    m_numpy = np_sistema_lineal(A, b)
    m_gauss = my_gauss(A, b)
    P, L, U = my_lu(A)
    m_lu = my_lu_solve(P, L, U, b)

    # Jacobi y Gauss-Seidel, con el sistema equivalente (sí es diagonal dominante)
    A_dd, b_dd = T_EQUIVALENTE @ A, T_EQUIVALENTE @ b
    m_jacobi, it_jacobi, hist_jacobi = my_jacobi(A_dd, b_dd, tol=TOLERANCIA)
    m_gs, it_gs, hist_gs = my_gauss_seidel(A_dd, b_dd, tol=TOLERANCIA)

    soluciones = {
        "np.linalg.solve": m_numpy,
        "my_gauss": m_gauss,
        "my_lu": m_lu,
        "my_jacobi": m_jacobi,
        "my_gauss_seidel": m_gs,
    }
    residuos = {k: np.linalg.norm(A @ x - b) for k, x in soluciones.items()}

    # Orden de magnitud: 21,7 + 10,8 + 17,5 t = 50 t. Decenas de toneladas, lo normal en
    # una primera etapa, y se cumplen las tres condiciones del enunciado.
    return {
        "soluciones": soluciones, "residuos": residuos,
        "lu_correcta": np.allclose(P @ A, L @ U),
        "diag_dominante_original": my_es_diagonal_dominante(A),
        "diag_dominante_equivalente": my_es_diagonal_dominante(A_dd),
        "it_jacobi": it_jacobi, "hist_jacobi": hist_jacobi,
        "it_gs": it_gs, "hist_gs": hist_gs,
        "masas": m_numpy,
    }


# =============================================================================
# APARTADO 2: REGRESIÓN LINEAL - calibración del sensor Pitot
# =============================================================================
def resolver_apartado_2(V, P):
    """Recta P(V) = θ1·V + θ0 con numpy y con my_linear_regression."""
    theta1_np, theta0_np = np_regresion_lineal(V, P)
    theta1_my, theta0_my = my_linear_regression(V, P)
    P_ajuste = theta1_my * V + theta0_my
    r2 = my_r2(P, P_ajuste)

    # Orden de magnitud: unos 21 kPa por voltio y ordenada casi 0 (sin voltaje no hay
    # presión). A 5 V mide unos 105 kPa, del orden de la presión atmosférica (101 kPa).
    return {
        "theta1_np": theta1_np, "theta0_np": theta0_np,
        "theta1_my": theta1_my, "theta0_my": theta0_my,
        "r2": r2,
        "dif_max": max(abs(theta1_np - theta1_my), abs(theta0_np - theta0_my)),
    }


# =============================================================================
# APARTADO 3: INTEGRACIÓN - altitud h(t)
# =============================================================================
def resolver_apartado_3(t, v):
    """Altitud final con numpy, trapecio y Simpson; perfil h(t) con el trapecio acumulado."""
    h_final_numpy = np_trapecio(v, t)
    h_final_trapecio = my_trapecio(v, t)
    h_final_simpson = my_simpson(v, t)
    h_perfil = my_trapecio_acumulado(v, t)

    h_exacta = altitud_teorica(t)

    # Suponemos ascenso vertical (como el enunciado): la altitud es la integral de v.
    # Orden de magnitud: h(120 s) ≈ 136 km, por encima de la línea de Kármán (100 km).
    # En t = 120 s el error sale 0 porque v(t) es simétrica respecto a t = 60 s y los errores
    # de las dos mitades se compensan; en los instantes intermedios sí hay error (máx. 2 m).
    return {
        "h_perfil": h_perfil, "h_exacta": h_exacta,
        "h_final": {"np.trapezoid": h_final_numpy,
                    "my_trapecio": h_final_trapecio,
                    "my_simpson": h_final_simpson},
        "h_final_exacta": h_exacta[-1],
        "error_perfil_max": np.max(np.abs(h_perfil - h_exacta)),
    }


# =============================================================================
# APARTADO 4: INTERPOLACIÓN - densidad del aire ρ(t)
# =============================================================================
def resolver_apartado_4(h_vuelo, h_tab, rho_tab, t):
    """Densidad a lo largo del vuelo: lineal (numpy y my_) y polinomio (numpy, Vandermonde y Lagrange)."""
    h_km = h_vuelo / 1000.0
    nodos_km = h_tab / 1000.0
    dentro_tabla = h_km <= nodos_km[-1]

    rho_np_lineal = np_interp_lineal(h_km, nodos_km, rho_tab)
    rho_np_polinomio = np.where(dentro_tabla,
                               np_polinomio_interpolante(h_km, nodos_km, rho_tab), np.nan)
    rho_my_lineal = my_interp_lineal(h_km, nodos_km, rho_tab)
    coefs_vander = my_vandermonde(nodos_km, rho_tab)
    rho_vander = np.where(dentro_tabla, my_polyval(coefs_vander, h_km), np.nan)
    rho_lagrange = np.where(dentro_tabla, my_lagrange(h_km, nodos_km, rho_tab), np.nan)

    # Curvas sobre la tabla para comparar los dos interpolantes
    h_denso = np.linspace(nodos_km[0], nodos_km[-1], 301)
    curvas_altitud = {
        "lineal": my_interp_lineal(h_denso, nodos_km, rho_tab),
        "polinomio": my_lagrange(h_denso, nodos_km, rho_tab),
    }

    # Instante en que el cohete pasa de 30 km (fin de la tabla)
    t_fuera_tabla = np_interp_lineal(nodos_km[-1], h_km, t)

    # Orden de magnitud: la densidad baja de 1,225 kg/m³ en el suelo a 0,018 kg/m³ a 30 km,
    # como en la atmósfera real. El polinomio de grado 6 baja de 0,018 cerca de 29 km, algo
    # imposible (fenómeno de Runge): por eso usamos la interpolación lineal.
    i60 = int(np.argmin(np.abs(t - 60.0)))
    return {
        "h_km": h_km, "t_fuera_tabla": t_fuera_tabla,
        "rho_np_lineal": rho_np_lineal, "rho_np_polinomio": rho_np_polinomio,
        "rho_my_lineal": rho_my_lineal, "rho_vander": rho_vander, "rho_lagrange": rho_lagrange,
        "h_denso": h_denso, "curvas_altitud": curvas_altitud,
        "dif_lineal": np.max(np.abs(rho_np_lineal - rho_my_lineal)),
        "dif_polinomios": max(np.nanmax(np.abs(rho_vander - rho_lagrange)),
                              np.nanmax(np.abs(rho_np_polinomio - rho_lagrange))),
        "min_polinomio": np.min(curvas_altitud["polinomio"]),
        "i60": i60,
        "rho_t60": {"np.interp": rho_np_lineal[i60], "my_interp_lineal": rho_my_lineal[i60],
                    "np.polyfit (grado 6)": rho_np_polinomio[i60],
                    "my_vandermonde": rho_vander[i60], "my_lagrange": rho_lagrange[i60]},
    }


# =============================================================================
# APARTADO 5: DERIVACIÓN - aceleración a(t)
# =============================================================================
def resolver_apartado_5(t, v):
    """a(t) = dv/dt con np.gradient y con nuestras fórmulas de 3 puntos."""
    a_numpy = np_derivada(v, t, edge_order=2)
    a_centrada = my_derivada_centrada(v, t)
    a_adelantada = my_derivada_adelantada(v, t)
    a_retrasada = my_derivada_retrasada(v, t)
    a_my = my_derivada_numerica(v, t)

    # Esquema del enunciado: extremos de 1 paso
    a_numpy_1 = np_derivada(v, t, edge_order=1)
    a_my_1 = my_derivada_numerica(v, t, orden_extremos=1)

    a_exacta = aceleracion_teorica(t)
    errores = {
        "np.gradient": np.max(np.abs(a_numpy - a_exacta)),
        "np.gradient (1er ord)": np.max(np.abs(a_numpy_1 - a_exacta)),
        "my_numerica (1er ord)": np.max(np.abs(a_my_1 - a_exacta)),
        "my_centrada": np.nanmax(np.abs(a_centrada - a_exacta)),
        "my_adelantada": np.nanmax(np.abs(a_adelantada - a_exacta)),
        "my_retrasada": np.nanmax(np.abs(a_retrasada - a_exacta)),
        "my_derivada_numerica": np.max(np.abs(a_my - a_exacta)),
    }
    i_max = int(np.argmax(a_my))

    # Orden de magnitud: máximo de unos 31 m/s² (3,2 g) a los 60 s. Sumando la gravedad, que
    # la sonda también nota, son unos 4,2 g: lo habitual en lanzadores (entre 3 y 5 g).
    return {
        "a": a_my, "a_numpy": a_numpy, "a_centrada": a_centrada,
        "a_adelantada": a_adelantada, "a_retrasada": a_retrasada, "a_exacta": a_exacta,
        "errores": errores, "a_max": a_my[i_max], "t_a_max": t[i_max],
        "a_inicial": a_my[0], "a_final": a_my[-1],
        "dif_my_numpy": np.max(np.abs(a_my - a_numpy)),
        "dif_1er_orden": np.max(np.abs(a_my_1 - a_numpy_1)),
    }


# =============================================================================
# APARTADO 6: ECUACIÓN NO LINEAL - instante en que v(t) = v_target
# =============================================================================
def resolver_apartado_6(v_target):
    """Raíz de f(t) = v(t) - v_target con numpy, Newton (t0 = 60 s) y bisección en [0, 120] s."""
    f = lambda t: velocidad_teorica(t) - v_target
    df = aceleracion_teorica

    # Puntos iniciales:
    #  - Bisección en [0, 120] s: f(0) = 0,57 - v_target < 0 y f(120) = 2263 - v_target > 0
    #    para cualquier valor del Slider (300-1000 m/s), así que hay raíz (Bolzano), y es
    #    única porque v(t) siempre crece.
    #  - Newton desde t0 = 60 s: ahí la pendiente f'(t) es máxima (31,25 m/s²), así que la
    #    tangente no se dispara lejos de la raíz.
    t_numpy = np_raiz_cambio_signo(f, 0.0, 120.0)
    t_newton, it_newton = my_newton(f, x0=60.0, df=df, tol=TOLERANCIA)
    t_biseccion, it_biseccion = my_biseccion(f, 0.0, 120.0, tol=TOLERANCIA)

    # Solución exacta: se despeja t de la fórmula de v(t)
    t_exacto = 60.0 - np.log(2500.0 / (v_target + 118.0) - 1.0) / 0.05

    # Orden de magnitud: 340 m/s a los 30 s, a unos 4 km de altitud. Los lanzadores reales
    # pasan Mach 1 entre los 30 y los 60 s. (A 4 km el sonido va algo más lento, unos
    # 324 m/s: por eso el Slider deja cambiar v_target.)
    return {
        "v_target": v_target, "t_exacto": t_exacto,
        "raices": {"numpy (cambio signo)": t_numpy,
                   "my_newton": t_newton, "my_biseccion": t_biseccion},
        "iteraciones": {"numpy (cambio signo)": None,
                        "my_newton": it_newton, "my_biseccion": it_biseccion},
        "t_crit": t_newton,
    }


# =============================================================================
# EXTRA: PRESIÓN DINÁMICA MÁXIMA (Max Q)   q = ½ ρ v²
# =============================================================================
def resolver_extra_max_q(h_km, v, t, h_tab, rho_tab):
    """Max Q con la densidad interpolada en escala logarítmica (y extrapolada por encima de 30 km)."""
    nodos_km = h_tab / 1000.0
    ln_rho = np.log(rho_tab)
    H = (nodos_km[-1] - nodos_km[-2]) / (ln_rho[-2] - ln_rho[-1])   # altura de escala [km]
    ln_rho_t = np.where(h_km <= nodos_km[-1],
                        my_interp_lineal(h_km, nodos_km, ln_rho),
                        ln_rho[-1] - (h_km - nodos_km[-1]) / H)
    rho_t = np.exp(ln_rho_t)
    q = 0.5 * rho_t * v ** 2 / 1000.0                                # [kPa]
    i = int(np.argmax(q))
    # Orden de magnitud: Max Q a unos 10 km, como en lanzadores reales (10-15 km). El valor
    # (79 kPa) es más alto que en ellos (unos 35 kPa) porque este perfil acelera más deprisa.
    return {"q": q, "q_max": q[i], "t_max_q": t[i], "h_max_q": h_km[i], "H": H}


def calcular_todo():
    """Resuelve todos los apartados (el 4 usa la altitud del 3)."""
    r1 = resolver_apartado_1(A_masas, b_masas)
    r2 = resolver_apartado_2(V_sensor, P_sensor)
    r3 = resolver_apartado_3(t_vuelo, v_vuelo)
    r4 = resolver_apartado_4(r3["h_perfil"], altitudes_tab, densidades_tab, t_vuelo)
    r5 = resolver_apartado_5(t_vuelo, v_vuelo)
    r6 = resolver_apartado_6(V_TARGET_DEFECTO)
    rx = resolver_extra_max_q(r4["h_km"], v_vuelo, t_vuelo, altitudes_tab, densidades_tab)
    return {1: r1, 2: r2, 3: r3, 4: r4, 5: r5, 6: r6, 7: rx}


# =============================================================================
# INFORME POR CONSOLA (resultados con unidades e interpretación)
# =============================================================================
def _cabecera(texto):
    print("\n" + "=" * 78 + f"\n {texto}\n" + "=" * 78)


def informe_apartado_1(r):
    _cabecera("APARTADO 1 - SISTEMA LINEAL: Balance de masas de propelente")
    for metodo, m in r["soluciones"].items():
        print(f"  {metodo:<17} m1 = {m[0]:10.2f} kg | m2 = {m[1]:10.2f} kg | "
              f"m3 = {m[2]:10.2f} kg | ‖A·m-b‖ = {r['residuos'][metodo]:.1e}")
    print(f"  LU con pivoteo: P·A = L·U verificado -> {r['lu_correcta']}")
    print(f"  Matriz original diagonal dominante: {r['diag_dominante_original']} "
          f"-> se usa un sistema equivalente (dominante: {r['diag_dominante_equivalente']})")
    print(f"  Iteraciones hasta tol = {TOLERANCIA:.0e}:  Jacobi = {r['it_jacobi']} | "
          f"Gauss-Seidel = {r['it_gs']}")
    m = r["masas"]
    print(f"  -> Interpretación: el tanque 1 alberga {m[0]:.0f} kg, el doble que el 2 "
          f"({m[1]:.0f} kg), y m1+m2 = {m[0]+m[1]:.0f} kg supera a m3 = {m[2]:.0f} kg en "
          f"15000 kg: se cumplen las tres condiciones del enunciado.")


def informe_apartado_2(r):
    _cabecera("APARTADO 2 - REGRESIÓN LINEAL: Calibración del sensor de presión")
    print(f"  np.polyfit             P(V) = {r['theta1_np']:.4f}·V + ({r['theta0_np']:.4f}) kPa")
    print(f"  my_linear_regression   P(V) = {r['theta1_my']:.4f}·V + ({r['theta0_my']:.4f}) kPa")
    print(f"  Diferencia máxima entre métodos: {r['dif_max']:.1e} | R² = {r['r2']:.6f}")
    print(f"  -> Interpretación: cada voltio equivale a {r['theta1_my']:.2f} kPa de presión "
          f"dinámica; el offset ({r['theta0_my']:.2f} kPa) es casi nulo y R² ≈ 1 confirma "
          f"que el transductor es lineal en todo su rango operativo (0-5 V).")


def informe_apartado_3(r):
    _cabecera("APARTADO 3 - INTEGRACIÓN NUMÉRICA: Reconstrucción de la altitud")
    for metodo, h in r["h_final"].items():
        print(f"  {metodo:<14} h(120 s) = {h:12.4f} m   (error = {abs(h - r['h_final_exacta']):.1e} m)")
    print(f"  Valor exacto (analítico) h(120 s) = {r['h_final_exacta']:.4f} m")
    print(f"  Error máximo del perfil acumulado h(t): {r['error_perfil_max']:.3f} m")
    print(f"  -> Interpretación: a los 2 minutos el vehículo está a "
          f"{r['h_final_exacta']/1000:.1f} km, por encima de la línea de Kármán (100 km): "
          f"la primera etapa ha sacado a la sonda de la atmósfera densa.")


def informe_apartado_4(r):
    _cabecera("APARTADO 4 - INTERPOLACIÓN 1D: Densidad atmosférica ρ(t)")
    print(f"  Densidad a t = 60 s (h = {r['h_km'][r['i60']]:.2f} km):")
    for metodo, rho in r["rho_t60"].items():
        print(f"    {metodo:<22} ρ = {rho:.5f} kg/m³")
    print(f"  Diferencia np.interp vs my_interp_lineal: {r['dif_lineal']:.1e} kg/m³")
    print(f"  Diferencia entre polinomios (Vandermonde/Lagrange/polyfit): {r['dif_polinomios']:.1e} kg/m³")
    print(f"  Mínimo del polinomio de grado 6 en [0, 30] km: {r['min_polinomio']:.4f} kg/m³ "
          f"(< 0.018 del último nodo -> oscilación de Runge)")
    print(f"  -> Interpretación: la densidad cae un {100*(1-r['rho_my_lineal'][r['i60']]/1.225):.0f} % "
          f"en el primer minuto; a partir de t = {r['t_fuera_tabla']:.1f} s el vehículo supera "
          f"los 30 km y abandona el modelo tabulado (atmósfera prácticamente despreciable).")


def informe_apartado_5(r):
    _cabecera("APARTADO 5 - DERIVACIÓN NUMÉRICA: Aceleración estructural")
    for metodo, err in r["errores"].items():
        print(f"  {metodo:<24} error máximo frente a la exacta = {err:.2e} m/s²")
    print(f"  my_derivada_numerica frente a np.gradient: dif = {r['dif_my_numpy']:.1e} m/s²")
    print(f"  Esquema del enunciado (extremos de 1er orden): my_ vs np.gradient -> dif = {r['dif_1er_orden']:.1e} m/s²")
    print(f"  a(0) = {r['a_inicial']:.3f} m/s² | a(120) = {r['a_final']:.3f} m/s²")
    print(f"  Aceleración máxima: {r['a_max']:.2f} m/s² = {r['a_max']/G0:.2f} g en t = {r['t_a_max']:.0f} s")
    print(f"  -> Interpretación: el pico de {r['a_max']/G0:.2f} g ({r['a_max']/G0 + 1:.2f} g sumando la gravedad, "
          f"que la sonda también nota) está dentro de lo habitual en lanzadores (entre 3 y 5 g).")


def informe_apartado_6(r):
    _cabecera("APARTADO 6 - ECUACIÓN NO LINEAL: Instante crítico, v(t) = v_target")
    print(f"  v_target = {r['v_target']:.1f} m/s  |  t exacto (analítico) = {r['t_exacto']:.10f} s")
    for metodo, t in r["raices"].items():
        it = r["iteraciones"][metodo]
        if it is None:
            texto_it = "vectorizado    "
        else:
            texto_it = f"{it:3d} iteraciones"
        print(f"  {metodo:<21} t_crit = {t:.10f} s | {texto_it} | error = {abs(t - r['t_exacto']):.1e} s")
    print(f"  -> Interpretación: el vehículo llega a {r['v_target']:.0f} m/s (Mach 1 a nivel del mar) a los "
          f"{r['t_crit']:.2f} s del despegue; Newton converge cuadráticamente "
          f"({r['iteraciones']['my_newton']} iteraciones) frente a la convergencia lineal "
          f"de la bisección ({r['iteraciones']['my_biseccion']} iteraciones).")


def informe_extra(r):
    _cabecera("EXTRA - PRESIÓN DINÁMICA MÁXIMA (Max Q)")
    print(f"  Max Q = {r['q_max']:.2f} kPa en t = {r['t_max_q']:.0f} s (h = {r['h_max_q']:.2f} km)")
    print("  -> Interpretación: es el instante de máximo esfuerzo aerodinámico sobre el "
          "fuselaje; los lanzadores reducen empuje alrededor de este punto.")


def imprimir_informe(res):
    informe_apartado_1(res[1])
    informe_apartado_2(res[2])
    informe_apartado_3(res[3])
    informe_apartado_4(res[4])
    informe_apartado_5(res[5])
    informe_apartado_6(res[6])
    informe_extra(res[7])
    print()
