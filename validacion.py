"""
validacion.py
Comprueba nuestras funciones (my_) con casos de solución conocida y comparándolas con numpy.
Ejecución: python validacion.py
"""

import numpy as np

from maths import (my_gauss, my_lu, my_lu_solve, my_jacobi, my_gauss_seidel,
                   my_linear_regression, my_r2, np_trapecio, my_trapecio, my_trapecio_acumulado,
                   my_simpson, my_interp_lineal, my_vandermonde, my_polyval, my_lagrange,
                   my_derivada_centrada, my_derivada_adelantada, my_derivada_retrasada,
                   my_derivada_numerica, np_raiz_cambio_signo, my_newton, my_biseccion)
from physics import (A_masas, b_masas, T_EQUIVALENTE, V_sensor, P_sensor, t_vuelo, v_vuelo,
                     altitudes_tab, densidades_tab, velocidad_teorica, aceleracion_teorica,
                     altitud_teorica)

TOL = 1e-8          # error máximo aceptado
resultados = []     # True/False de cada prueba


def comprobar(nombre, valor, referencia, tol=TOL):
    """Compara un resultado con su referencia e imprime OK o FALLO."""
    error = np.max(np.abs(np.array(valor) - np.array(referencia)))
    correcto = error < tol
    estado = "OK" if correcto else "FALLO"
    print(f"   {estado:<5}  {nombre:<52} error = {error:.1e}")
    resultados.append(correcto)


def titulo(texto):
    print("\n" + texto)
    print("-" * len(texto))


# =============================================================================
# APARTADO 1: SISTEMAS LINEALES
# =============================================================================
def validar_apartado_1():
    titulo("APARTADO 1 · Sistemas lineales")
    # Caso de prueba: x = (1, 1, 1)
    A = np.array([[2.0, 1.0, 1.0], [4.0, 3.0, 3.0], [8.0, 7.0, 9.0]])
    b = np.array([4.0, 10.0, 24.0])
    comprobar("my_gauss, caso de prueba x = (1, 1, 1)", my_gauss(A, b), [1, 1, 1])
    P, L, U = my_lu(A)
    comprobar("my_lu, caso de prueba x = (1, 1, 1)", my_lu_solve(P, L, U, b), [1, 1, 1])

    # Caso de prueba: 4x + y = 6, x + 3y = 7  ->  (1, 2)
    A2 = np.array([[4.0, 1.0], [1.0, 3.0]])
    b2 = np.array([6.0, 7.0])
    comprobar("my_jacobi, caso de prueba (1, 2)", my_jacobi(A2, b2)[0], [1, 2])
    comprobar("my_gauss_seidel, caso de prueba (1, 2)", my_gauss_seidel(A2, b2)[0], [1, 2])

    # Proyecto: comparación con numpy
    m_numpy = np.linalg.solve(A_masas, b_masas)
    comprobar("my_gauss frente a np.linalg.solve (masas)", my_gauss(A_masas, b_masas), m_numpy, 1e-6)
    P, L, U = my_lu(A_masas)
    comprobar("my_lu frente a np.linalg.solve (masas)", my_lu_solve(P, L, U, b_masas), m_numpy, 1e-6)
    comprobar("my_lu: P·A = L·U (masas)", P @ A_masas, L @ U)
    # Con el sistema equivalente de physics.py. Paran en 1e-10 relativo: les pedimos 1 gramo
    comprobar("my_jacobi frente a np.linalg.solve (masas)",
              my_jacobi(T_EQUIVALENTE @ A_masas, T_EQUIVALENTE @ b_masas)[0], m_numpy, 1e-3)
    comprobar("my_gauss_seidel frente a np.linalg.solve (masas)",
              my_gauss_seidel(T_EQUIVALENTE @ A_masas, T_EQUIVALENTE @ b_masas)[0], m_numpy, 1e-3)


# =============================================================================
# APARTADO 2: REGRESIÓN LINEAL
# =============================================================================
def validar_apartado_2():
    titulo("APARTADO 2 · Regresión lineal")
    # Caso de prueba: puntos sobre la recta y = 2x + 1
    x = np.array([0.0, 1.0, 2.0, 3.0])
    comprobar("my_linear_regression, recta y = 2x + 1", my_linear_regression(x, 2 * x + 1), [2, 1])
    comprobar("my_r2 de un ajuste perfecto = 1", my_r2(2 * x + 1, 2 * x + 1), 1)
    # Proyecto: comparación con numpy
    comprobar("my_linear_regression frente a np.polyfit (Pitot)",
              my_linear_regression(V_sensor, P_sensor), np.polyfit(V_sensor, P_sensor, 1))


# =============================================================================
# APARTADO 3: INTEGRACIÓN
# =============================================================================
def validar_apartado_3():
    titulo("APARTADO 3 · Integración")
    # Casos de prueba: trapecio exacto con rectas, Simpson exacto con cúbicas
    x = np.linspace(0, 4, 9)
    comprobar("my_trapecio, integral de 3x + 1 en [0, 4] = 28", my_trapecio(3 * x + 1, x), 28)
    x = np.linspace(0, 2, 5)
    comprobar("my_simpson, integral de x^3 en [0, 2] = 4", my_simpson(x ** 3, x), 4)
    # Proyecto: comparación con numpy
    h_numpy = np_trapecio(v_vuelo, t_vuelo)
    comprobar("my_trapecio frente a np.trapezoid (altitud) [m]", my_trapecio(v_vuelo, t_vuelo), h_numpy, 1e-6)
    comprobar("último valor del acumulado = trapecio total [m]",
              my_trapecio_acumulado(v_vuelo, t_vuelo)[-1], my_trapecio(v_vuelo, t_vuelo), 1e-6)
    # Frente a la altitud exacta a los 60 s (hay error del método, porque el paso es h = 1 s):
    # el trapecio se equivoca unos 2 m y Simpson unas diezmilésimas de metro
    h_60 = altitud_teorica(60.0)
    comprobar("my_trapecio_acumulado frente a exacta, h(60 s) [m]",
              my_trapecio_acumulado(v_vuelo, t_vuelo)[60], h_60, 3.0)
    comprobar("my_simpson frente a la exacta, h(60 s) [m]", my_simpson(v_vuelo[:61], t_vuelo[:61]), h_60, 1e-3)


# =============================================================================
# APARTADO 4: INTERPOLACIÓN
# =============================================================================
def validar_apartado_4():
    titulo("APARTADO 4 · Interpolación")
    # Caso de prueba: (0,1), (1,3), (2,7) son de p(x) = 1 + x + x^2
    xn = np.array([0.0, 1.0, 2.0])
    yn = np.array([1.0, 3.0, 7.0])
    comprobar("my_vandermonde, coeficientes de 1 + x + x^2", my_vandermonde(xn, yn), [1, 1, 1])
    comprobar("my_lagrange, p(1.5) = 4.75", my_lagrange(np.array([1.5]), xn, yn), 4.75)
    comprobar("my_interp_lineal, punto medio entre 3 y 7", my_interp_lineal(np.array([1.5]), xn, yn), 5)
    # Proyecto: comparación con numpy
    nodos = altitudes_tab / 1000
    h = np.linspace(0, 30, 61)
    comprobar("my_interp_lineal frente a np.interp (densidad)",
              my_interp_lineal(h, nodos, densidades_tab), np.interp(h, nodos, densidades_tab))
    coefs = np.polyfit(nodos, densidades_tab, len(nodos) - 1)
    comprobar("my_vandermonde frente a np.polyfit (densidad)",
              my_polyval(my_vandermonde(nodos, densidades_tab), h), np.polyval(coefs, h))
    comprobar("my_lagrange frente a np.polyfit (densidad)",
              my_lagrange(h, nodos, densidades_tab), np.polyval(coefs, h))


# =============================================================================
# APARTADO 5: DERIVACIÓN
# =============================================================================
def validar_apartado_5():
    titulo("APARTADO 5 · Derivación")
    # Caso de prueba: y = x^2  ->  y' = 2x (exacto con 3 puntos)
    x = np.linspace(0, 2, 11)
    comprobar("my_derivada_centrada, derivada de x^2 (interior)",
              my_derivada_centrada(x ** 2, x)[1:-1], 2 * x[1:-1])
    comprobar("my_derivada_adelantada, derivada de x^2", my_derivada_adelantada(x ** 2, x)[:-2], 2 * x[:-2])
    comprobar("my_derivada_retrasada, derivada de x^2", my_derivada_retrasada(x ** 2, x)[2:], 2 * x[2:])
    comprobar("my_derivada_numerica, derivada de x^2 (todos)", my_derivada_numerica(x ** 2, x), 2 * x)
    # Proyecto: comparación con numpy y con la exacta (con la exacta aceptamos 0.01 m/s²)
    comprobar("my_derivada_numerica frente a np.gradient [m/s^2]",
              my_derivada_numerica(v_vuelo, t_vuelo), np.gradient(v_vuelo, t_vuelo, edge_order=2))
    comprobar("my_derivada_numerica frente a la exacta [m/s^2]",
              my_derivada_numerica(v_vuelo, t_vuelo), aceleracion_teorica(t_vuelo), 0.01)


# =============================================================================
# APARTADO 6: ECUACIONES NO LINEALES
# =============================================================================
def validar_apartado_6():
    titulo("APARTADO 6 · Ecuaciones no lineales")
    # Caso de prueba: la raíz de x^2 - 2 es √2
    g = lambda x: x ** 2 - 2
    comprobar("my_newton, raíz de x^2 - 2", my_newton(g, 1.0)[0], np.sqrt(2))
    comprobar("my_biseccion, raíz de x^2 - 2", my_biseccion(g, 0.0, 2.0)[0], np.sqrt(2))
    # Proyecto: comparación con la solución exacta
    f = lambda t: velocidad_teorica(t) - 340.0
    t_exacto = 60.0 - np.log(2500.0 / (340.0 + 118.0) - 1.0) / 0.05
    comprobar("my_newton, instante de Mach 1 [s]", my_newton(f, 60.0, aceleracion_teorica)[0], t_exacto)
    comprobar("my_biseccion, instante de Mach 1 [s]", my_biseccion(f, 0.0, 120.0)[0], t_exacto)
    # La versión numpy une dos puntos separados 0,01 s con una recta: aceptamos 1e-6 s
    comprobar("my_newton frente a np_raiz_cambio_signo [s]",
              my_newton(f, 60.0, aceleracion_teorica)[0], np_raiz_cambio_signo(f, 0.0, 120.0), 1e-6)


def main():
    print("=" * 78)
    print(f" VALIDACIÓN DE LOS MÉTODOS NUMÉRICOS (tolerancia general = {TOL:.0e})")
    print("=" * 78)
    validar_apartado_1()
    validar_apartado_2()
    validar_apartado_3()
    validar_apartado_4()
    validar_apartado_5()
    validar_apartado_6()
    print("\n" + "=" * 78)
    print(f" RESUMEN: {sum(resultados)} de {len(resultados)} pruebas correctas")
    print("=" * 78)


if __name__ == "__main__":
    main()
