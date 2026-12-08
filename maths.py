"""
maths.py
Métodos numéricos del proyecto Ares-I.
En cada apartado: primero la versión con numpy (np_) y después la nuestra (my_).
"""

import numpy as np


# =============================================================================
# APARTADO 1: SISTEMAS LINEALES  A·x = b
# =============================================================================

# --- numpy ---
def np_sistema_lineal(A, b):
    """Resuelve A·x = b con numpy."""
    return np.linalg.solve(A, b)


# --- my_ ---
def my_pivoting(A, b, k):
    """Pivoteo parcial escalado en la columna k (cambia A y b)."""
    s = np.max(np.abs(A[k:, k:]), axis=1)
    if np.any(s == 0.0):
        raise ValueError("La matriz es singular (fila nula).")
    ratios = np.abs(A[k:, k]) / s
    l = k + int(np.argmax(ratios))
    if ratios[l - k] == 0.0:
        raise ValueError("La matriz es singular (pivote nulo).")
    if l != k:
        A[[k, l], :] = A[[l, k], :]
        b[[k, l]] = b[[l, k]]


def my_back_substitution(U, y):
    """Sustitución regresiva: resuelve U·x = y (U triangular superior)."""
    N = len(y)
    x = np.zeros(N)
    for i in range(N - 1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i + 1:], x[i + 1:])) / U[i, i]
    return x


def my_forward_substitution(L, b):
    """Sustitución progresiva: resuelve L·y = b (L triangular inferior)."""
    N = len(b)
    y = np.zeros(N)
    for i in range(N):
        y[i] = (b[i] - np.dot(L[i, :i], y[:i])) / L[i, i]
    return y


def my_gauss(A_in, b_in):
    """Eliminación de Gauss con pivoteo + sustitución regresiva."""
    A = np.array(A_in, dtype=float)
    b = np.array(b_in, dtype=float)
    N = len(b)

    for k in range(N - 1):
        my_pivoting(A, b, k)
        for i in range(k + 1, N):
            factor = A[i, k] / A[k, k]
            A[i, k:] = A[i, k:] - factor * A[k, k:]
            b[i] = b[i] - factor * b[k]

    if A[-1, -1] == 0.0:
        raise ValueError("La matriz es singular.")
    return my_back_substitution(A, b)


def my_lu(A_in):
    """Factorización LU con pivoteo: P·A = L·U."""
    U = np.array(A_in, dtype=float)
    N = U.shape[0]
    L = np.eye(N)
    P = np.eye(N)

    for k in range(N - 1):
        l = k + int(np.argmax(np.abs(U[k:, k])))
        if U[l, k] == 0.0:
            raise ValueError("La matriz es singular.")
        if l != k:
            U[[k, l], :] = U[[l, k], :]
            P[[k, l], :] = P[[l, k], :]
            L[[k, l], :k] = L[[l, k], :k]
        for i in range(k + 1, N):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] = U[i, k:] - L[i, k] * U[k, k:]
    return P, L, U


def my_lu_solve(P, L, U, b):
    """Resuelve A·x = b con la LU:  L·y = P·b  y  U·x = y."""
    y = my_forward_substitution(L, P @ np.asarray(b, dtype=float))
    return my_back_substitution(U, y)


def my_es_diagonal_dominante(A):
    """True si A es estrictamente diagonal dominante por filas."""
    A = np.abs(np.asarray(A, dtype=float))
    diagonal = np.diag(A)
    resto = np.sum(A, axis=1) - diagonal
    return bool(np.all(diagonal > resto))


def my_jacobi(A_in, b_in, x0=None, tol=1e-10, max_iter=500):
    """Método de Jacobi. Devuelve (x, iteraciones, historial del residuo)."""
    A = np.asarray(A_in, dtype=float)
    b = np.asarray(b_in, dtype=float)
    D = np.diag(A)
    if np.any(D == 0.0):
        raise ValueError("Jacobi: hay ceros en la diagonal; reordena el sistema.")
    R = A - np.diag(D)
    x = np.zeros_like(b) if x0 is None else np.array(x0, dtype=float)
    norma_b = np.linalg.norm(b)
    historial = []

    for k in range(1, max_iter + 1):
        x = (b - R @ x) / D
        residuo = np.linalg.norm(b - A @ x) / norma_b
        historial.append(residuo)
        if residuo < tol:
            return x, k, np.array(historial)
    raise RuntimeError(f"Jacobi no converge en {max_iter} iteraciones.")


def my_gauss_seidel(A_in, b_in, x0=None, tol=1e-10, max_iter=500):
    """Método de Gauss-Seidel. Devuelve (x, iteraciones, historial del residuo)."""
    A = np.asarray(A_in, dtype=float)
    b = np.asarray(b_in, dtype=float)
    N = len(b)
    if np.any(np.diag(A) == 0.0):
        raise ValueError("Gauss-Seidel: hay ceros en la diagonal; reordena el sistema.")
    x = np.zeros_like(b) if x0 is None else np.array(x0, dtype=float)
    norma_b = np.linalg.norm(b)
    historial = []

    for k in range(1, max_iter + 1):
        for i in range(N):
            suma = np.dot(A[i, :i], x[:i]) + np.dot(A[i, i + 1:], x[i + 1:])
            x[i] = (b[i] - suma) / A[i, i]
        residuo = np.linalg.norm(b - A @ x) / norma_b
        historial.append(residuo)
        if residuo < tol:
            return x, k, np.array(historial)
    raise RuntimeError(f"Gauss-Seidel no converge en {max_iter} iteraciones.")


# =============================================================================
# APARTADO 2: REGRESIÓN LINEAL
# =============================================================================

# --- numpy ---
def np_regresion_lineal(x, y):
    """Recta y = m·x + n con np.polyfit. Devuelve (m, n)."""
    m, n = np.polyfit(x, y, 1)
    return m, n


# --- my_ ---
def my_linear_regression(x, y):
    """Recta y = m·x + n por mínimos cuadrados (ecuación normal). Devuelve (m, n)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    X = np.column_stack((x, np.ones_like(x)))
    theta = my_gauss(X.T @ X, X.T @ y)
    return theta[0], theta[1]


def my_r2(y, y_ajuste):
    """Coeficiente de determinación R²."""
    y = np.asarray(y, dtype=float)
    ss_res = np.sum((y - y_ajuste) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1.0 - ss_res / ss_tot


# =============================================================================
# APARTADO 3: INTEGRACIÓN
# =============================================================================

# --- numpy ---
def np_trapecio(y, x):
    """Regla del trapecio de numpy (np.trapezoid; np.trapz en versiones antiguas)."""
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x)
    return np.trapz(y, x)


# --- my_ ---
def my_trapecio(y, x):
    """Regla del trapecio compuesta (área total)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    return np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2.0)


def my_trapecio_acumulado(y, x):
    """Regla del trapecio acumulada (área hasta cada punto)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    areas = np.diff(x) * (y[:-1] + y[1:]) / 2.0
    return np.concatenate(([0.0], np.cumsum(areas)))


def my_simpson(y, x):
    """Regla de Simpson 1/3 compuesta (paso uniforme y número par de intervalos)."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    n = len(x) - 1
    if n % 2 != 0:
        raise ValueError("Simpson 1/3 necesita un número par de subintervalos.")
    h = x[1] - x[0]
    if not np.allclose(np.diff(x), h):
        raise ValueError("Simpson 1/3 necesita espaciado uniforme.")
    return h / 3.0 * (y[0] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-1:2]) + y[-1])


# =============================================================================
# APARTADO 4: INTERPOLACIÓN
# =============================================================================

# --- numpy ---
def np_interp_lineal(x_eval, x_nodos, y_nodos):
    """Interpolación lineal de numpy."""
    return np.interp(x_eval, x_nodos, y_nodos)


def np_polinomio_interpolante(x_eval, x_nodos, y_nodos):
    """Polinomio que pasa por los n nodos (np.polyfit de grado n-1)."""
    coefs = np.polyfit(x_nodos, y_nodos, len(x_nodos) - 1)
    return np.polyval(coefs, x_eval)


# --- my_ ---
def my_interp_lineal(x_eval, x_nodos, y_nodos):
    """Interpolación lineal a trozos."""
    x_nodos = np.asarray(x_nodos, dtype=float)
    y_nodos = np.asarray(y_nodos, dtype=float)
    x_eval = np.clip(np.asarray(x_eval, dtype=float), x_nodos[0], x_nodos[-1])

    idx = np.clip(np.searchsorted(x_nodos, x_eval), 1, len(x_nodos) - 1)
    x0, x1 = x_nodos[idx - 1], x_nodos[idx]
    y0, y1 = y_nodos[idx - 1], y_nodos[idx]
    return y0 + (y1 - y0) * (x_eval - x0) / (x1 - x0)


def my_vandermonde(x_nodos, y_nodos):
    """Coeficientes del polinomio interpolador (matriz de Vandermonde), de menor a mayor grado."""
    x_nodos = np.asarray(x_nodos, dtype=float)
    n = len(x_nodos)
    V = np.zeros((n, n))
    for j in range(n):                 # columna j: los nodos elevados a j
        V[:, j] = x_nodos ** j
    return my_gauss(V, y_nodos)


def my_polyval(coefs_crecientes, x):
    """Evalúa un polinomio con el método de Horner."""
    x = np.asarray(x, dtype=float)
    resultado = np.zeros_like(x)
    for c in coefs_crecientes[::-1]:
        resultado = resultado * x + c
    return resultado


def my_lagrange(x_eval, x_nodos, y_nodos):
    """Polinomio interpolador de Lagrange."""
    x_nodos = np.asarray(x_nodos, dtype=float)
    y_nodos = np.asarray(y_nodos, dtype=float)
    x_eval = np.asarray(x_eval, dtype=float)
    n = len(x_nodos)

    p = np.zeros_like(x_eval)
    for j in range(n):
        L_j = np.ones_like(x_eval)
        for i in range(n):
            if i != j:
                L_j = L_j * (x_eval - x_nodos[i]) / (x_nodos[j] - x_nodos[i])
        p = p + y_nodos[j] * L_j
    return p


# =============================================================================
# APARTADO 5: DERIVACIÓN (fórmulas de 3 puntos)
# =============================================================================

# --- numpy ---
def np_derivada(y, x, edge_order=2):
    """Derivada con np.gradient."""
    return np.gradient(y, x, edge_order=edge_order)


# --- my_ ---
def _paso_uniforme(x):
    """Comprueba que el paso es uniforme y lo devuelve."""
    x = np.asarray(x, dtype=float)
    h = x[1] - x[0]
    if not np.allclose(np.diff(x), h):
        raise ValueError("Las diferencias finitas implementadas requieren paso uniforme.")
    return h


def my_derivada_centrada(y, x):
    """Diferencias centradas (extremos = NaN)."""
    y = np.asarray(y, dtype=float)
    h = _paso_uniforme(x)
    d = np.full_like(y, np.nan)
    d[1:-1] = (y[2:] - y[:-2]) / (2.0 * h)
    return d


def my_derivada_adelantada(y, x):
    """Diferencias adelantadas de 3 puntos (dos últimos = NaN)."""
    y = np.asarray(y, dtype=float)
    h = _paso_uniforme(x)
    d = np.full_like(y, np.nan)
    d[:-2] = (-3.0 * y[:-2] + 4.0 * y[1:-1] - y[2:]) / (2.0 * h)
    return d


def my_derivada_retrasada(y, x):
    """Diferencias retrasadas de 3 puntos (dos primeros = NaN)."""
    y = np.asarray(y, dtype=float)
    h = _paso_uniforme(x)
    d = np.full_like(y, np.nan)
    d[2:] = (3.0 * y[2:] - 4.0 * y[1:-1] + y[:-2]) / (2.0 * h)
    return d


def my_derivada_numerica(y, x, orden_extremos=2):
    """Centradas en el interior; en los extremos, 3 puntos (o 1 paso si orden_extremos=1)."""
    y = np.asarray(y, dtype=float)
    d = my_derivada_centrada(y, x)
    if orden_extremos == 1:
        h = _paso_uniforme(x)
        d[0] = (y[1] - y[0]) / h
        d[-1] = (y[-1] - y[-2]) / h
    else:
        d[0] = my_derivada_adelantada(y, x)[0]
        d[-1] = my_derivada_retrasada(y, x)[-1]
    return d


def my_derivada_funcion(f, x, h=1e-5):
    """Derivada centrada de una función f en x."""
    return (f(x + h) - f(x - h)) / (2.0 * h)


# =============================================================================
# APARTADO 6: ECUACIONES NO LINEALES  f(x) = 0
# =============================================================================

# --- numpy ---
def np_raiz_cambio_signo(f, a, b, n_puntos=12001):
    """Raíz de f en [a, b] con numpy (no tiene una función de raíces): se evalúa f en
    n_puntos, se busca el primer cambio de signo y se unen esos dos puntos con una recta."""
    x = np.linspace(a, b, n_puntos)
    fx = f(x)
    cambios = np.nonzero(np.diff(np.sign(fx)))[0]
    if cambios.size == 0:
        raise ValueError("No hay cambio de signo de f en el intervalo dado.")
    i = cambios[0]
    return x[i] - fx[i] * (x[i + 1] - x[i]) / (fx[i + 1] - fx[i])


# --- my_ ---
def my_newton(f, x0, df=None, tol=1e-10, max_iter=100):
    """Método de Newton-Raphson. Devuelve (raíz, iteraciones)."""
    x = float(x0)
    for k in range(1, max_iter + 1):
        pendiente = df(x) if df is not None else my_derivada_funcion(f, x)
        if pendiente == 0.0:
            raise ZeroDivisionError("Newton: derivada nula, elige otro punto inicial.")
        dx = -f(x) / pendiente
        x += dx
        if abs(dx) < tol:
            return x, k
    raise RuntimeError(f"Newton no converge en {max_iter} iteraciones.")


def my_biseccion(f, a, b, tol=1e-10, max_iter=200):
    """Método de la bisección (f(a) y f(b) con signos opuestos). Devuelve (raíz, iteraciones)."""
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("Bisección: f(a) y f(b) deben tener signos opuestos.")
    for k in range(1, max_iter + 1):
        c = 0.5 * (a + b)
        fc = f(c)
        if fc == 0.0 or 0.5 * (b - a) < tol:
            return c, k
        if fa * fc < 0:
            b = c
        else:
            a, fa = c, fc
    raise RuntimeError(f"Bisección no converge en {max_iter} iteraciones.")
