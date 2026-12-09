# GRUPO 1: 
Ares-I · Análisis telemétrico del lanzamiento de una sonda a Marte


**INTEGRANTES:** Pablo Ruiz Sánchez, Jon Recio Ortega, Beltrán Rodríguez Diaz de la Campa y Fausto Rapisardi Ferrara



## Cómo ejecutarlo

```bash
pip install numpy matplotlib
python main.py          # dashboard + informe por consola
python validacion.py    # validación de nuestros métodos
```

## Ficheros

| Fichero | Qué hace |
|---|---|
| `main.py` | Programa principal: calcula los apartados, imprime el informe y abre el dashboard |
| `physics.py` | Datos del enunciado y resolución de los apartados |
| `maths.py` | Métodos numéricos: versión numpy (`np_`) y versión propia (`my_`) |
| `gui.py` | Interfaz gráfica: ventana con menú, Slider y panel de resultados, y las gráficas de cada apartado |
| `validacion.py` | Comprueba nuestros métodos con casos de prueba y con numpy |

## Apartados

| Apartado | Qué calculamos | Métodos |
|---|---|---|
| 1. Sistema lineal | Masa de propelente de cada tanque | Gauss, LU, Jacobi, Gauss-Seidel |
| 2. Regresión lineal | Calibración del sensor Pitot | Mínimos cuadrados |
| 3. Integración | Altitud del cohete | Trapecio, Simpson |
| 4. Interpolación | Densidad del aire | Lineal, Vandermonde, Lagrange |
| 5. Derivación | Aceleración de la sonda | Diferencias finitas de 3 puntos |
| 6. Ecuación no lineal | Instante de Mach 1 | Newton, bisección |
| Extra | Máxima presión dinámica (Max Q) | Interpolación + máximo |
