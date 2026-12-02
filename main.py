"""
main.py
Programa principal del proyecto Ares-I: calcula los apartados, imprime el
informe por consola y abre el dashboard.
Ejecución: python main.py
"""

import matplotlib.pyplot as plt

from physics import calcular_todo, imprimir_informe
from gui import construir_interfaz


def main():
    resultados = calcular_todo()
    imprimir_informe(resultados)
    fig, radio, slider = construir_interfaz(resultados)
    plt.show()


if __name__ == "__main__":
    main()
