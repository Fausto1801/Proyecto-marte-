"""
main.py
Ares-I: análisis telemétrico del lanzamiento de una sonda a Marte.
Construye el dashboard (menú, gráficas, Slider y panel de resultados).
Ejecución: python main.py
"""

import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider

from physics import (calcular_todo, imprimir_informe, resolver_apartado_6,
                     V_TARGET_DEFECTO, V_TARGET_MIN, V_TARGET_MAX)
from gui import COLOR, OPCIONES, INDICE_APARTADO_6, ZONA_GRAFICOS, VISTAS

# Letra grande para que se lea al proyectarlo
plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 13,
                     "legend.fontsize": 10.5, "xtick.labelsize": 11, "ytick.labelsize": 11})


def construir_interfaz(res):
    """Crea la ventana con el menú, las gráficas, el panel de texto y el Slider."""
    fig = plt.figure(figsize=(16, 9))
    fig.suptitle("Ares-I · Análisis telemétrico y aerodinámico del lanzamiento de una sonda a Marte",
                 fontsize=16, fontweight="bold")

    # Zona de gráficos
    ax1 = fig.add_axes(ZONA_GRAFICOS)
    ax2 = fig.add_axes(ZONA_GRAFICOS)

    # Panel de resultados
    ax_texto = fig.add_axes([0.29, 0.02, 0.68, 0.20])
    ax_texto.axis("off")
    texto = ax_texto.text(0.0, 1.0, "", va="top", ha="left", family="monospace", fontsize=10.5,
                          bbox=dict(boxstyle="round,pad=0.6", facecolor=COLOR["panel"],
                                    edgecolor=COLOR["borde"]))

    # Menú
    ax_radio = fig.add_axes([0.015, 0.40, 0.21, 0.48], facecolor=COLOR["panel"])
    ax_radio.set_title("Apartados", fontsize=15, fontweight="bold")
    radio = RadioButtons(ax_radio, OPCIONES, activecolor=COLOR["my1"])
    for etiqueta in radio.labels:
        etiqueta.set_fontsize(13)

    # Slider (solo en el apartado 6)
    ax_slider = fig.add_axes([0.06, 0.30, 0.15, 0.03], facecolor=COLOR["slider"])
    slider = Slider(ax_slider, "$v_{target}$\n[m/s]", V_TARGET_MIN, V_TARGET_MAX,
                    valinit=V_TARGET_DEFECTO, valstep=5.0, color=COLOR["my1"])

    def dibujar(etiqueta):
        """Se ejecuta al pulsar una opción del menú."""
        indice = OPCIONES.index(etiqueta)
        ax_slider.set_visible(indice == INDICE_APARTADO_6)
        if indice == INDICE_APARTADO_6:
            res[6] = resolver_apartado_6(slider.val)
        texto.set_text(VISTAS[indice](ax1, ax2, res[indice + 1]))
        fig.canvas.draw_idle()

    def al_mover_slider(_valor):
        """Se ejecuta al mover el Slider."""
        if radio.value_selected == OPCIONES[INDICE_APARTADO_6]:
            dibujar(OPCIONES[INDICE_APARTADO_6])

    radio.on_clicked(dibujar)
    slider.on_changed(al_mover_slider)
    dibujar(OPCIONES[0])
    return fig, radio, slider


def main():
    resultados = calcular_todo()
    imprimir_informe(resultados)
    fig, radio, slider = construir_interfaz(resultados)
    plt.show()


if __name__ == "__main__":
    main()
