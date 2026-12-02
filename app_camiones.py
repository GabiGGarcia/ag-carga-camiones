"""
INTERFAZ WEB LOCAL (Streamlit) para ag_camiones.py

Este archivo NO modifica ag_camiones.py: solo importa sus constantes y funciones.

Estructura de carpetas esperada:
    ag_camiones.py
    app_camiones.py
    .streamlit/config.toml     -> tema claro en tonos azules

Ejecución:
    pip install streamlit
    streamlit run app_camiones.py
"""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from ag_camiones import (
    PAQUETES, CAPACIDADES, NUM_GENES,
    TAM_POBLACION, TAM_TORNEO, PROB_CRUCE, PROB_MUTACION,
    NUM_ELITE, MAX_GENERACIONES, PACIENCIA, SEMILLA,
    algoritmo_genetico, fuerza_bruta, calcular_pesos,
    calcular_bueno_malo, ejecutar_experimento,
)

# Valores de los 3 experimentos (los mismos del script base)
VALORES_POBLACION = [4, 30, 100, 150]
VALORES_TORNEO = [2, 3, 5, 8, 12, 15]
VALORES_MUTACION = [0.0, 0.05, 0.50]

# Nombre que se muestra para cada valor de gen
NOMBRE_DESTINO = {0: "No cargado", 1: "Camión 1", 2: "Camión 2"}

# Valores base de los controles, tomados de ag_camiones.py.
# La clave de cada entrada es también la 'key' del widget en st.session_state.
VALORES_BASE = {
    "tam_poblacion": TAM_POBLACION,      # 30
    "tam_torneo": TAM_TORNEO,            # 3
    "prob_cruce": PROB_CRUCE,            # 0.85
    "prob_mutacion": PROB_MUTACION,      # 0.05
    "num_elite": NUM_ELITE,              # 2
    "max_generaciones": MAX_GENERACIONES,  # 100
    "usar_early": False,
    "paciencia": PACIENCIA,              # 20
    "semilla": SEMILLA,                  # 42
}

# Paleta de colores de la interfaz y de las gráficas
AZUL_MARINO = "#1E3A8A"
AZUL_ACERO = "#3B82F6"
GRIS_PIZARRA = "#64748B"
COLORES_EXPERIMENTO = {
    "Población": ["#93C5FD", "#3B82F6", "#1D4ED8", "#1E3A8A"],                       # azules
    "Torneo": ["#312E81", "#4338CA", "#6366F1", "#0E7490", "#06B6D4", "#67E8F9"],     # índigo a cian
    "Mutación": ["#0F766E", "#14B8A6", "#475569"],                                   # verde azulado y pizarra
}
ESTILOS_EXPERIMENTO = {"Población": "-", "Torneo": "--", "Mutación": "-."}


# =============================================================================
# 1. ESTILO VISUAL (CSS)
# =============================================================================

CSS = """
<style>
/* Encabezado principal y subtítulo */
.titulo-principal { color: #1E3A8A; font-size: 2.1rem; font-weight: 700; margin-bottom: 0.1rem; }
.subtitulo { color: #475569; font-size: 1.02rem; margin-top: 0; margin-bottom: 1.2rem; }

/* Tarjetas para st.metric */
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #DBEAFE;
    border-radius: 10px;
    padding: 0.8rem 1rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
}
div[data-testid="stMetricLabel"] { color: #475569; }
div[data-testid="stMetricValue"] { color: #1E3A8A; }

/* Botones primarios */
button[kind="primary"], button[data-testid="stBaseButton-primary"] {
    background-color: #1D4ED8;
    border: 1px solid #1D4ED8;
    color: #FFFFFF;
}
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
    background-color: #1E40AF;
    border-color: #1E40AF;
    color: #FFFFFF;
}

/* Barras de progreso */
div[data-testid="stProgress"] div[role="progressbar"] > div > div > div {
    background-color: #2563EB;
}

/* Pestañas: texto e indicador azul en la pestaña activa */
.stTabs button[role="tab"][aria-selected="true"] { color: #1D4ED8; }
.stTabs div[data-baseweb="tab-highlight"] { background-color: #1D4ED8; }

/* Panel desplegable de la barra lateral */
section[data-testid="stSidebar"] div[data-testid="stExpander"] details {
    background-color: #FFFFFF;
    border: 1px solid #BFDBFE;
    border-radius: 10px;
}

/* Resumen de parámetros activos en la barra lateral */
.resumen-parametros {
    background-color: #FFFFFF;
    border: 1px solid #DBEAFE;
    border-radius: 10px;
    padding: 0.6rem 0.8rem;
    font-size: 0.86rem;
    color: #0F172A;
    line-height: 1.55;
}
</style>
"""


def aplicar_estilo():
    """Inserta el bloque CSS en la página."""
    st.markdown(CSS, unsafe_allow_html=True)


def estilo_ejes(ax):
    """Aplica el estilo común a una gráfica: fondo blanco, sin bordes superior ni derecho."""
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#475569")
    ax.grid(alpha=0.35, color="#CBD5E1")


# =============================================================================
# 2. FUNCIONES DE CÁLCULO CON CACHÉ
# =============================================================================

@st.cache_data(show_spinner="Evaluando las 3^12 = 531 441 combinaciones...")
def calcular_optimo_global():
    """Ejecuta fuerza_bruta() una sola vez y guarda el resultado en caché."""
    optimo, cromosomas_optimos, total = fuerza_bruta()
    return optimo, cromosomas_optimos, total


@st.cache_data(show_spinner="Ejecutando los 13 escenarios experimentales...")
def calcular_experimentos():
    """Ejecuta los 3 experimentos con la configuración base (Early Stopping y semilla fija)."""
    exp1 = ejecutar_experimento("Población", "tam_poblacion", VALORES_POBLACION, "Pob")
    exp2 = ejecutar_experimento("Torneo", "tam_torneo", VALORES_TORNEO, "Torneo")
    exp3 = ejecutar_experimento("Mutación", "prob_mutacion", VALORES_MUTACION, "Mut")
    return exp1, exp2, exp3


# =============================================================================
# 3. FUNCIONES DE TABLAS
# =============================================================================

def tabla_paquetes():
    """Devuelve un DataFrame con los 12 paquetes y su relación Valor/Peso."""
    df = pd.DataFrame(PAQUETES, columns=["ID", "Peso (kg)", "Valor (pts)"])
    df["Valor/Peso"] = (df["Valor (pts)"] / df["Peso (kg)"]).round(3)
    return df


def tabla_asignacion(cromosoma):
    """Devuelve un DataFrame que indica el destino de cada paquete según el cromosoma."""
    filas = []
    for i in range(NUM_GENES):
        id_paq, peso, valor = PAQUETES[i]
        filas.append({
            "ID": id_paq,
            "Peso (kg)": peso,
            "Valor (pts)": valor,
            "Gen": cromosoma[i],
            "Destino": NOMBRE_DESTINO[cromosoma[i]],
        })
    return pd.DataFrame(filas)


def tabla_experimento(escenarios, optimo):
    """Convierte la lista de escenarios de ejecutar_experimento() en un DataFrame."""
    filas = []
    for e in escenarios:
        filas.append({
            "Parámetro": e["Parametro"],
            "Gen. parada": e["Gen_Parada"],
            "Mejor Fitness": e["Mejor_Fitness"],
            "% del óptimo": round(100 * e["Mejor_Fitness"] / optimo, 2),
            "Peso C1 (kg)": e["Peso_C1"],
            "Peso C2 (kg)": e["Peso_C2"],
            "Factible": "Sí" if e["Factible"] else "No",
            "Mejor Cromosoma": e["Mejor_Cromosoma"],
        })
    return pd.DataFrame(filas)


def optimo_mas_cercano(cromosoma, cromosomas_optimos):
    """
    Entre todos los cromosomas óptimos, devuelve el que tiene menos genes distintos
    al cromosoma del AG (distancia de Hamming) y esa cantidad de genes distintos.
    """
    def distancia(optimo):
        return sum(1 for a, b in zip(cromosoma, optimo) if a != b)
    mejor = min(cromosomas_optimos, key=distancia)
    return mejor, distancia(mejor)


def tabla_comparacion(cromosoma, cromosoma_optimo):
    """Devuelve un DataFrame que compara, paquete por paquete, el destino del AG y el del óptimo."""
    filas = []
    for i in range(NUM_GENES):
        id_paq, peso, valor = PAQUETES[i]
        filas.append({
            "ID": id_paq,
            "Peso (kg)": peso,
            "Valor (pts)": valor,
            "Destino AG": NOMBRE_DESTINO[cromosoma[i]],
            "Destino óptimo": NOMBRE_DESTINO[cromosoma_optimo[i]],
            "Coincide": "Sí" if cromosoma[i] == cromosoma_optimo[i] else "No",
        })
    return pd.DataFrame(filas)


def resaltar_diferencias(fila):
    """Pinta de azul claro las filas donde el destino del AG no coincide con el óptimo."""
    color = "background-color: #DBEAFE" if fila["Coincide"] == "No" else ""
    return [color] * len(fila)


def paquetes_por_camion(cromosoma):
    """Devuelve tres listas de IDs: Camión 1, Camión 2 y no cargados."""
    c1 = [PAQUETES[i][0] for i in range(NUM_GENES) if cromosoma[i] == 1]
    c2 = [PAQUETES[i][0] for i in range(NUM_GENES) if cromosoma[i] == 2]
    fuera = [PAQUETES[i][0] for i in range(NUM_GENES) if cromosoma[i] == 0]
    return c1, c2, fuera


# =============================================================================
# 4. FUNCIONES DE GRÁFICAS (devuelven la figura para st.pyplot)
# =============================================================================

def figura_convergencia(historial, optimo, titulo):
    """Gráfica lineal: Mejor fitness, Fitness promedio truncado a 0 y línea del óptimo global."""
    df = pd.DataFrame(historial)
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#FFFFFF")
    estilo_ejes(ax)

    ax.plot(df["Generacion"], df["Mejor_Fitness"], label="Mejor fitness",
            color=AZUL_MARINO, linewidth=2.2, linestyle="-")
    # 'Fitness_Promedio' ya viene truncado a 0 desde algoritmo_genetico()
    ax.plot(df["Generacion"], df["Fitness_Promedio"], label="Fitness promedio (truncado a 0)",
            color=AZUL_ACERO, linewidth=1.6, linestyle=":")
    ax.axhline(optimo, color=GRIS_PIZARRA, linestyle="--", linewidth=1.3,
               label=f"Óptimo global (fuerza bruta) = {optimo}")

    ax.set_ylim(0, optimo + 40)
    ax.set_title(titulo, color=AZUL_MARINO, fontsize=12, loc="left")
    ax.set_xlabel("Generación", color="#475569")
    ax.set_ylabel("Fitness", color="#475569")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    return fig


def figura_comparativa(escenarios, optimo):
    """Superpone la curva de Mejor Fitness Detectado (máximo acumulado) de todos los escenarios."""
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#FFFFFF")
    estilo_ejes(ax)

    for experimento, paleta in COLORES_EXPERIMENTO.items():
        grupo = [e for e in escenarios if e["experimento"] == experimento]
        for j, esc in enumerate(grupo):
            serie = pd.Series([h["Mejor_Fitness"] for h in esc["historial"]]).cummax()
            ax.plot(range(len(serie)), serie, color=paleta[j % len(paleta)],
                    linestyle=ESTILOS_EXPERIMENTO[experimento], linewidth=1.9,
                    label=esc["etiqueta"])
    ax.axhline(optimo, color=GRIS_PIZARRA, linestyle=":", linewidth=1.3,
               label=f"Óptimo global = {optimo}")

    todos = [h["Mejor_Fitness"] for e in escenarios for h in e["historial"]]
    ax.set_ylim(max(min(todos), 0) - 50, optimo + 30)
    ax.set_title("Comparativa global: Mejor Fitness Detectado por escenario (Early Stopping)",
                 color=AZUL_MARINO, fontsize=12, loc="left")
    ax.set_xlabel("Generación", color="#475569")
    ax.set_ylabel("Mejor fitness detectado", color="#475569")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9, frameon=False)
    fig.tight_layout()
    return fig


# =============================================================================
# 5. BARRA LATERAL: PARÁMETROS DEL AG
# =============================================================================

def inicializar_estado():
    """Carga los valores base en st.session_state la primera vez que se abre la app."""
    for clave, valor in VALORES_BASE.items():
        if clave not in st.session_state:
            st.session_state[clave] = valor


def restaurar_valores_base():
    """Callback del botón: vuelve a poner en st.session_state los valores de ag_camiones.py."""
    for clave, valor in VALORES_BASE.items():
        st.session_state[clave] = valor


def mostrar_resumen_parametros():
    """Muestra en la barra lateral un resumen compacto de los parámetros activos."""
    s = st.session_state
    early = f"Sí (paciencia {s['paciencia']})" if s["usar_early"] else "No"
    st.sidebar.markdown(
        f"""<div class="resumen-parametros">
        <b>Población:</b> {s['tam_poblacion']} &nbsp;·&nbsp; <b>Torneo:</b> {s['tam_torneo']}<br>
        <b>Cruce:</b> {s['prob_cruce']:.2f} &nbsp;·&nbsp; <b>Mutación:</b> {s['prob_mutacion']:.2f}<br>
        <b>Elitismo:</b> {s['num_elite']} &nbsp;·&nbsp; <b>Generaciones:</b> {s['max_generaciones']}<br>
        <b>Early Stopping:</b> {early}<br>
        <b>Semilla:</b> {s['semilla']}
        </div>""",
        unsafe_allow_html=True,
    )


def leer_parametros():
    """Dibuja la barra lateral (resumen + panel desplegable) y devuelve los parámetros activos."""
    inicializar_estado()

    # El elitismo debe ser menor que la población; se ajusta antes de dibujar el control
    max_elite = min(10, st.session_state["tam_poblacion"] - 1)
    if st.session_state["num_elite"] > max_elite:
        st.session_state["num_elite"] = max_elite

    st.sidebar.markdown("### Configuración del sistema")
    st.sidebar.caption("En un entorno operativo estos parámetros permanecen preconfigurados. "
                       "Se exponen aquí solo para experimentación académica.")
    mostrar_resumen_parametros()
    st.sidebar.write("")

    # Todos los controles van dentro de un panel cerrado por defecto.
    # Los controles usan 'key' y toman su valor de st.session_state (sin parámetro 'value').
    with st.sidebar.expander("Parámetros técnicos del AG (modo experimentación)", expanded=False):
        st.slider("Tamaño de población", 4, 200, key="tam_poblacion",
                  help="Cantidad de planes de carga (cromosomas) que se evalúan en cada generación.")
        st.slider("Tamaño de torneo", 2, 20, key="tam_torneo",
                  help="Cantidad de planes de carga que compiten en cada torneo; "
                       "gana el de mayor fitness y pasa a ser padre.")
        st.slider("Probabilidad de cruce", 0.0, 1.0, step=0.01, key="prob_cruce",
                  help="Probabilidad de que dos planes de carga padres intercambien "
                       "sus asignaciones de paquetes a partir de un punto de corte.")
        st.slider("Probabilidad de mutación (por gen)", 0.0, 1.0, step=0.01, key="prob_mutacion",
                  help="Probabilidad de que la asignación de un paquete cambie a otro destino "
                       "(no cargado, Camión 1 o Camión 2).")
        st.slider("Elitismo (individuos conservados)", 0, max_elite, key="num_elite",
                  help="Cantidad de mejores planes de carga que pasan sin cambios "
                       "a la siguiente generación.")
        st.slider("Máximo de generaciones", 10, 500, key="max_generaciones",
                  help="Número máximo de generaciones que se ejecutan antes de detener el AG.")
        st.checkbox("Activar Early Stopping", key="usar_early",
                    help="Detiene el AG si el mejor fitness no mejora durante "
                         "la cantidad de generaciones indicada en la paciencia.")
        # El control de paciencia siempre se dibuja (deshabilitado si no hay Early Stopping)
        # para que Streamlit no borre su valor de st.session_state.
        st.slider("Paciencia (generaciones sin mejora)", 5, 100, key="paciencia",
                  disabled=not st.session_state["usar_early"],
                  help="Generaciones seguidas sin mejora del mejor plan de carga "
                       "que se aceptan antes de detener el AG.")
        st.number_input("Semilla", min_value=0, step=1, key="semilla",
                        help="Número que fija la secuencia aleatoria; con la misma semilla "
                             "y parámetros se obtienen los mismos planes de carga.")
        st.button("Restaurar valores base", on_click=restaurar_valores_base,
                  help="Vuelve a los valores definidos en ag_camiones.py.")

    s = st.session_state
    if s["tam_torneo"] > s["tam_poblacion"]:
        st.sidebar.warning("El torneo es mayor que la población: se usará toda la población.")

    return {
        "tam_poblacion": s["tam_poblacion"],
        "tam_torneo": s["tam_torneo"],
        "prob_cruce": s["prob_cruce"],
        "prob_mutacion": s["prob_mutacion"],
        "num_elite": s["num_elite"],
        "max_generaciones": s["max_generaciones"],
        "paciencia": s["paciencia"] if s["usar_early"] else None,
        "semilla": int(s["semilla"]),
    }


# =============================================================================
# 6. PESTAÑAS
# =============================================================================

def pestana_datos():
    """Pestaña 1: datos del problema y cálculo del óptimo global por fuerza bruta."""
    st.subheader("Paquetes")
    df = tabla_paquetes()
    st.dataframe(df, hide_index=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Capacidad Camión 1", f"{CAPACIDADES[1]} kg")
    col2.metric("Capacidad Camión 2", f"{CAPACIDADES[2]} kg")
    col3.metric("Capacidad total", f"{sum(CAPACIDADES.values())} kg")
    col4.metric("Peso total de paquetes", f"{df['Peso (kg)'].sum()} kg")

    st.subheader("Óptimo global por fuerza bruta")
    if st.button("Calcular óptimo global", type="primary"):
        st.session_state["fuerza_bruta_lista"] = True

    if st.session_state.get("fuerza_bruta_lista"):
        optimo, cromosomas_optimos, total = calcular_optimo_global()
        mejor = cromosomas_optimos[0]
        peso_c1, peso_c2 = calcular_pesos(mejor)
        c1, c2, fuera = paquetes_por_camion(mejor)

        st.success(f"Óptimo global: fitness = {optimo}  "
                   f"({total} combinaciones evaluadas, "
                   f"{len(cromosomas_optimos)} cromosomas óptimos distintos)")
        st.write(f"**Cromosoma óptimo (primero encontrado):** `{mejor}`")
        st.write(f"**Camión 1** ({peso_c1}/{CAPACIDADES[1]} kg): {', '.join(c1)}")
        st.write(f"**Camión 2** ({peso_c2}/{CAPACIDADES[2]} kg): {', '.join(c2)}")
        st.write(f"**No cargados:** {', '.join(fuera)}")

        with st.expander("Ver los cromosomas óptimos"):
            st.dataframe(pd.DataFrame({"Cromosoma": ["".join(map(str, c))
                                                     for c in cromosomas_optimos]}),
                         hide_index=True)


def mostrar_comparacion_optimo(cromosoma, bueno, optimo):
    """Compara la solución del AG con el cromosoma óptimo más parecido (de la fuerza bruta)."""
    st.subheader("Comparación con el óptimo global")
    cromosomas_optimos = calcular_optimo_global()[1]

    if cromosoma in cromosomas_optimos:
        st.success("El AG encontró uno de los cromosomas óptimos exactos.")
        return

    cromosoma_optimo, genes_distintos = optimo_mas_cercano(cromosoma, cromosomas_optimos)
    peso_o1, peso_o2 = calcular_pesos(cromosoma_optimo)

    col1, col2, col3 = st.columns(3)
    col1.metric("Valor cargado por el AG", f"{bueno} pts")
    col2.metric("Valor del óptimo global", f"{optimo} pts")
    col3.metric("Genes distintos", f"{genes_distintos} de {NUM_GENES}")

    st.write(f"**Óptimo más cercano al AG:** `{cromosoma_optimo}` "
             f"(Camión 1: {peso_o1}/{CAPACIDADES[1]} kg · Camión 2: {peso_o2}/{CAPACIDADES[2]} kg)")
    st.caption("Se elige, entre los óptimos encontrados por fuerza bruta, el que tiene menos "
               "genes distintos al resultado del AG. Las filas resaltadas son los paquetes "
               "con destino diferente.")
    tabla = tabla_comparacion(cromosoma, cromosoma_optimo)
    st.dataframe(tabla.style.apply(resaltar_diferencias, axis=1), hide_index=True)

    # Paquetes que el óptimo carga y el AG no (y al revés)
    solo_optimo = [PAQUETES[i][0] for i in range(NUM_GENES)
                   if cromosoma_optimo[i] != 0 and cromosoma[i] == 0]
    solo_ag = [PAQUETES[i][0] for i in range(NUM_GENES)
               if cromosoma[i] != 0 and cromosoma_optimo[i] == 0]
    st.write(f"**Cargados en el óptimo pero no en el AG:** {', '.join(solo_optimo) or 'ninguno'}")
    st.write(f"**Cargados en el AG pero no en el óptimo:** {', '.join(solo_ag) or 'ninguno'}")
    st.write(f"**Diferencia de valor:** {optimo - bueno} pts")


def pestana_simulacion(parametros):
    """Pestaña 2: ejecución del AG con los parámetros de la barra lateral."""
    st.subheader("Simulación del Algoritmo Genético")
    st.caption("Usa los parámetros activos de la barra lateral.")

    if st.button("Ejecutar Algoritmo Genético", type="primary"):
        with st.spinner("Ejecutando el AG..."):
            st.session_state["resultado_ag"] = algoritmo_genetico(**parametros)
            st.session_state["parametros_ag"] = parametros

    if "resultado_ag" not in st.session_state:
        st.info("Presiona el botón para ejecutar el AG.")
        return

    resultado = st.session_state["resultado_ag"]
    if st.session_state["parametros_ag"] != parametros:
        st.warning("Los parámetros cambiaron. Estos resultados son de la ejecución anterior.")

    # El óptimo se toma de la caché; si no se calculó antes, se calcula aquí
    optimo = calcular_optimo_global()[0]
    cromosoma = resultado["mejor_cromosoma"]
    peso_c1, peso_c2 = calcular_pesos(cromosoma)
    bueno, malo = calcular_bueno_malo(cromosoma)

    # Métricas principales
    col1, col2, col3 = st.columns(3)
    col1.metric("Mejor Fitness", resultado["mejor_fitness"])
    col2.metric("% respecto al óptimo global",
                f"{100 * resultado['mejor_fitness'] / optimo:.2f} %")
    col3.metric("Generación de parada", resultado["generacion_parada"])

    # Ocupación de cada camión (la barra se limita a 1.0 si hay exceso)
    st.write("**Peso ocupado por camión**")
    st.progress(min(peso_c1 / CAPACIDADES[1], 1.0),
                text=f"Camión 1: {peso_c1}/{CAPACIDADES[1]} kg")
    st.progress(min(peso_c2 / CAPACIDADES[2], 1.0),
                text=f"Camión 2: {peso_c2}/{CAPACIDADES[2]} kg")
    if malo > 0:
        st.error(f"La solución excede la capacidad en {malo} kg (no factible).")
    else:
        st.success(f"Solución factible: valor total cargado = {bueno} pts, exceso = 0 kg.")

    st.write(f"**Cromosoma resultante:** `{cromosoma}`")
    st.dataframe(tabla_asignacion(cromosoma), hide_index=True)

    mostrar_comparacion_optimo(cromosoma, bueno, optimo)

    # Gráfica de convergencia
    fig = figura_convergencia(resultado["historial"], optimo,
                              f"Convergencia del AG (parada en generación "
                              f"{resultado['generacion_parada']})")
    st.pyplot(fig)
    plt.close(fig)


def pestana_experimentos():
    """Pestaña 3: los 3 experimentos del script base y su gráfica comparativa."""
    st.subheader("Experimentos (configuración base, Early Stopping y semilla fija)")
    st.caption(f"Parámetros no variados: población={TAM_POBLACION}, torneo={TAM_TORNEO}, "
               f"mutación={PROB_MUTACION}, paciencia={PACIENCIA}, semilla={SEMILLA}. "
               f"La barra lateral no afecta a esta pestaña.")

    if st.button("Ejecutar los 3 Experimentos", type="primary"):
        st.session_state["experimentos_listos"] = True

    if not st.session_state.get("experimentos_listos"):
        st.info("Presiona el botón para ejecutar los experimentos.")
        return

    optimo = calcular_optimo_global()[0]
    exp1, exp2, exp3 = calcular_experimentos()

    st.markdown(f"**Experimento 1: Tamaño de población** {VALORES_POBLACION}")
    st.dataframe(tabla_experimento(exp1, optimo), hide_index=True)
    st.markdown(f"**Experimento 2: Tamaño de torneo (k)** {VALORES_TORNEO}")
    st.dataframe(tabla_experimento(exp2, optimo), hide_index=True)
    st.markdown(f"**Experimento 3: Tasa de mutación** {VALORES_MUTACION}")
    st.dataframe(tabla_experimento(exp3, optimo), hide_index=True)

    fig = figura_comparativa(exp1 + exp2 + exp3, optimo)
    st.pyplot(fig)
    plt.close(fig)


# =============================================================================
# 7. PROGRAMA PRINCIPAL
# =============================================================================

def main():
    """Configura la página, aplica el estilo, lee los parámetros y dibuja las 3 pestañas."""
    st.set_page_config(page_title="AG - Carga de 2 camiones", layout="wide")
    aplicar_estilo()

    st.markdown('<p class="titulo-principal">Optimización de carga de paquetes en 2 camiones</p>'
                '<p class="subtitulo">Algoritmo Genético · extensión del problema de la '
                'mochila múltiple · Camión 1: 250 kg · Camión 2: 150 kg · 12 paquetes</p>',
                unsafe_allow_html=True)

    parametros = leer_parametros()

    tab1, tab2, tab3 = st.tabs(["Datos y Fuerza Bruta", "Simulación del AG", "Experimentos"])
    with tab1:
        pestana_datos()
    with tab2:
        pestana_simulacion(parametros)
    with tab3:
        pestana_experimentos()


main()
