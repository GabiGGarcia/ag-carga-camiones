"""
PROYECTO: Optimización de carga de paquetes en una flota de 2 camiones
TÉCNICA : Algoritmo Genético (extensión del problema de la mochila múltiple)
CURSO   : Inteligencia Artificial

Librerías: random, itertools, csv, time (estándar) + pandas + matplotlib

Archivos que genera este script:
    evolucion_camiones.csv          -> registro por generación de la ejecución base
    evolucion_camiones_early.csv    -> registro por generación con Early Stopping
    resultados_experimentos.csv     -> tabla resumen de los 13 escenarios
    grafica1_convergencia_base.png
    grafica2_early_stopping.png
    grafica3_comparativa_global.png
"""

import csv
import itertools
import random
import time

import matplotlib

# False -> solo guarda los PNG (no abre ventanas).
# True  -> guarda los PNG y además abre cada gráfica en una ventana (para la sustentación).
MOSTRAR_GRAFICAS = False

if not MOSTRAR_GRAFICAS:
    matplotlib.use("Agg")  # backend sin ventanas: solo genera archivos PNG
import matplotlib.pyplot as plt
import pandas as pd


# =============================================================================
# 1. DATOS DEL PROBLEMA
# =============================================================================

# Capacidad máxima de cada camión en kg. La clave es el valor del gen.
CAPACIDADES = {1: 250, 2: 150}

# Cada paquete: (ID, peso en kg, valor/prioridad en puntos)
# Suma de pesos = 575 kg  > 400 kg de capacidad total.
PAQUETES = [
    ("P01", 45, 60),
    ("P02", 30, 50),
    ("P03", 70, 80),
    ("P04", 25, 40),
    ("P05", 55, 65),
    ("P06", 40, 70),
    ("P07", 65, 75),
    ("P08", 35, 45),
    ("P09", 50, 85),
    ("P10", 60, 55),
    ("P11", 20, 30),
    ("P12", 80, 90),
]

NUM_GENES = len(PAQUETES)                 # 12 genes, uno por paquete
PESOS = [p[1] for p in PAQUETES]          # lista de pesos en el orden del cromosoma
VALORES = [p[2] for p in PAQUETES]        # lista de valores en el orden del cromosoma

# =============================================================================
# 2. PARÁMETROS DEL ALGORITMO GENÉTICO (CONFIGURACIÓN BASE)
# =============================================================================

TAM_POBLACION = 30
TAM_TORNEO = 3
PROB_CRUCE = 0.85
PROB_MUTACION = 0.05
NUM_ELITE = 2
MAX_GENERACIONES = 100
PACIENCIA = 20          # generaciones seguidas sin mejora para Early Stopping
SEMILLA = 42            # semilla fija para que los resultados sean reproducibles


# =============================================================================
# 3. FUNCIONES DE DATOS
# =============================================================================

def mostrar_datos():
    """Imprime la tabla de paquetes con su relación Valor/Peso."""
    tabla = pd.DataFrame(PAQUETES, columns=["ID", "Peso_kg", "Valor_pts"])
    tabla["Valor/Peso"] = (tabla["Valor_pts"] / tabla["Peso_kg"]).round(3)
    print("=" * 70)
    print("DATOS DEL PROBLEMA")
    print("=" * 70)
    print(tabla.to_string(index=False))
    print("-" * 70)
    print(f"Peso total de los paquetes : {sum(PESOS)} kg")
    print(f"Valor total de los paquetes: {sum(VALORES)} pts")
    print(f"Capacidad Camión 1 = {CAPACIDADES[1]} kg | Camión 2 = {CAPACIDADES[2]} kg "
          f"| Total = {sum(CAPACIDADES.values())} kg")
    print()


# =============================================================================
# 4. REPRESENTACIÓN Y EVALUACIÓN
# =============================================================================

def crear_individuo():
    """Crea un cromosoma de 12 genes con valores aleatorios 0, 1 o 2."""
    return [random.randint(0, 2) for _ in range(NUM_GENES)]


def crear_poblacion(tam_poblacion):
    """Crea la población inicial con 'tam_poblacion' individuos aleatorios."""
    return [crear_individuo() for _ in range(tam_poblacion)]


def calcular_pesos(cromosoma):
    """Devuelve (peso_camion_1, peso_camion_2) sumando los paquetes asignados a cada camión."""
    peso_c1 = sum(PESOS[i] for i in range(NUM_GENES) if cromosoma[i] == 1)
    peso_c2 = sum(PESOS[i] for i in range(NUM_GENES) if cromosoma[i] == 2)
    return peso_c1, peso_c2


def calcular_bueno_malo(cromosoma):
    """
    bueno = suma de valores de los paquetes cargados (gen 1 o 2).
    malo  = exceso_camion_1 + exceso_camion_2 (kg por encima de la capacidad, 0 si no excede).
    """
    bueno = sum(VALORES[i] for i in range(NUM_GENES) if cromosoma[i] != 0)
    peso_c1, peso_c2 = calcular_pesos(cromosoma)
    exceso_c1 = max(0, peso_c1 - CAPACIDADES[1])
    exceso_c2 = max(0, peso_c2 - CAPACIDADES[2])
    malo = exceso_c1 + exceso_c2
    return bueno, malo


def calcular_fitness(cromosoma, tam_poblacion):
    """Fitness a maximizar: fitness = bueno - k * (malo ** 2), con k = 10 * tam_poblacion."""
    k = 10 * tam_poblacion
    bueno, malo = calcular_bueno_malo(cromosoma)
    return bueno - k * (malo ** 2)


def es_factible(cromosoma):
    """Devuelve True si ningún camión supera su capacidad."""
    return calcular_bueno_malo(cromosoma)[1] == 0


# =============================================================================
# 5. OPERADORES GENÉTICOS
# =============================================================================

def seleccion_torneo(poblacion, fitnesses, tam_torneo):
    """
    Elige 'tam_torneo' individuos al azar (sin repetir) y devuelve una copia del de mayor fitness.
    Si el torneo es más grande que la población, se usa toda la población.
    """
    tam = min(tam_torneo, len(poblacion))
    indices = random.sample(range(len(poblacion)), tam)
    ganador = max(indices, key=lambda i: fitnesses[i])
    return poblacion[ganador][:]


def cruce_un_punto(padre1, padre2, prob_cruce):
    """
    Con probabilidad 'prob_cruce' corta ambos padres en un punto aleatorio (1..11)
    e intercambia las colas. Si no hay cruce, los hijos son copias de los padres.
    """
    if random.random() < prob_cruce:
        punto = random.randint(1, NUM_GENES - 1)
        hijo1 = padre1[:punto] + padre2[punto:]
        hijo2 = padre2[:punto] + padre1[punto:]
        return hijo1, hijo2
    return padre1[:], padre2[:]


def mutar(cromosoma, prob_mutacion):
    """
    Recorre cada gen; con probabilidad 'prob_mutacion' lo cambia por otro valor
    válido distinto al actual (por ejemplo, si es 1 pasa a 0 o a 2).
    """
    for i in range(NUM_GENES):
        if random.random() < prob_mutacion:
            opciones = [v for v in (0, 1, 2) if v != cromosoma[i]]
            cromosoma[i] = random.choice(opciones)
    return cromosoma


# =============================================================================
# 6. ALGORITMO GENÉTICO PRINCIPAL
# =============================================================================

def algoritmo_genetico(tam_poblacion=TAM_POBLACION, tam_torneo=TAM_TORNEO,
                       prob_cruce=PROB_CRUCE, prob_mutacion=PROB_MUTACION,
                       num_elite=NUM_ELITE, max_generaciones=MAX_GENERACIONES,
                       paciencia=None, semilla=None, imprimir=False):
    """
    Ejecuta el AG y devuelve un diccionario con:
        historial          -> lista con los datos de cada generación
        mejor_cromosoma    -> mejor solución encontrada en toda la ejecución
        mejor_fitness      -> fitness de esa solución
        generacion_parada  -> última generación ejecutada
    paciencia = None  -> se ejecutan todas las generaciones (parada base).
    paciencia = 20    -> Early Stopping si pasan 20 generaciones seguidas sin mejora.
    La generación 0 es la población inicial; luego se crean las generaciones 1..max_generaciones.
    """
    if semilla is not None:
        random.seed(semilla)

    poblacion = crear_poblacion(tam_poblacion)
    historial = []
    mejor_historico = None
    mejor_cromosoma_historico = None
    generaciones_sin_mejora = 0
    generacion = 0

    while True:
        # --- Evaluación de la población actual ---
        fitnesses = [calcular_fitness(ind, tam_poblacion) for ind in poblacion]
        idx_mejor = max(range(len(poblacion)), key=lambda i: fitnesses[i])
        mejor_fit_gen = fitnesses[idx_mejor]
        # Promedio SOLO para reporte (consola, CSV y gráficas): los individuos
        # penalizados por exceso de peso (fitness negativo) se truncan a 0 para que
        # el promedio no se distorsione con valores negativos extremos.
        # La selección, el elitismo y el mejor individuo usan 'fitnesses' sin truncar,
        # es decir, con la penalización cuadrática completa.
        promedio_gen = sum(max(0, f) for f in fitnesses) / len(fitnesses)

        # --- Actualización del mejor histórico y contador de Early Stopping ---
        if mejor_historico is None or mejor_fit_gen > mejor_historico:
            mejor_historico = mejor_fit_gen
            mejor_cromosoma_historico = poblacion[idx_mejor][:]
            generaciones_sin_mejora = 0
        else:
            generaciones_sin_mejora += 1

        # --- Registro de la generación ---
        historial.append({
            "Generacion": generacion,
            "Mejor_Fitness": mejor_fit_gen,
            "Fitness_Promedio": round(promedio_gen, 2),
            "Mejor_Cromosoma": "".join(map(str, poblacion[idx_mejor])),
        })
        if imprimir:
            print(f"Gen {generacion:3d} | Mejor: {mejor_fit_gen:8.1f} | "
                  f"Promedio: {promedio_gen:12.2f} | Sin mejora: {generaciones_sin_mejora:2d} | "
                  f"Cromosoma: {''.join(map(str, poblacion[idx_mejor]))}")

        # --- Criterios de parada ---
        if generacion >= max_generaciones:
            break
        if paciencia is not None and generaciones_sin_mejora >= paciencia:
            if imprimir:
                print(f">>> Early Stopping: {paciencia} generaciones seguidas sin mejora "
                      f"(parada en la generación {generacion}).")
            break

        # --- Elitismo: se copian los 'num_elite' mejores a la nueva población ---
        orden = sorted(range(len(poblacion)), key=lambda i: fitnesses[i], reverse=True)
        nueva_poblacion = [poblacion[i][:] for i in orden[:num_elite]]

        # --- Selección, cruce y mutación hasta completar la población ---
        while len(nueva_poblacion) < tam_poblacion:
            padre1 = seleccion_torneo(poblacion, fitnesses, tam_torneo)
            padre2 = seleccion_torneo(poblacion, fitnesses, tam_torneo)
            hijo1, hijo2 = cruce_un_punto(padre1, padre2, prob_cruce)
            nueva_poblacion.append(mutar(hijo1, prob_mutacion))
            if len(nueva_poblacion) < tam_poblacion:
                nueva_poblacion.append(mutar(hijo2, prob_mutacion))

        poblacion = nueva_poblacion
        generacion += 1

    return {
        "historial": historial,
        "mejor_cromosoma": mejor_cromosoma_historico,
        "mejor_fitness": mejor_historico,
        "generacion_parada": generacion,
    }


# =============================================================================
# 7. VERIFICACIÓN POR FUERZA BRUTA (3^12 = 531 441 combinaciones)
# =============================================================================

def fuerza_bruta(tam_poblacion=TAM_POBLACION):
    """
    Evalúa todas las combinaciones posibles de 12 genes con valores {0,1,2}
    y devuelve (mejor_fitness, lista_de_cromosomas_optimos, total_evaluadas).
    """
    mejor_fit = None
    optimos = []
    total = 0
    for combinacion in itertools.product((0, 1, 2), repeat=NUM_GENES):
        total += 1
        fit = calcular_fitness(combinacion, tam_poblacion)
        if mejor_fit is None or fit > mejor_fit:
            mejor_fit = fit
            optimos = [list(combinacion)]
        elif fit == mejor_fit:
            optimos.append(list(combinacion))
    return mejor_fit, optimos, total


# =============================================================================
# 8. REGISTRO EN CSV Y GRÁFICAS
# =============================================================================

def mostrar_o_cerrar(fig):
    """Si MOSTRAR_GRAFICAS es True abre la ventana de la figura; luego la cierra para liberar memoria."""
    if MOSTRAR_GRAFICAS:
        plt.show()  # el programa continúa cuando se cierra la ventana
    plt.close(fig)


def guardar_csv(historial, nombre_archivo):
    """Guarda el historial de generaciones en un CSV usando el módulo csv."""
    columnas = ["Generacion", "Mejor_Fitness", "Fitness_Promedio", "Mejor_Cromosoma"]
    with open(nombre_archivo, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(historial)
    print(f"[OK] Registro guardado en '{nombre_archivo}'")


def graficar_convergencia(nombre_csv, titulo, nombre_png, optimo=None):
    """Lee el CSV con pandas y grafica Mejor fitness y Fitness promedio por generación."""
    # dtype=str evita que pandas lea el cromosoma como número y borre ceros iniciales
    df = pd.read_csv(nombre_csv, dtype={"Mejor_Cromosoma": str})

    fig, ax = plt.subplots(figsize=(10, 5.5))

    # Curva del mejor fitness de cada generación (línea continua)
    ax.plot(df["Generacion"], df["Mejor_Fitness"], label="Mejor fitness",
            linewidth=2, linestyle="-")
    # Curva del fitness promedio con negativos truncados a 0 (línea punteada)
    ax.plot(df["Generacion"], df["Fitness_Promedio"], label="Fitness promedio (truncado a 0)",
            linewidth=1.5, linestyle=":")
    # Línea horizontal con el óptimo exacto calculado por fuerza bruta
    if optimo is not None:
        ax.axhline(optimo, color="gray", linestyle="--", linewidth=1.2,
                   label=f"Óptimo global (fuerza bruta) = {optimo}")

    # Eje Y lineal desde 0 hasta el óptimo + 40
    tope = (optimo if optimo is not None else df["Mejor_Fitness"].max()) + 40
    ax.set_ylim(0, tope)

    ax.set_title(titulo)
    ax.set_xlabel("Generación")
    ax.set_ylabel("Fitness")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(nombre_png, dpi=150)
    print(f"[OK] Gráfica guardada en '{nombre_png}'")
    mostrar_o_cerrar(fig)


def graficar_comparativa(escenarios, nombre_png, optimo=None):
    """Superpone en un solo gráfico la curva de 'Mejor Fitness Detectado' de cada escenario."""
    colores = {"Población": plt.cm.Blues, "Torneo": plt.cm.Oranges, "Mutación": plt.cm.Greens}
    estilos = {"Población": "-", "Torneo": "--", "Mutación": "-."}

    fig, ax = plt.subplots(figsize=(12, 6.5))
    for experimento in colores:
        grupo = [e for e in escenarios if e["experimento"] == experimento]
        for j, esc in enumerate(grupo):
            # Mejor fitness detectado acumulado (máximo histórico hasta cada generación)
            serie = pd.Series([h["Mejor_Fitness"] for h in esc["historial"]]).cummax()
            tono = colores[experimento](0.45 + 0.5 * j / max(1, len(grupo) - 1))
            ax.plot(range(len(serie)), serie, color=tono, linestyle=estilos[experimento],
                    linewidth=1.8, label=esc["etiqueta"])

    if optimo is not None:
        ax.axhline(optimo, color="black", linestyle=":", linewidth=1.2,
                   label=f"Óptimo global = {optimo}")

    todos = [h["Mejor_Fitness"] for e in escenarios for h in e["historial"]]
    ax.set_ylim(max(min(todos), 0) - 50, max(max(todos), optimo or 0) + 30)
    ax.set_title("Comparativa global: Mejor Fitness Detectado por escenario (Early Stopping)")
    ax.set_xlabel("Generación")
    ax.set_ylabel("Mejor fitness detectado")
    ax.grid(alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    fig.tight_layout()
    fig.savefig(nombre_png, dpi=150)
    print(f"[OK] Gráfica guardada en '{nombre_png}'")
    mostrar_o_cerrar(fig)


# =============================================================================
# 9. REPORTE DE UNA SOLUCIÓN
# =============================================================================

def describir_solucion(cromosoma, tam_poblacion=TAM_POBLACION):
    """Imprime qué paquetes van en cada camión, sus pesos y el fitness."""
    peso_c1, peso_c2 = calcular_pesos(cromosoma)
    bueno, malo = calcular_bueno_malo(cromosoma)
    c1 = [PAQUETES[i][0] for i in range(NUM_GENES) if cromosoma[i] == 1]
    c2 = [PAQUETES[i][0] for i in range(NUM_GENES) if cromosoma[i] == 2]
    fuera = [PAQUETES[i][0] for i in range(NUM_GENES) if cromosoma[i] == 0]
    print(f"  Cromosoma   : {cromosoma}")
    print(f"  Camión 1    : {c1} -> {peso_c1}/{CAPACIDADES[1]} kg")
    print(f"  Camión 2    : {c2} -> {peso_c2}/{CAPACIDADES[2]} kg")
    print(f"  No cargados : {fuera}")
    print(f"  bueno = {bueno} | malo = {malo} kg | "
          f"fitness = {calcular_fitness(cromosoma, tam_poblacion)} | factible = {malo == 0}")


# =============================================================================
# 10. MÓDULO DE EXPERIMENTOS
# =============================================================================

def ejecutar_experimento(nombre, parametro, valores, prefijo):
    """
    Ejecuta el AG con Early Stopping para cada valor del parámetro indicado.
    El resto de parámetros queda en la configuración base y se usa la misma semilla.
    """
    escenarios = []
    for valor in valores:
        config = {
            "tam_poblacion": TAM_POBLACION,
            "tam_torneo": TAM_TORNEO,
            "prob_mutacion": PROB_MUTACION,
        }
        config[parametro] = valor
        resultado = algoritmo_genetico(**config, paciencia=PACIENCIA, semilla=SEMILLA)
        peso_c1, peso_c2 = calcular_pesos(resultado["mejor_cromosoma"])
        escenarios.append({
            "experimento": nombre,
            "etiqueta": f"{prefijo}={valor}",
            "Parametro": valor,
            "Gen_Parada": resultado["generacion_parada"],
            "Mejor_Fitness": resultado["mejor_fitness"],
            "Peso_C1": peso_c1,
            "Peso_C2": peso_c2,
            "Factible": es_factible(resultado["mejor_cromosoma"]),
            "Mejor_Cromosoma": "".join(map(str, resultado["mejor_cromosoma"])),
            "historial": resultado["historial"],
        })
    return escenarios


def imprimir_tabla_experimento(titulo, escenarios, optimo):
    """Imprime la tabla comparativa de un experimento."""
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
    print("=" * 100)
    print(titulo)
    print("=" * 100)
    print(pd.DataFrame(filas).to_string(index=False))
    print()


def guardar_resumen_experimentos(escenarios, nombre_archivo, optimo):
    """Guarda en CSV la tabla resumen de todos los escenarios experimentales."""
    columnas = ["Experimento", "Parametro", "Gen_Parada", "Mejor_Fitness",
                "Porcentaje_Optimo", "Peso_C1", "Peso_C2", "Factible", "Mejor_Cromosoma"]
    with open(nombre_archivo, "w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        escritor.writerow(columnas)
        for e in escenarios:
            escritor.writerow([e["experimento"], e["Parametro"], e["Gen_Parada"],
                               e["Mejor_Fitness"], round(100 * e["Mejor_Fitness"] / optimo, 2),
                               e["Peso_C1"], e["Peso_C2"], e["Factible"], e["Mejor_Cromosoma"]])
    print(f"[OK] Resumen de experimentos guardado en '{nombre_archivo}'")


# =============================================================================
# 11. PROGRAMA PRINCIPAL
# =============================================================================

def main():
    # --- Paso 1: datos ---
    mostrar_datos()

    # --- Paso 2: óptimo global exacto por fuerza bruta ---
    print("=" * 70)
    print("VERIFICACIÓN POR FUERZA BRUTA")
    print("=" * 70)
    inicio = time.time()
    optimo, cromosomas_optimos, total = fuerza_bruta()
    print(f"Combinaciones evaluadas: {total} (3^{NUM_GENES})")
    print(f"Tiempo: {time.time() - inicio:.2f} s")
    print(f"Óptimo global (fitness): {optimo}")
    print(f"Cantidad de cromosomas óptimos distintos: {len(cromosomas_optimos)}")
    print("Ejemplo de solución óptima:")
    describir_solucion(cromosomas_optimos[0])
    print()

    # --- Paso 3: ejecución base (100 generaciones) ---
    print("=" * 70)
    print("EJECUCIÓN BASE: 100 generaciones, sin Early Stopping")
    print("=" * 70)
    base = algoritmo_genetico(semilla=SEMILLA)
    guardar_csv(base["historial"], "evolucion_camiones.csv")
    print(f"Mejor fitness del AG: {base['mejor_fitness']}")
    print(f"Cercanía al óptimo  : {100 * base['mejor_fitness'] / optimo:.2f} %")
    print(f"¿Alcanzó el óptimo global?: {'Sí' if base['mejor_fitness'] == optimo else 'No'}")
    describir_solucion(base["mejor_cromosoma"])
    graficar_convergencia("evolucion_camiones.csv",
                          "Gráfica 1: Convergencia base (100 generaciones)",
                          "grafica1_convergencia_base.png", optimo)
    print()

    # --- Paso 4: ejecución con Early Stopping ---
    print("=" * 70)
    print(f"EJECUCIÓN CON EARLY STOPPING (paciencia = {PACIENCIA} generaciones)")
    print("=" * 70)
    early = algoritmo_genetico(paciencia=PACIENCIA, semilla=SEMILLA, imprimir=True)
    guardar_csv(early["historial"], "evolucion_camiones_early.csv")
    print(f"Generación de parada: {early['generacion_parada']}")
    print(f"Mejor fitness       : {early['mejor_fitness']} "
          f"({100 * early['mejor_fitness'] / optimo:.2f} % del óptimo)")
    describir_solucion(early["mejor_cromosoma"])
    graficar_convergencia("evolucion_camiones_early.csv",
                          f"Gráfica 2: Convergencia con Early Stopping "
                          f"(parada en generación {early['generacion_parada']})",
                          "grafica2_early_stopping.png", optimo)
    print()

    # --- Paso 5: experimentos ---
    exp1 = ejecutar_experimento("Población", "tam_poblacion", [4, 30, 100, 150], "Pob")
    exp2 = ejecutar_experimento("Torneo", "tam_torneo", [2, 3, 5, 8, 12, 15], "Torneo")
    exp3 = ejecutar_experimento("Mutación", "prob_mutacion", [0.0, 0.05, 0.50], "Mut")

    imprimir_tabla_experimento("EXPERIMENTO 1: Tamaño de población", exp1, optimo)
    imprimir_tabla_experimento("EXPERIMENTO 2: Tamaño de torneo (k)", exp2, optimo)
    imprimir_tabla_experimento("EXPERIMENTO 3: Tasa de mutación", exp3, optimo)

    todos = exp1 + exp2 + exp3
    guardar_resumen_experimentos(todos, "resultados_experimentos.csv", optimo)
    graficar_comparativa(todos, "grafica3_comparativa_global.png", optimo)


if __name__ == "__main__":
    main()
