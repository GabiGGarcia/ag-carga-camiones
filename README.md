# Optimización de carga de paquetes en 2 camiones con Algoritmos Genéticos

Proyecto del curso **Inteligencia Artificial** (Ingeniería de Sistemas y Computación, USAT, 2026-II).

**Integrantes:** Carranza Aguilar, Fabian Nicolas · Guevara García, Gabriela Milagros
**Docente:** Villegas Cubas, Juan Elias

## Problema

Una distribuidora tiene 12 paquetes (575 kg en total, cada uno con un valor o prioridad) y dos camiones:
Camión 1 de 250 kg y Camión 2 de 150 kg. Hay que decidir qué paquetes cargar y en qué camión para
**maximizar el valor transportado sin exceder la capacidad de ningún camión**. Es una variante del
problema de la mochila múltiple.

## Algoritmo genético

| Elemento | Configuración |
| --- | --- |
| Cromosoma | Lista de 12 enteros: 0 = no se carga, 1 = Camión 1, 2 = Camión 2 |
| Población | 30 individuos aleatorios (semilla 42) |
| Fitness (maximizar) | `fitness = bueno - k * (malo ** 2)`, con `k = 10 * tamaño_población` |
| Selección | Torneo de tamaño 3 |
| Cruce | Un punto, probabilidad 0.85 |
| Mutación | Cambio de gen a otro valor válido, probabilidad 0.05 por gen |
| Reemplazo | Elitismo de 2 individuos |
| Parada | 100 generaciones, o Early Stopping de 20 generaciones sin mejora |

## Resultados (semilla 42)

| Método | Valor | % del óptimo |
| --- | --- | --- |
| Fuerza bruta (3^12 = 531 441 combinaciones) | 555 | 100 % |
| Algoritmo genético, configuración base | 540 | 97,3 % |
| Algoritmo genético, población 150 | 555 | 100 % |
| Regla voraz por valor/peso | 520 | 93,7 % |

## Archivos

| Archivo | Contenido |
| --- | --- |
| `ag_camiones.py` | Datos, algoritmo genético, fuerza bruta, Early Stopping, experimentos, CSV y gráficas |
| `app_camiones.py` | Interfaz web local con Streamlit |
| `experimentos_informe.py` | Comparación con la regla voraz, tiempos y prueba con 30 semillas |
| `.streamlit/config.toml` | Tema visual de la interfaz |
| `requirements.txt` | Librerías necesarias |

## Cómo ejecutar

```bash
pip install -r requirements.txt
python ag_camiones.py              # consola: genera CSV y gráficas PNG
python experimentos_informe.py     # comparación con otros métodos
streamlit run app_camiones.py      # interfaz web en http://localhost:8501
```
