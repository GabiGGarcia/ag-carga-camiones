# Experimentos adicionales para el informe (no modifica ag_camiones.py)
import time, statistics, random
import ag_camiones as ag

def voraz():
    """Ordena por Valor/Peso y coloca cada paquete en el primer camión donde quepa (C1, luego C2)."""
    orden = sorted(range(ag.NUM_GENES), key=lambda i: ag.VALORES[i]/ag.PESOS[i], reverse=True)
    libre = {1: ag.CAPACIDADES[1], 2: ag.CAPACIDADES[2]}
    crom = [0]*ag.NUM_GENES
    for i in orden:
        for c in (1, 2):
            if ag.PESOS[i] <= libre[c]:
                crom[i] = c; libre[c] -= ag.PESOS[i]; break
    return crom

def tiempo(f, rep):
    t = time.perf_counter()
    for _ in range(rep): r = f()
    return (time.perf_counter()-t)/rep, r

tv, cv = tiempo(voraz, 1000)
print("VORAZ", cv, ag.calcular_fitness(cv, 30), ag.calcular_pesos(cv), f"{tv*1000:.4f} ms")
tb, (opt, opts, tot) = tiempo(ag.fuerza_bruta, 3)
print("FUERZA BRUTA", opt, len(opts), tot, f"{tb:.3f} s")
tg, rg = tiempo(lambda: ag.algoritmo_genetico(semilla=42), 20)
print("AG base", rg['mejor_fitness'], f"{tg*1000:.1f} ms", "evaluaciones", 30*101)
te, re_ = tiempo(lambda: ag.algoritmo_genetico(semilla=42, paciencia=20), 20)
print("AG early", re_['mejor_fitness'], re_['generacion_parada'], f"{te*1000:.1f} ms", "evaluaciones", 30*(re_['generacion_parada']+1))
tp, rp = tiempo(lambda: ag.algoritmo_genetico(semilla=42, tam_poblacion=150, paciencia=20), 5)
print("AG pob150 early", rp['mejor_fitness'], rp['generacion_parada'], f"{tp*1000:.1f} ms", "evaluaciones", 150*(rp['generacion_parada']+1))

# Robustez: 30 semillas (0..29)
for nombre, kw in [("base 100 gen", {}), ("early", {"paciencia":20}), ("pob150 early", {"tam_poblacion":150, "paciencia":20}), ("pob150 100gen", {"tam_poblacion":150})]:
    fits = [ag.algoritmo_genetico(semilla=s, **kw)['mejor_fitness'] for s in range(30)]
    print(nombre, "media", round(statistics.mean(fits),2), "de", round(statistics.stdev(fits),2), "min", min(fits), "max", max(fits), "exito", sum(f==555 for f in fits), "/30", "factibles", sum(f>0 for f in fits))
