from graph_1S_AR import C_global
from load_from_files import load_A_S, load_instance_with_memmap, make_unit_demands_and_capacities

# === Semilla factible y utilidades ===
def is_assignment_feasible(A, S, w, s):
    """Verifica que:
       - cada cliente en S está en A con el mismo centro,
       - no se excede la capacidad de ningún centro,
       - todos los clientes con demanda aparecen asignados.
    """
    if not S:
        return False
    seen = set()
    for h, grp in S.items():
        load = sum(w.get(j, 1) for j in grp)
        if load > s.get(h, float('inf')) + 1e-9:
            return False
        for j in grp:
            if A.get(j) != h:
                return False
            seen.add(j)
    return len(seen) == len(w)


def _argmin_max_row(d):
    """Elige el índice (1..n) cuyo máximo a todos los nodos sea mínimo:
       i* = argmin_i max_j d[j,i]
    """
    n = len(d)
    best_i, best_val = None, float('inf')
    for i in range(1, n+1):
        mx = 0.0
        for j in range(1, n+1):
            dij = float(d[j-1][i-1])
            if dij > mx:
                mx = dij
        if mx < best_val:
            best_val = mx
            best_i = i
    return best_i


def _farthest_from_open(d, open_set):
    """Devuelve el nodo (1..n) más alejado de su centro abierto más cercano."""
    n = len(d)
    best_i, best_val = None, -1.0
    for i in range(1, n+1):
        if i in open_set:
            continue
        mind = float('inf')
        for o in open_set:
            dist = float(d[i-1][o-1])
            if dist < mind:
                mind = dist
        if mind > best_val:
            best_val = mind
            best_i = i
    return best_i


def _nearest_centers_ordered(d, j, open_set):
    """Centros abiertos ordenados por distancia creciente a j (1-based)."""
    pairs = []
    for o in open_set:
        pairs.append((float(d[j-1][o-1]), o))
    pairs.sort(key=lambda x: x[0])
    return [o for _, o in pairs]


def _rebalance_overloads(A, S, w, s, d, open_set, max_passes=2):
    """Intento simple de rebalance: mueve clientes de centros sobrecargados
       al centro abierto factible más cercano con capacidad libre.
    """
    for _ in range(max_passes):
        moved_any = False
        # calcular cargas
        load = {h: sum(w.get(j,1) for j in S.get(h, [])) for h in open_set}
        slack = {h: s.get(h, float('inf')) - load.get(h, 0) for h in open_set}
        # centros con sobrecarga
        overloaded = [h for h in open_set if slack[h] < 0]
        if not overloaded:
            return True
        # ordenar candidatos receptores por slack descendente
        receivers = [h for h in open_set if slack[h] > 0]
        receivers.sort(key=lambda h: slack[h], reverse=True)
        if not receivers:
            return False

        for h in overloaded:
            # Ordena clientes de h por distancia ascendente a receptores (para mover el "más barato")
            # tomamos orden por "mejor receptor" más cercano
            for j in list(S[h]):
                # buscar receptor con capacidad
                best_recv = None
                best_recv_dist = float('inf')
                for r in receivers:
                    if slack[r] <= 0:
                        continue
                    dist = float(d[j-1][r-1])
                    if dist < best_recv_dist:
                        best_recv_dist = dist
                        best_recv = r
                if best_recv is not None:
                    # mover j: actualizar A, S, loads, slack
                    S[h].remove(j)
                    S.setdefault(best_recv, set()).add(j)
                    A[j] = best_recv
                    load[h]    -= w.get(j,1)
                    slack[h]   += w.get(j,1)
                    load[best_recv]  += w.get(j,1)
                    slack[best_recv] -= w.get(j,1)
                    moved_any = True
                    # si h ya está sin sobrecarga, pasa al siguiente centro
                    if slack[h] >= 0:
                        break
        if not moved_any:
            return False
    return all(sum(w.get(j,1) for j in S[h]) <= s.get(h, float('inf')) + 1e-9 for h in open_set)

def compute_radius(d, A):
    # Radio = max_j d(j, A[j])
    return max(float(d[j-1][A[j]-1]) for j in A.keys())

def compute_weighted_sum(d, A, w):
    return sum(w.get(j,1)*float(d[j-1][A[j]-1]) for j in A.keys())

def reassign_all_greedy_with_cap(d, open_set, w, s):
    """Devuelve (A,S, factible) reasignando todos los clientes j a su centro abierto más cercano con capacidad.
       Si falta capacidad, hace un intentito de repair local (mover algunos clientes).
    """
    n = len(d)
    clients = list(w.keys())
    # ordenar clientes desde los peor cubiertos (más lejos de open_set) a los mejor cubiertos
    def mindist_to_open(j):
        return min(float(d[j-1][o-1]) for o in open_set)
    clients.sort(key=mindist_to_open, reverse=True)

    cap_left = {h: float(s.get(h, float('inf'))) for h in open_set}
    A = {}
    S = {h: set() for h in open_set}

    # asignación greedy
    for j in clients:
        dem = w.get(j,1)
        # centros abiertos ordenados por cercanía a j
        cands = sorted(open_set, key=lambda h: float(d[j-1][h-1]))
        placed = False
        for h in cands:
            if cap_left[h] >= dem:
                A[j] = h
                S[h].add(j)
                cap_left[h] -= dem
                placed = True
                break
        if not placed:
            # cae en el más cercano para intentar reparar
            h0 = cands[0]
            A[j] = h0
            S[h0].add(j)
            cap_left[h0] -= dem

    # reparación básica: mover de sobrecargados a libres, corto
    for _ in range(2):
        moved = False
        overloaded = [h for h in open_set if cap_left[h] < 0]
        receivers  = [h for h in open_set if cap_left[h] > 0]
        receivers.sort(key=lambda h: cap_left[h], reverse=True)
        if not overloaded or not receivers:
            break
        for h in overloaded:
            # mueve clientes de h hacia receptores cercanos
            for j in sorted(list(S[h]), key=lambda jj: float(d[jj-1][h-1]), reverse=True):
                dem = w.get(j,1)
                best_r = None
                best_dist = float('inf')
                for r in receivers:
                    if cap_left[r] >= dem:
                        dist = float(d[j-1][r-1])
                        if dist < best_dist:
                            best_dist = dist
                            best_r = r
                if best_r is not None:
                    S[h].remove(j)
                    S[best_r].add(j)
                    A[j] = best_r
                    cap_left[h]   += dem
                    cap_left[best_r] -= dem
                    moved = True
                    if cap_left[h] >= 0:
                        break
        if not moved:
            break

    # factibilidad final
    feasible = all(cap_left[h] >= -1e-9 for h in open_set)
    return A, S, feasible

def local_search_one_swap_best_improving(d, A, S, w, s, p, max_iters=20, time_budget_sec=None):
    import time
    start = time.time()
    # conjunto de centros abiertos/cerrados
    open_set = set(S.keys())
    all_nodes = set(range(1, len(d)+1))
    closed_set = list(all_nodes - open_set)

    best_A, best_S = A, S
    best_radius = compute_radius(d, A)

    for it in range(max_iters):
        improved = False
        best_move = None
        best_move_sol = None
        # re-enumerar por si cambian
        open_list = list(open_set)
        closed_list = list(all_nodes - open_set)

        for h in open_list:
            for k in closed_list:
                trial_open = (open_set - {h}) | {k}
                A2, S2, feas = reassign_all_greedy_with_cap(d, trial_open, w, s)
                if not feas:
                    continue
                r2 = compute_radius(d, A2)
                if r2 + 1e-12 < best_radius:
                    if (best_move is None) or (r2 < best_move_sol[0]):
                        best_move = (h, k)
                        best_move_sol = (r2, A2, S2)

                if time_budget_sec is not None and (time.time() - start) > time_budget_sec:
                    break
            if time_budget_sec is not None and (time.time() - start) > time_budget_sec:
                break

        if best_move is not None:
            # aplica el mejor swap
            h, k = best_move
            r2, A2, S2 = best_move_sol
            open_set = (open_set - {h}) | {k}
            best_radius = r2
            best_A, best_S = A2, S2
            improved = True
            # log mínimo
            print(f"[it {it+1}] swap {h}->{k} | radio: {best_radius:.6f}")
        if not improved:
            break

        if time_budget_sec is not None and (time.time() - start) > time_budget_sec:
            break

    return best_A, best_S, best_radius


def build_feasible_seed(d, w, p, s):
    """
    Construye una solución (A,S) factible con:
    1) Selección de p centros por Farthest-First,
    2) Asignación greedy por centro más cercano con capacidad,

    Retorna (A,S) o None si no logra factibilidad.
    """
    n = len(d)
    demands = dict(w)
    # 1) Elige p centros por farthest-first
    open_set = set()
    first = _argmin_max_row(d)
    open_set.add(first)
    while len(open_set) < p:
        nxt = _farthest_from_open(d, open_set)
        if nxt is None:
            nxt = min(set(range(1,n+1)) - open_set)
        open_set.add(nxt)

    # 2) Asignación greedy: procesa clientes lejanos primero
    clients = list(demands.keys())  # normalmente 1..n si hay demanda en todos
    def min_dist_to_open(j):
        return min(float(d[j-1][o-1]) for o in open_set)
    clients.sort(key=min_dist_to_open, reverse=True)

    # estructuras
    A = {}
    S = {h: set() for h in open_set}
    cap_left = {h: float(s.get(h, float('inf'))) for h in open_set}

    for j in clients:
        dj = demands.get(j, 1)
        assigned = False
        for h in _nearest_centers_ordered(d, j, open_set):
            if cap_left[h] >= dj:
                A[j] = h
                S[h].add(j)
                cap_left[h] -= dj
                assigned = True
                break
        if not assigned:
            # no cupo directo: asigna provisional al más cercano (para re-balance)
            h0 = _nearest_centers_ordered(d, j, open_set)[0]
            A[j] = h0
            S[h0].add(j)
            cap_left[h0] -= dj

    if _rebalance_overloads(A, S, w, s, d, open_set, max_passes=3) and is_assignment_feasible(A, S, w, s):
        return A, S
    return None

if __name__ == "__main__":
    # Rutas de tus archivos
    INST_PATH = "instancia_cpcp.txt"   
    ASIG_PATH = "asignacion_costo.txt" 
    MMAP_PATH = "distances_memmap.dat" 

    # 1) Carga instancia (distancias) con memmap
    n, p_max, d = load_instance_with_memmap(INST_PATH, mmap_path=MMAP_PATH, dtype=None)

    # 2) Carga solución inicial A y S
    A, S = load_A_S(ASIG_PATH)

    # 3) Genera w y s (unit-demand + slack de capacidad)
    w, s = make_unit_demands_and_capacities(A, S, n, slack=1.10)

    # 3.1) Si la asignación inicial no es factible, crear una semilla factible
    if not is_assignment_feasible(A, S, w, s):
        print("No hay asignación factible inicial. Construyendo semilla factible con farthest-first...")
        seed = build_feasible_seed(d, w, p_max, s)
        if seed is None:
            raise SystemExit("No se pudo construir una semilla factible. Revisa p y/o capacidades.")
        A, S = seed
        print("Semilla factible lista.")


# --- Métricas iniciales de la solución ---
def compute_initial_metrics(A, w, d):
    """Devuelve el costo ponderado (p-median) y el radio máximo (p-center)."""
    total_cost = 0.0
    max_radius = 0.0
    for i, center in A.items():
        dij = float(d[i-1][center-1])
        total_cost += w.get(i, 1) * dij
        if dij > max_radius:
            max_radius = dij
    return total_cost, max_radius


total_cost, max_radius = compute_initial_metrics(A, w, d)
print(f"Costo total ponderado (Σ w_i*d_ij): {total_cost:.6f}")
print(f"Radio máximo inicial (p-center):     {max_radius:.6f}")


# --- Verificación rápida de factibilidad global ---
def quick_infeasibility_checks(w, s, p):
    total_demand = sum(w.values())
    caps = list(s.values())
    if not caps:
        print("⚠️ No hay capacidades definidas.")
        return False

    caps_sorted = sorted(caps, reverse=True)
    max_cap = caps_sorted[0]
    sum_top_p = sum(caps_sorted[:p])
    total_capacity = sum(caps_sorted)

    # Reporte informativo
    print("— Chequeo rápido de factibilidad —")
    print(f"Demanda total      : {total_demand}")
    print(f"Capacidad total    : {total_capacity}")
    print(f"p                  : {p}")
    print(f"Cap. máx individual: {max_cap}")
    print(f"Suma top-{p} caps  : {sum_top_p}")

    errs = []

    # 1) Necesaria fuerte: la demanda total no puede exceder la suma de las p mayores capacidades
    if total_demand > sum_top_p:
        errs.append(f"Demanda total {total_demand} > suma de las {p} mayores capacidades {sum_top_p}")

    # 2) Cada cliente debe caber en algún centro
    for j, dj in w.items():
        if dj > max_cap:
            errs.append(f"Cliente {j} tiene demanda {dj} > capacidad máxima {max_cap}")

    if errs:
        print("⚠️  Posible inviabilidad detectada:")
        for e in errs:
            print("   -", e)
        print("   Ajusta p o las capacidades antes de continuar.")
        return False
    else:
        print("✅ Factibilidad global plausible. Continuando con la búsqueda local.")
        return True



# Llamar la verificación:
if not quick_infeasibility_checks(w, s, p_max):
    raise SystemExit("Abortando ejecución: parámetros inviables.")


print("n:", n, "p:", p_max)
print("len(A):", len(A), "len(S):", len(S))
print("S keys:", sorted(list(S.keys()))[:10])
print("C0:", float(C_global(S, d)))


# 4) Evalúa coste inicial
C0 = C_global(S, d)
print("C(S) inicial:", float(C0))

# --- Búsqueda local 1-swap (mejora de radio p-center) ---
print("\n=== Iniciando búsqueda local 1-swap (criterio de radio máximo) ===")

A_ls, S_ls, r_ls = local_search_one_swap_best_improving(
    d, A, S, w, s, p=p_max,
    max_iters=25,        
    time_budget_sec=120
)

print(f"Radio final tras LS: {r_ls:.6f}")
print(f"Costo ponderado final: {compute_weighted_sum(d, A_ls, w):.6f}")

# Actualiza si mejoró
r_ini = compute_radius(d, A)
if r_ls + 1e-12 < r_ini:
    A, S = A_ls, S_ls
    print(f"✅ Se aceptó la mejora: radio {r_ini:.6f} → {r_ls:.6f}")
else:
    print("ℹ️ No se encontró mejora en el vecindario 1-swap.")