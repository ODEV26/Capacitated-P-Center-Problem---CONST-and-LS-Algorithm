# graph_1S_AR.py
# Customer Improvement Graph para CVPCP (Heurística 1S + AR de Scaparra et al., 2004)
from typing import Dict, List, Set, Tuple, Any
import math
import random

Assignment = Dict[int, int]      # cliente j -> facility i
Subsets    = Dict[int, Set[int]] # facility i -> {clientes}

def C_subset(i: int, S_i: Set[int], d: List[List[float]]) -> float:
    return 0.0 if not S_i else max(d[i-1][j-1] for j in S_i)

def C_global(S: Subsets, d: List[List[float]]) -> float:
    return 0.0 if not S else max(C_subset(i, S[i], d) for i in S)

def total_demand(S_i: Set[int], w: Dict[int, int]) -> int:
    return sum(w[j] for j in S_i)

def residual(i: int, S_i: Set[int], w: Dict[int,int], s: Dict[int,int]) -> int:
    return s[i] - total_demand(S_i, w)

def local_center_argmin_maxdist(
    candidates: List[int],
    clients: Set[int],
    d: List[List[float]],
    s: Dict[int,int],
    w: Dict[int,int]
) -> int:
    need = total_demand(clients, w)
    best, best_val = None, math.inf
    for j in candidates:
        if s[j] < need:
            continue
        val = 0.0 if not clients else max(d[j-1][k-1] for k in clients)
        if val < best_val:
            best, best_val = j, val
    return best if best is not None else candidates[0]

def subset_d1_d2(i: int, S_i: Set[int], d: List[List[float]]) -> Tuple[float, float]:
    if not S_i:
        return 0.0, 0.0
    dist_list = sorted((d[i-1][j-1] for j in S_i), reverse=True)
    d1 = dist_list[0]
    d2 = dist_list[1] if len(dist_list) > 1 else 0.0
    return d1, d2

def bottleneck_customers(S: Subsets, d: List[List[float]], C_S: float) -> Set[int]:
    B = set()
    for i, Si in S.items():
        for j in Si:
            if abs(d[i-1][j-1] - C_S) <= 1e-12:
                B.add(j)
    return B

class PseudoNode:
    __slots__ = ("fid",)
    def __init__(self, fid: int):
        self.fid = fid
    def __repr__(self) -> str:
        return f"p[{self.fid}]"
    def __hash__(self) -> int:
        return hash(("p", self.fid))
    def __eq__(self, other: Any) -> bool:
        return isinstance(other, PseudoNode) and self.fid == other.fid

def approximate_recentering_bounds(
    S: Subsets, d: List[List[float]], s: Dict[int,int], w: Dict[int,int]
) -> Tuple[Dict[int,int], Dict[int,float]]:
    n = len(d)
    nodes = list(range(1, n+1))
    taken = set(S.keys())
    new_center: Dict[int, int] = {}
    d1_approx: Dict[int, float] = {}
    for h, Sh in S.items():
        candidates = [u for u in nodes if u not in (taken - {h})]
        c_star = local_center_argmin_maxdist(candidates, Sh, d, s, w)
        new_center[h] = c_star
        d1_approx[h]  = C_subset(c_star, Sh, d)
    return new_center, d1_approx

def build_graph_1S_AR(
    A: Assignment, S: Subsets, w: Dict[int,int], s: Dict[int,int], d: List[List[float]],
    *, fast: bool = False, sample_per_subset: int = 0, rng_seed: int | None = None
) -> Tuple[Dict[Any, str], Dict[Any, List[Tuple[Any, float, str]]], float, Dict[int,float], Set[int]]:
    """
    Devuelve:
      nodes: dict nodo -> tipo ('origin'|'client'|'pseudo')
      adj:   dict nodo -> lista de (vecino, costo_arc_SP, etiqueta_arc)
      C_S:   costo global de la solución actual
      d2S:   dict facility -> d2(S_i)
      B:     conjunto de clientes "bottleneck"
    Modo rápido:
      - Si fast=True: arcos (j->k) sólo con k in B + hasta sample_per_subset extras por subconjunto.
    """
    if rng_seed is not None:
        random.seed(rng_seed)

    # --- métricas globales ---
    C_Si = {i: C_subset(i, S[i], d) for i in S}
    C_S  = max(C_Si.values()) if C_Si else 0.0
    d2S  = {i: subset_d1_d2(i, S[i], d)[1] for i in S}
    B    = bottleneck_customers(S, d, C_S)

    # --- recentering aproximado por subconjunto (AR) ---
    new_center, d1_approx = approximate_recentering_bounds(S, d, s, w)

    # --- nodos ---
    nodes: Dict[Any, str] = {"o": "origin"}
    for j in A.keys():
        nodes[j] = "client"
    pseudo: Dict[int, PseudoNode] = {i: PseudoNode(i) for i in S}
    for i, pn in pseudo.items():
        nodes[pn] = "pseudo"

    # --- adyacencias ---
    adj: Dict[Any, List[Tuple[Any, float, str]]] = {u: [] for u in nodes}

    # (o -> j)
    for j in A:
        i = A[j]
        cost_oj = d2S[i] - C_S  # Eq. (16)
        adj["o"].append((j, cost_oj, "o->j"))

    def cap_ok_move_into(h: int, need: int) -> bool:
        return residual(h, S[h], w, s) >= need

    # (j -> k)
    for j in A:
        i = A[j]

        # Conjunto destino de k: solo bottlenecks si fast=True
        k_candidates: List[int]
        if fast:
            k_candidates = list(B)
        else:
            k_candidates = list(A.keys())

        # Además, muestreo ligero por subconjunto (extras no-bottleneck)
        if fast and sample_per_subset > 0:
            for h in S:
                if h == i:
                    continue
                extras = 0
                for k in S[h]:
                    if k in B:
                        continue
                    # filtros mínimos rápidos (capacidad / distancia / AR) antes de añadir
                    if residual(h, S[h], w, s) + w[k] < w[j]:
                        continue
                    direct_ok = (d[h-1][j-1] < C_S - 1e-12)
                    ar_ok     = (d[new_center[h]-1][j-1] < C_S - 1e-12) and (d1_approx[h] < C_S - 1e-12)
                    if not (direct_ok or ar_ok):
                        continue
                    k_candidates.append(k)
                    extras += 1
                    if extras >= sample_per_subset:
                        break

        for k in k_candidates:
            if j == k:
                continue
            h = A[k]
            if i == h:
                continue
            # capacidad con expulsión de k (c.2)
            if residual(h, S[h], w, s) + w[k] < w[j]:
                continue
            # distancia: permitir si directa o vía AR
            direct_ok = (d[h-1][j-1] < C_S - 1e-12)
            ar_ok     = (d[new_center[h]-1][j-1] < C_S - 1e-12) and (d1_approx[h] < C_S - 1e-12)
            if not (direct_ok or ar_ok):
                continue
            # costo SP
            k_is_bneck = (k in B)
            if k_is_bneck:
                arc_cost = max(d[h-1][j-1], d2S[h]) - C_S
            else:
                arc_cost = 0.0
            # Si pasa, es un arco válido
            """ print(f"Arco válido entre {j} -> {k} con costo {arc_cost}")  # Debugging """
            adj[j].append((k, arc_cost, "j->k"))

    # (j -> p_h)
    for j in A:
        i = A[j]
        for h in S:
            if h == i:
                continue
            if not cap_ok_move_into(h, w[j]):
                continue
            direct_ok = (d[h-1][j-1] < C_S - 1e-12)
            ar_ok     = (d[new_center[h]-1][j-1] < C_S - 1e-12) and (d1_approx[h] < C_S - 1e-12)
            if not (direct_ok or ar_ok):
                continue
            adj[j].append((pseudo[h], 0.0, "j->p"))

    # (p_h -> o)
    for h, pn in pseudo.items():
        adj[pn].append(("o", 0.0, "p->o"))

    print(f"Total de nodos: {len(nodes)}")
    for node in nodes:
        """ print(f"Arcos de {node}: {adj[node]}") """


    return nodes, adj, C_S, d2S, B
