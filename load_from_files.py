import ast, re
import numpy as np
from typing import Dict, Set, Tuple

def _strip_comment(line: str) -> str:
    return line.split('#', 1)[0]

def _extract_literal_dict(block: str) -> dict:
    m = re.search(r'=\s*({.*})\s*$', block, flags=re.S)
    if m:
        block = m.group(1)
    else:
        i = block.find('{')
        j = block.rfind('}')
        if i == -1 or j == -1 or j <= i:
            raise ValueError("No se pudo localizar un literal de diccionario en el bloque.")
        block = block[i:j+1]
    return ast.literal_eval(block)

def _find_block(lines, label_hint: str) -> str:
    """
    Busca un bloque de diccionario en texto multilínea: empieza en la 1a '{'
    luego de encontrar una línea que mencione label_hint (p.ej. 'A' o 'S'),
    y termina cuando se balancean las llaves.
    Devuelve el literal del diccionario como string sin comentarios.
    """
    n = len(lines)
    i = 0
    # 1) buscar una línea que mencione el label (A o S)
    while i < n and label_hint not in lines[i]:
        i += 1
    if i == n:
        i = 0
    # 2) desde ahí, buscar la primera '{'
    start = None
    while i < n:
        if '{' in lines[i]:
            start = i
            break
        i += 1
    if start is None:
        raise ValueError(f"No se encontró '{{' para el bloque {label_hint}")

    # 3) recopilar hasta balancear llaves
    depth = 0
    buf = []
    j = start
    while j < n:
        raw = lines[j]
        clean = _strip_comment(raw).rstrip()
        if not clean:
            j += 1
            continue
        depth += clean.count('{')
        buf.append(clean)
        depth -= clean.count('}')
        if depth == 0:
            break
        j += 1
    if depth != 0:
        raise ValueError(f"Bloque {label_hint} sin cierre de llaves '}}'")

    # Une el bloque (por si las llaves están repartidas)
    text = '\n'.join(buf)
    return text

def load_A_S(path):
    from typing import Dict, Set
    import ast

    with open(path, 'r', encoding='utf-8') as f:
        lines = f.read().splitlines()  # ✅ _find_block espera lista de líneas

    # ✅ usar el segundo argumento posicional (label_hint), no 'encabezado='
    blockA = _find_block(lines, 'A')
    blockS = _find_block(lines, 'S')

    # Evaluar los diccionarios literales
    A_raw = _extract_literal_dict(blockA)
    S_raw = _extract_literal_dict(blockS)

    # Normalizar tipos (claves/valores a int)
    A: Dict[int, int] = {int(k): int(v) for k, v in A_raw.items()}

    """ S: Dict[int, Set[int]] = {int(i): set(int(x) for x in grp) for i, grp in S_raw.items()} """
    S: Dict[int, Set[int]] = {
    int(i): {int(x) for x in (grp if isinstance(grp, (list, set, tuple)) else [grp])}
    for i, grp in S_raw.items()
    }

    return A, S


def load_instance_with_memmap(inst_path: str,
                              mmap_path: str = "distances_memmap.dat",
                              dtype=np.float32):
    """
    Lee n, p y la matriz de distancias desde .txt a un memmap.
    Formato esperado:
      línea 1: n p
      siguientes n líneas: n números por fila
    """
    with open(inst_path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split()
        if len(header) < 2:
            raise ValueError("Primera línea debe contener n y p.")
        n, p = map(int, header[:2])

    D = np.memmap(mmap_path, mode="w+", dtype=dtype, shape=(n, n))
    with open(inst_path, "r", encoding="utf-8") as f:
        _ = f.readline()
        for i in range(n):
            row = f.readline().strip().split()
            if len(row) != n:
                raise ValueError(f"Fila {i} no tiene {n} columnas.")
            D[i, :] = np.array(row, dtype=dtype)
    D.flush()
    return n, p, D

def make_unit_demands_and_capacities(A, S, n: int, slack: float = 1.10):
    """Genera w y s cuando no vienen en la instancia.
       - Cada cliente tiene w_j = 1
       - Cada centro tiene s_i = 1000 (capacidad fija grande)
    """
    w = {int(j): 1 for j in A.keys()}
    s = {int(i): 1000 for i in S.keys()}  # capacidad fija por centro
    return w, s
