"""Parte II — Implementação de algoritmos clássicos e benchmark estatístico (ca-GrQc).

Implementa manualmente, em Python puro sobre listas de adjacência (e matriz
densa restrita ao subgrafo conexo de 400 vértices para Floyd-Warshall), os
algoritmos:
BFS, DFS iterativa, verificação de Eulerianidade, Dijkstra, Bellman-Ford
(sub400), Floyd-Warshall (sub400), Tarjan iterativo (pontes e pontos de
articulação), Prim e Kruskal.

Documenta a modelagem de grafos não ponderados (peso unitário w = 1, acrescido de
validação complementar da AGM com pesos topológicos derivados w(u,v)=deg(u)+deg(v))
e a modelagem de Tarjan em grafos não direcionados vs SCCs no dígrafo simétrico.

Executa benchmarks com aquecimento (warm-up), ``time.perf_counter()``, Normal
(Z = 1.96) para n >= 30 e t-Student (scipy.stats.t.ppf) para n < 30, salvando
``results/metrics/part2_benchmarks.json`` e ``results/figures/part2_times.{pdf,png}``.
"""

from __future__ import annotations

import csv
import gc
import heapq
import json
import math
import random
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy import stats

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from plot_utils import configure_webmedia_style, save_figure

SEED = 42
INF_INT = 10**18
INF_FW = 10**9
Z_95 = 1.96

PROJECT_ROOT = SRC_DIR.parent
LCC_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "graph_lcc.csv"
SUB400_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "graph_sub400.csv"
MAPPINGS_PATH = PROJECT_ROOT / "data" / "processed" / "node_mappings.json"
METRICS_OUTPUT_PATH = PROJECT_ROOT / "results" / "metrics" / "part2_benchmarks.json"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def set_seed(seed: int = SEED) -> None:
    """Fixa sementes aleatórias em Python e NumPy para reprodutibilidade."""
    random.seed(seed)
    np.random.seed(seed)


def load_graph_pure_python(
    csv_path: Path,
) -> tuple[int, list[tuple[int, int]], list[list[int]]]:
    """Carrega um grafo não direcionado simples como lista de arestas e adjacências."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Arquivo CSV não encontrado: {csv_path}")

    edges: list[tuple[int, int]] = []
    max_node = -1
    nodes_present: set[int] = set()

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header != ["node_1", "node_2"]:
            raise ValueError(
                f"Cabeçalho inesperado em {csv_path.name}: {header}. Esperado ['node_1', 'node_2']."
            )
        for row in reader:
            if not row:
                continue
            u = int(row[0].strip())
            v = int(row[1].strip())
            if u == v:
                raise ValueError(f"Auto-loop inesperado em {csv_path.name}: ({u}, {v})")
            edges.append((u, v) if u < v else (v, u))
            nodes_present.add(u)
            nodes_present.add(v)
            if u > max_node:
                max_node = u
            if v > max_node:
                max_node = v

    num_vertices = len(nodes_present)
    if num_vertices == 0 or min(nodes_present) != 0 or max_node != num_vertices - 1:
        raise ValueError(f"Vértices em {csv_path.name} não são contíguos 0..N-1.")

    adj: list[list[int]] = [[] for _ in range(num_vertices)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    for neighbors in adj:
        neighbors.sort()

    return num_vertices, edges, adj


def bfs(adj: list[list[int]], source: int) -> tuple[list[int], list[int], int]:
    """Busca em Largura (BFS) iterativa sobre lista de adjacência. O(|V| + |E|)."""
    n = len(adj)
    dist = [INF_INT] * n
    parent = [-1] * n
    dist[source] = 0
    queue: deque[int] = deque([source])
    visited_count = 0

    while queue:
        u = queue.popleft()
        visited_count += 1
        du_next = dist[u] + 1
        for v in adj[u]:
            if dist[v] == INF_INT:
                dist[v] = du_next
                parent[v] = u
                queue.append(v)

    return dist, parent, visited_count


def dfs(adj: list[list[int]], source: int) -> tuple[list[int], list[int]]:
    """Busca em Profundidade (DFS) iterativa com pilha explícita. O(|V| + |E|)."""
    n = len(adj)
    visited = [False] * n
    parent = [-1] * n
    order: list[int] = []
    stack: list[tuple[int, int]] = [(source, -1)]

    while stack:
        u, p = stack.pop()
        if visited[u]:
            continue
        visited[u] = True
        parent[u] = p
        order.append(u)
        for v in reversed(adj[u]):
            if not visited[v]:
                stack.append((v, u))

    return order, parent


def check_eulerian(adj: list[list[int]]) -> dict[str, Any]:
    """Verifica existência de ciclo ou caminho Euleriano em grafo não direcionado. O(|V| + |E|)."""
    non_isolated = [idx for idx, nbs in enumerate(adj) if nbs]
    if not non_isolated:
        return {
            "classificacao": "Euleriano (trivial)",
            "conexo_nao_isolados": True,
            "num_vertices_grau_impar": 0,
            "num_vertices_grau_par": len(adj),
            "euleriano": True,
            "semi_euleriano": False,
            "amostra_vertices_impares": [],
        }

    dist, _, _ = bfs(adj, non_isolated[0])
    conexo = all(dist[v] < INF_INT for v in non_isolated)

    odd_vertices = [idx for idx, nbs in enumerate(adj) if len(nbs) % 2 == 1]
    odd_count = len(odd_vertices)
    even_count = len(adj) - odd_count

    if not conexo:
        classificacao = "Não Euleriano"
        euleriano = False
        semi_euleriano = False
    elif odd_count == 0:
        classificacao = "Euleriano"
        euleriano = True
        semi_euleriano = True
    elif odd_count == 2:
        classificacao = "Semi-Euleriano"
        euleriano = False
        semi_euleriano = True
    else:
        classificacao = "Não Euleriano"
        euleriano = False
        semi_euleriano = False

    return {
        "classificacao": classificacao,
        "conexo_nao_isolados": conexo,
        "num_vertices_grau_impar": odd_count,
        "num_vertices_grau_par": even_count,
        "euleriano": euleriano,
        "semi_euleriano": semi_euleriano,
        "amostra_vertices_impares": odd_vertices[:10],
    }


def dijkstra_unit_weight(
    adj: list[list[int]],
    source: int,
) -> tuple[list[int], list[int]]:
    """Algoritmo de Dijkstra com heap binário para arestas de peso unitário. O((|V|+|E|) log |V|)."""
    n = len(adj)
    dist = [INF_INT] * n
    parent = [-1] * n
    dist[source] = 0
    heap: list[tuple[int, int]] = [(0, source)]

    while heap:
        d, u = heapq.heappop(heap)
        if d != dist[u]:
            continue
        nd = d + 1
        for v in adj[u]:
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(heap, (nd, v))

    return dist, parent


def bellman_ford(
    num_vertices: int,
    directed_edges: list[tuple[int, int]],
    source: int,
    early_stop: bool = False,
) -> tuple[list[int], list[int], bool, int]:
    """Algoritmo de Bellman-Ford sobre lista de arestas direcionadas (peso w=1). O(|V|*|E|)."""
    dist = [INF_INT] * num_vertices
    parent = [-1] * num_vertices
    dist[source] = 0
    iterations_executed = 0

    for _ in range(num_vertices - 1):
        iterations_executed += 1
        updated = False
        for u, v in directed_edges:
            du = dist[u]
            if du != INF_INT and du + 1 < dist[v]:
                dist[v] = du + 1
                parent[v] = u
                updated = True
        if early_stop and not updated:
            break

    has_negative_cycle = False
    for u, v in directed_edges:
        du = dist[u]
        if du != INF_INT and du + 1 < dist[v]:
            has_negative_cycle = True
            break

    return dist, parent, has_negative_cycle, iterations_executed


def floyd_warshall(
    num_vertices: int,
    edges: list[tuple[int, int]],
) -> list[list[int]]:
    """Algoritmo de Floyd-Warshall em matriz densa |V|x|V| (restrito ao sub400). O(|V|^3)."""
    dist = [[INF_FW] * num_vertices for _ in range(num_vertices)]
    for i in range(num_vertices):
        dist[i][i] = 0
    for u, v in edges:
        dist[u][v] = 1
        dist[v][u] = 1

    for k in range(num_vertices):
        dk = dist[k]
        for i in range(num_vertices):
            dik = dist[i][k]
            if dik >= INF_FW:
                continue
            di = dist[i]
            for j in range(num_vertices):
                cand = dik + dk[j]
                if cand < di[j]:
                    di[j] = cand

    return dist


def tarjan_bridges_and_articulations(
    adj: list[list[int]],
) -> tuple[list[tuple[int, int]], list[int]]:
    """Algoritmo de Tarjan iterativo para encontrar todas as pontes e articulações. O(|V|+|E|)."""
    n = len(adj)
    disc = [-1] * n
    low = [-1] * n
    parent = [-1] * n
    is_ap = [False] * n
    bridges: list[tuple[int, int]] = []
    timer = 0

    for root in range(n):
        if disc[root] != -1:
            continue
        disc[root] = timer
        low[root] = timer
        timer += 1
        root_children = 0
        stack: list[list[int]] = [[root, 0]]

        while stack:
            u, idx = stack[-1]
            neighbors = adj[u]
            if idx < len(neighbors):
                v = neighbors[idx]
                stack[-1][1] = idx + 1
                if disc[v] == -1:
                    parent[v] = u
                    if u == root:
                        root_children += 1
                    disc[v] = timer
                    low[v] = timer
                    timer += 1
                    stack.append([v, 0])
                elif v != parent[u]:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                stack.pop()
                p = parent[u]
                if p != -1:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > disc[p]:
                        bridges.append((u, p) if u < p else (p, u))
                    if p != root and low[u] >= disc[p]:
                        is_ap[p] = True

        if root_children > 1:
            is_ap[root] = True

    bridges.sort()
    articulation_points = [idx for idx, flag in enumerate(is_ap) if flag]
    return bridges, articulation_points


def prim_mst_weighted(
    adj_weighted: list[list[tuple[int, int]]],
    start: int,
) -> tuple[list[tuple[int, int, int]], int]:
    """Algoritmo de Prim generalizado com heap binário. O((|V|+|E|) log |V|)."""
    n = len(adj_weighted)
    in_mst = [False] * n
    in_mst[start] = True
    heap: list[tuple[int, int, int]] = [(w, start, v) for v, w in adj_weighted[start]]
    heapq.heapify(heap)
    mst_edges: list[tuple[int, int, int]] = []
    total_weight = 0

    while heap and len(mst_edges) < n - 1:
        w, u, v = heapq.heappop(heap)
        if in_mst[v]:
            continue
        in_mst[v] = True
        mst_edges.append((u, v, w) if u < v else (v, u, w))
        total_weight += w
        for nxt, w_nxt in adj_weighted[v]:
            if not in_mst[nxt]:
                heapq.heappush(heap, (w_nxt, v, nxt))

    return mst_edges, total_weight


def kruskal_mst_weighted(
    num_vertices: int,
    weighted_edges: list[tuple[int, int, int]],
) -> tuple[list[tuple[int, int, int]], int]:
    """Algoritmo de Kruskal com ordenação e Union-Find (rank + path compression). O(|E| log |E|)."""
    sorted_edges = sorted(weighted_edges)

    parent = list(range(num_vertices))
    rank = [0] * num_vertices
    mst_edges: list[tuple[int, int, int]] = []
    total_weight = 0
    target_edges = num_vertices - 1

    for w, u, v in sorted_edges:
        ru = u
        while parent[ru] != ru:
            parent[ru] = parent[parent[ru]]
            ru = parent[ru]

        rv = v
        while parent[rv] != rv:
            parent[rv] = parent[parent[rv]]
            rv = parent[rv]

        if ru != rv:
            if rank[ru] < rank[rv]:
                parent[ru] = rv
            elif rank[ru] > rank[rv]:
                parent[rv] = ru
            else:
                parent[rv] = ru
                rank[ru] += 1

            mst_edges.append((u, v, w) if u < v else (v, u, w))
            total_weight += w
            if len(mst_edges) == target_edges:
                break

    return mst_edges, total_weight


def run_benchmark(
    name: str,
    fn: Callable[[], Any],
    graph_label: str,
    num_v: int,
    num_e: int,
    theoretical_complexity: str,
    theoretical_ops: int,
    applicability_note: str,
    slow_threshold_s: float = 2.0,
    n_fast: int = 30,
    n_slow: int = 10,
    force_n: int | None = None,
) -> tuple[dict[str, Any], Any]:
    """Executa warm-up + n rodadas cronometradas e calcula média, desvio padrão e IC 95%."""
    t0 = time.perf_counter()
    output = fn()
    warmup_s = time.perf_counter() - t0

    n_runs = force_n if force_n is not None else (n_fast if warmup_s < slow_threshold_s else n_slow)

    times_ms: list[float] = []
    for _ in range(n_runs):
        start = time.perf_counter()
        _ = fn()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        times_ms.append(elapsed_ms)

    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    std_ms = float(np.std(arr, ddof=1)) if n_runs > 1 else 0.0
    se_ms = std_ms / math.sqrt(n_runs)

    if n_runs >= 30:
        dist_name = "Normal (Z)"
        crit_value = Z_95
    else:
        dist_name = "t-Student"
        crit_value = float(stats.t.ppf(0.975, df=n_runs - 1))

    margin_ms = crit_value * se_ms
    ic_low = mean_ms - margin_ms
    ic_high = mean_ms + margin_ms
    ms_per_1e6_ops = (mean_ms / theoretical_ops) * 1_000_000.0 if theoretical_ops > 0 else 0.0

    record = {
        "algoritmo": name,
        "subgrafo_usado": graph_label,
        "num_vertices": num_v,
        "num_arestas": num_e,
        "complexidade_teorica": theoretical_complexity,
        "operacoes_teoricas_estimadas": theoretical_ops,
        "n": n_runs,
        "warmup_ms": warmup_s * 1000.0,
        "media_ms": mean_ms,
        "desvio_padrao_ms": std_ms,
        "erro_padrao_ms": se_ms,
        "distribuicao_ic": dist_name,
        "valor_critico": crit_value,
        "margem_erro_ms": margin_ms,
        "ic_low_ms": ic_low,
        "ic_high_ms": ic_high,
        "ic_95": [ic_low, ic_high],
        "ms_por_1e6_ops_teoricas": ms_per_1e6_ops,
        "justificativa_aplicabilidade": applicability_note,
        "tempos_ms": times_ms,
    }
    print(
        f"  - {name:34s} | {graph_label:6s} | n={n_runs:2d} ({dist_name:10s}) | "
        f"média={mean_ms:8.3f} ± {margin_ms:6.3f} ms (dp={std_ms:7.3f})"
    )
    return record, output


def verify_algorithm_outputs(
    n_lcc: int,
    n_sub: int,
    source_sub: int,
    bfs_lcc_dist: list[int],
    dfs_lcc_order: list[int],
    euler_res: dict[str, Any],
    dijk_lcc_dist: list[int],
    bfs_sub_dist: list[int],
    bf_sub_dist: list[int],
    bf_early_dist: list[int],
    bf_neg_cycle: bool,
    fw_sub_matrix: list[list[int]],
    prim_edges: list[tuple[int, int, int]],
    prim_weight: int,
    kruskal_edges: list[tuple[int, int, int]],
    kruskal_weight: int,
    prim_deriv_w: int,
    kruskal_deriv_w: int,
) -> dict[str, bool]:
    """Executa testes internos de sanidade cruzando as saídas entre algoritmos."""
    checks = {
        "bfs_lcc_visita_todos_vertices": sum(1 for d in bfs_lcc_dist if d < INF_INT) == n_lcc,
        "dfs_lcc_visita_todos_vertices": len(dfs_lcc_order) == n_lcc and len(set(dfs_lcc_order)) == n_lcc,
        "bfs_igual_dijkstra_na_lcc": bfs_lcc_dist == dijk_lcc_dist,
        "euleriano_correto": euler_res["classificacao"] == "Não Euleriano" and euler_res["num_vertices_grau_impar"] > 2,
        "bellman_ford_sem_ciclo_negativo": not bf_neg_cycle,
        "sub400_bfs_igual_bellman_ford": bfs_sub_dist == bf_sub_dist,
        "sub400_bellman_ford_canonico_igual_early_stop": bf_sub_dist == bf_early_dist,
        "sub400_bellman_ford_igual_floyd_warshall": bf_sub_dist == fw_sub_matrix[source_sub],
        "floyd_warshall_simetrica_diagonal_nula": (
            all(fw_sub_matrix[i][i] == 0 for i in range(n_sub))
            and all(
                fw_sub_matrix[i][j] == fw_sub_matrix[j][i] and fw_sub_matrix[i][j] < INF_FW
                for i in range(n_sub)
                for j in range(i + 1, n_sub)
            )
        ),
        "prim_e_kruskal_unitarios_iguais": (
            len(prim_edges) == n_lcc - 1
            and len(kruskal_edges) == n_lcc - 1
            and prim_weight == n_lcc - 1
            and kruskal_weight == n_lcc - 1
        ),
        "prim_e_kruskal_pesos_derivados_iguais": prim_deriv_w == kruskal_deriv_w and prim_deriv_w > 0,
    }

    failed = [key for key, ok in checks.items() if not ok]
    if failed:
        raise RuntimeError(f"Falha nos testes internos de sanidade: {failed}")
    return checks


def plot_benchmark_times(
    benchmarks: list[dict[str, Any]],
    n_lcc: int,
    e_lcc: int,
    n_sub: int,
    e_sub: int,
    figures_dir: Path,
) -> dict[str, str]:
    """Gera gráfico comparativo de tempos médios (escala log) com barras de erro IC 95%."""
    configure_webmedia_style()

    ordered = sorted(benchmarks, key=lambda b: b["media_ms"])
    y_pos = np.arange(len(ordered))
    means = np.array([b["media_ms"] for b in ordered], dtype=np.float64)
    margins = np.array([b["margem_erro_ms"] for b in ordered], dtype=np.float64)
    ic_lows = np.array([b["ic_low_ms"] for b in ordered], dtype=np.float64)
    ic_highs = np.array([b["ic_high_ms"] for b in ordered], dtype=np.float64)

    err_left = np.minimum(margins, means * 0.90)
    err_right = margins

    colors = ["#1f77b4" if b["subgrafo_usado"] == "LCC" else "#e67e22" for b in ordered]
    y_labels = [f"{b['algoritmo']} ({b['complexidade_teorica']})" for b in ordered]

    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    ax.barh(y_pos, means, height=0.62, color=colors, alpha=0.88, edgecolor="#1f2937", linewidth=0.6)
    ax.errorbar(
        means, y_pos, xerr=[err_left, err_right], fmt="none",
        ecolor="#111827", elinewidth=1.4, capsize=3.5, zorder=5,
    )

    ax.set_xscale("log")
    min_x = max(float(np.min(np.maximum(ic_lows, means * 0.5))), 0.1) * 0.55
    max_x = float(np.max(ic_highs)) * 65.0
    ax.set_xlim(min_x, max_x)

    for idx, b in enumerate(ordered):
        dist_tag = "Z" if "Normal" in b["distribuicao_ic"] else "t"
        x_text = max(b["ic_high_ms"], b["media_ms"]) * 1.18
        label_text = f"{b['media_ms']:.2f} ± {b['margem_erro_ms']:.2f} ms (n={b['n']}, {dist_tag})"
        ax.text(x_text, y_pos[idx], label_text, va="center", ha="left", fontsize=8.8, color="#111827")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=9.5)
    ax.set_xlabel("Tempo médio de execução (ms) — escala logarítmica (com IC 95%)")
    ax.set_title(
        "Comparação de Tempo de Execução dos Algoritmos da Parte II (ca-GrQc)\n"
        "Média e Intervalo de Confiança de 95% (Python puro, listas de adjacência)",
        pad=10,
    )
    ax.grid(True, axis="x", which="both", alpha=0.25, linestyle="--")
    ax.grid(False, axis="y")

    v_lcc_str = f"{n_lcc:,}".replace(",", ".")
    e_lcc_str = f"{e_lcc:,}".replace(",", ".")
    legend_handles = [
        Patch(
            facecolor="#1f77b4", edgecolor="#1f2937", alpha=0.88,
            label=f"LCC completa (|V| = {v_lcc_str}, |E| = {e_lcc_str})",
        ),
        Patch(
            facecolor="#e67e22", edgecolor="#1f2937", alpha=0.88,
            label=f"Subgrafo BFS-400 (|V| = {n_sub}, |E| = {e_sub})",
        ),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, framealpha=0.95, fontsize=9.0)

    fig.tight_layout()
    saved = save_figure(fig, "part2_times", figures_dir)
    return {
        "png": saved["png"].relative_to(PROJECT_ROOT).as_posix(),
        "pdf": saved["pdf"].relative_to(PROJECT_ROOT).as_posix(),
    }


def build_status_table(benchmarks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Constrói tabela de status documentando todos os algoritmos da Parte II."""
    table: list[dict[str, Any]] = []
    for b in benchmarks:
        table.append(
            {
                "algoritmo": b["algoritmo"],
                "subgrafo": f"{b['subgrafo_usado']} (|V|={b['num_vertices']}, |E|={b['num_arestas']})",
                "complexidade_teorica": b["complexidade_teorica"],
                "n_execucoes": b["n"],
                "distribuicao_ic": b["distribuicao_ic"],
                "media_ms": round(b["media_ms"], 4),
                "ic_95_ms": [round(b["ic_low_ms"], 4), round(b["ic_high_ms"], 4)],
                "computado": True,
                "status": "Computado",
                "justificativa": b["justificativa_aplicabilidade"],
            }
        )
    return table


def main() -> None:
    """Executa os algoritmos da Parte II, benchmarks estatísticos, validações e gráficos."""
    set_seed(SEED)
    t_start_all = time.perf_counter()

    print("[1/4] Carregando grafos (LCC e sub400) em estruturas puras de Python...")
    mappings = json.loads(MAPPINGS_PATH.read_text(encoding="utf-8"))
    n_lcc, edges_lcc, adj_lcc = load_graph_pure_python(LCC_CSV_PATH)
    n_sub, edges_sub, adj_sub = load_graph_pure_python(SUB400_CSV_PATH)
    e_lcc = len(edges_lcc)
    e_sub = len(edges_sub)

    # Origem fixa na LCC: vértice de maior grau; origem no sub400: semente BFS do pré-processamento.
    source_lcc = max(range(n_lcc), key=lambda v: (len(adj_lcc[v]), -v))
    source_sub400 = int(mappings["sub400_vertice_inicial_novo_id"])
    source_lcc_orig = int(mappings["lcc_novo_para_original"][str(source_lcc)])
    source_sub_orig = int(mappings["sub400_vertice_inicial_id_original"])

    directed_edges_sub: list[tuple[int, int]] = []
    for u, v in edges_sub:
        directed_edges_sub.append((u, v))
        directed_edges_sub.append((v, u))

    # Estruturas com peso unitário w=1 (embaralhadas com seed=42 no Kruskal para exercitar O(|E| log |E|)).
    adj_lcc_unit: list[list[tuple[int, int]]] = [
        [(v, 1) for v in adj_lcc[u]] for u in range(n_lcc)
    ]
    rng = random.Random(SEED)
    weighted_edges_unit = [(1, u, v) for u, v in edges_lcc]
    rng.shuffle(weighted_edges_unit)

    # Estruturas complementares com pesos topológicos derivados w(u, v) = deg(u) + deg(v).
    adj_lcc_degw: list[list[tuple[int, int]]] = [
        [(v, len(adj_lcc[u]) + len(adj_lcc[v])) for v in adj_lcc[u]]
        for u in range(n_lcc)
    ]
    weighted_edges_degw = [(len(adj_lcc[u]) + len(adj_lcc[v]), u, v) for u, v in edges_lcc]

    print(
        f"  -> LCC: |V|={n_lcc}, |E|={e_lcc} (source={source_lcc}, orig={source_lcc_orig}) | "
        f"sub400: |V|={n_sub}, |E|={e_sub} (source={source_sub400}, orig={source_sub_orig})"
    )

    print("\n[2/4] Executando benchmarks estatísticos (warm-up + n=30 Z ou n=10 t-Student)...")
    benchmarks: list[dict[str, Any]] = []

    b_bfs, bfs_lcc_out = run_benchmark(
        name="BFS",
        fn=lambda: bfs(adj_lcc, source_lcc),
        graph_label="LCC",
        num_v=n_lcc,
        num_e=e_lcc,
        theoretical_complexity="O(|V| + |E|)",
        theoretical_ops=n_lcc + e_lcc,
        applicability_note=(
            f"Executado na LCC completa a partir do autor de maior grau (ID {source_lcc}, "
            f"orig. {source_lcc_orig}); ótimo em O(|V|+|E|) para grafos não ponderados (w = 1)."
        ),
    )
    benchmarks.append(b_bfs)

    b_dfs, dfs_lcc_out = run_benchmark(
        name="DFS",
        fn=lambda: dfs(adj_lcc, source_lcc),
        graph_label="LCC",
        num_v=n_lcc,
        num_e=e_lcc,
        theoretical_complexity="O(|V| + |E|)",
        theoretical_ops=n_lcc + e_lcc,
        applicability_note=(
            f"Executado de forma iterativa na LCC completa a partir do vértice {source_lcc}, "
            "evitando estouro de pilha de recursão."
        ),
    )
    benchmarks.append(b_dfs)

    b_euler, euler_out = run_benchmark(
        name="Eulerianidade",
        fn=lambda: check_eulerian(adj_lcc),
        graph_label="LCC",
        num_v=n_lcc,
        num_e=e_lcc,
        theoretical_complexity="O(|V| + |E|)",
        theoretical_ops=n_lcc + e_lcc,
        applicability_note=(
            "Verifica conexidade via BFS e paridade de graus na LCC completa."
        ),
    )
    benchmarks.append(b_euler)

    b_dijk, dijk_lcc_out = run_benchmark(
        name="Dijkstra",
        fn=lambda: dijkstra_unit_weight(adj_lcc, source_lcc),
        graph_label="LCC",
        num_v=n_lcc,
        num_e=e_lcc,
        theoretical_complexity="O((|V| + |E|) log |V|)",
        theoretical_ops=int((n_lcc + e_lcc) * math.log2(n_lcc)),
        applicability_note=(
            f"Aplicado à LCC completa a partir do vértice {source_lcc} com pesos unitários w = 1 > 0 "
            "(grafo de coautoria não ponderado)."
        ),
    )
    benchmarks.append(b_dijk)

    b_bf, bf_sub_out = run_benchmark(
        name="Bellman-Ford",
        fn=lambda: bellman_ford(n_sub, directed_edges_sub, source_sub400, early_stop=False),
        graph_label="sub400",
        num_v=n_sub,
        num_e=e_sub,
        theoretical_complexity="O(|V| · |E|)",
        theoretical_ops=n_sub * len(directed_edges_sub),
        applicability_note=(
            f"Como ca-GrQc possui peso unitário positivo (w = 1) e não tem pesos negativos, "
            f"Bellman-Ford tem caráter comparativo e foi executado no sub400 (origem {source_sub400}) "
            f"sem early-stop ({n_sub - 1} iterações) para refletir O(|V|·|E|), evitando ~"
            f"{n_lcc * 2 * e_lcc:,} relaxamentos por rodada na LCC."
        ),
    )
    benchmarks.append(b_bf)

    b_bf_early, bf_early_out = run_benchmark(
        name="Bellman-Ford (early-stop, nota)",
        fn=lambda: bellman_ford(n_sub, directed_edges_sub, source_sub400, early_stop=True),
        graph_label="sub400",
        num_v=n_sub,
        num_e=e_sub,
        theoretical_complexity="O(diam(sub) · |E|) prático",
        theoretical_ops=n_sub * len(directed_edges_sub),
        applicability_note=(
            "Medição complementar com parada antecipada para contrastar o pior caso "
            "com a convergência prática em subgrafo de pequeno diâmetro."
        ),
    )
    bf_early_iters = bf_early_out[3]
    b_bf_early["iteracoes_executadas"] = bf_early_iters
    b_bf_early["operacoes_teoricas_estimadas"] = bf_early_iters * len(directed_edges_sub)
    b_bf_early["ms_por_1e6_ops_teoricas"] = (
        (b_bf_early["media_ms"] / b_bf_early["operacoes_teoricas_estimadas"]) * 1_000_000.0
    )

    b_fw, fw_sub_out = run_benchmark(
        name="Floyd-Warshall",
        fn=lambda: floyd_warshall(n_sub, edges_sub),
        graph_label="sub400",
        num_v=n_sub,
        num_e=e_sub,
        theoretical_complexity="O(|V|³)",
        theoretical_ops=n_sub**3,
        applicability_note=(
            f"Restrito ao subgrafo conexo reduzido sub400 ({n_sub} vértices) e fixado em n=10 rodadas "
            f"(t-Student, gl=9) pelo custo cúbico O(|V|³) e matriz densa O(|V|²), pois na LCC exigiria "
            f"~{n_lcc**3:.2e} iterações e ~{n_lcc**2 / 1e6:.1f}M entradas."
        ),
        force_n=10,
    )
    benchmarks.append(b_fw)

    b_tarjan, tarjan_out = run_benchmark(
        name="Tarjan (Pontes/Artic.)",
        fn=lambda: tarjan_bridges_and_articulations(adj_lcc),
        graph_label="LCC",
        num_v=n_lcc,
        num_e=e_lcc,
        theoretical_complexity="O(|V| + |E|)",
        theoretical_ops=n_lcc + e_lcc,
        applicability_note=(
            "Modelado para pontes e pontos de articulação no grafo não direcionado (LCC): no dígrafo "
            "simétrico equivalente toda a LCC formaria 1 única SCC trivial; a versão iterativa identifica "
            "exatamente os gargalos de conectividade (componentes biconexas)."
        ),
    )
    benchmarks.append(b_tarjan)

    b_prim, prim_out = run_benchmark(
        name="Prim (AGM)",
        fn=lambda: prim_mst_weighted(adj_lcc_unit, source_lcc),
        graph_label="LCC",
        num_v=n_lcc,
        num_e=e_lcc,
        theoretical_complexity="O((|V| + |E|) log |V|)",
        theoretical_ops=int((n_lcc + e_lcc) * math.log2(n_lcc)),
        applicability_note=(
            f"Executado na LCC completa a partir de {source_lcc} adotando peso unitário w = 1 "
            "(rede sem pesos nativos; validado complementarmente com pesos derivados w = deg(u)+deg(v))."
        ),
    )
    benchmarks.append(b_prim)

    b_kruskal, kruskal_out = run_benchmark(
        name="Kruskal (AGM)",
        fn=lambda: kruskal_mst_weighted(n_lcc, weighted_edges_unit),
        graph_label="LCC",
        num_v=n_lcc,
        num_e=e_lcc,
        theoretical_complexity="O(|E| log |E|)",
        theoretical_ops=int(e_lcc * math.log2(e_lcc)),
        applicability_note=(
            "Executado na LCC completa com lista de arestas embaralhada (seed=42) para exercitar "
            "a ordenação O(|E| log |E|) sem atalho do Timsort, com Union-Find e peso unitário w = 1."
        ),
    )
    benchmarks.append(b_kruskal)

    print("\n[3/4] Executando testes de sanidade e validação complementar de AGM...")
    bfs_sub_dist, _, _ = bfs(adj_sub, source_sub400)
    bfs_lcc_dist, _, bfs_lcc_visited = bfs_lcc_out
    dfs_lcc_order, _ = dfs_lcc_out
    dijk_lcc_dist, _ = dijk_lcc_out
    bf_sub_dist, _, bf_neg_cycle, bf_canon_iters = bf_sub_out
    bf_early_dist, _, _, _ = bf_early_out
    bridges, articulations = tarjan_out
    prim_edges, prim_weight = prim_out
    kruskal_edges, kruskal_weight = kruskal_out

    prim_deriv_edges, prim_deriv_weight = prim_mst_weighted(adj_lcc_degw, source_lcc)
    kruskal_deriv_edges, kruskal_deriv_weight = kruskal_mst_weighted(n_lcc, weighted_edges_degw)

    sanity_checks = verify_algorithm_outputs(
        n_lcc=n_lcc,
        n_sub=n_sub,
        source_sub=source_sub400,
        bfs_lcc_dist=bfs_lcc_dist,
        dfs_lcc_order=dfs_lcc_order,
        euler_res=euler_out,
        dijk_lcc_dist=dijk_lcc_dist,
        bfs_sub_dist=bfs_sub_dist,
        bf_sub_dist=bf_sub_dist,
        bf_early_dist=bf_early_dist,
        bf_neg_cycle=bf_neg_cycle,
        fw_sub_matrix=fw_sub_out,
        prim_edges=prim_edges,
        prim_weight=prim_weight,
        kruskal_edges=kruskal_edges,
        kruskal_weight=kruskal_weight,
        prim_deriv_w=prim_deriv_weight,
        kruskal_deriv_w=kruskal_deriv_weight,
    )
    print(
        f"  -> 11/11 testes de sanidade aprovados! (AGM w=deg(u)+deg(v): "
        f"Prim={prim_deriv_weight}, Kruskal={kruskal_deriv_weight})"
    )

    sub_fw_dists = [
        fw_sub_out[i][j] for i in range(n_sub) for j in range(i + 1, n_sub)
    ]
    lcc_reachable_dists = [d for d in bfs_lcc_dist if 0 < d < INF_INT]

    resultados_algoritmos = {
        "bfs_lcc": {
            "origem": source_lcc,
            "origem_original_id": source_lcc_orig,
            "vertices_alcancados": bfs_lcc_visited,
            "distancia_maxima_da_origem": max(lcc_reachable_dists),
            "distancia_media_da_origem": float(np.mean(lcc_reachable_dists)),
        },
        "dfs_lcc": {
            "origem": source_lcc,
            "origem_original_id": source_lcc_orig,
            "vertices_visitados": len(dfs_lcc_order),
            "primeiros_10_visitados": dfs_lcc_order[:10],
        },
        "eulerianidade_lcc": euler_out,
        "dijkstra_lcc": {
            "origem": source_lcc,
            "origem_original_id": source_lcc_orig,
            "peso_aresta": 1,
            "identico_ao_bfs_lcc": bfs_lcc_dist == dijk_lcc_dist,
            "distancia_maxima_da_origem": max(d for d in dijk_lcc_dist if d < INF_INT),
        },
        "bellman_ford_sub400": {
            "origem": source_sub400,
            "origem_original_id": source_sub_orig,
            "peso_aresta": 1,
            "ciclo_negativo_detectado": bf_neg_cycle,
            "iteracoes_canonico": bf_canon_iters,
            "distancia_maxima_da_origem": max(d for d in bf_sub_dist if d < INF_INT),
            "nota_early_stop": {
                "iteracoes_ate_convergencia": bf_early_iters,
                "n": b_bf_early["n"],
                "distribuicao_ic": b_bf_early["distribuicao_ic"],
                "media_ms": b_bf_early["media_ms"],
                "desvio_padrao_ms": b_bf_early["desvio_padrao_ms"],
                "margem_erro_ms": b_bf_early["margem_erro_ms"],
                "ic_95": b_bf_early["ic_95"],
                "fator_aceleracao_vs_canonico": b_bf["media_ms"] / b_bf_early["media_ms"],
            },
        },
        "floyd_warshall_sub400": {
            "num_vertices": n_sub,
            "pares_distintos_calculados": len(sub_fw_dists),
            "diametro_sub400": max(sub_fw_dists),
            "comprimento_medio_caminhos_sub400": float(np.mean(sub_fw_dists)),
            "identico_linha_origem_bellman_ford": bf_sub_dist == fw_sub_out[source_sub400],
        },
        "tarjan_lcc": {
            "modelagem": "Grafo não direcionado (pontes e pontos de articulação / biconectividade)",
            "num_pontes": len(bridges),
            "percentual_arestas_pontes": float(100.0 * len(bridges) / e_lcc),
            "num_pontos_articulacao": len(articulations),
            "percentual_vertices_articulacao": float(100.0 * len(articulations) / n_lcc),
            "amostra_pontes": [list(edge) for edge in bridges[:10]],
            "amostra_articulacoes": articulations[:10],
        },
        "agm_prim_lcc": {
            "origem": source_lcc,
            "criterio_peso": "w = 1 (grafo não ponderado)",
            "num_arestas_agm": len(prim_edges),
            "peso_total": prim_weight,
        },
        "agm_kruskal_lcc": {
            "criterio_peso": "w = 1 (grafo não ponderado)",
            "num_arestas_agm": len(kruskal_edges),
            "peso_total": kruskal_weight,
        },
        "validacao_agm_pesos_derivados": {
            "definicao_peso": "w(u, v) = deg_LCC(u) + deg_LCC(v)",
            "num_arestas_prim": len(prim_deriv_edges),
            "peso_total_prim": prim_deriv_weight,
            "num_arestas_kruskal": len(kruskal_deriv_edges),
            "peso_total_kruskal": kruskal_deriv_weight,
            "pesos_totais_iguais": prim_deriv_weight == kruskal_deriv_weight,
        },
    }

    print("\n[4/4] Gerando gráfico comparativo e salvando JSON de benchmarks...")
    fig_paths = plot_benchmark_times(benchmarks, n_lcc, e_lcc, n_sub, e_sub, FIGURES_DIR)

    payload = {
        "metadata": {
            "seed": SEED,
            "codigo_matricula_grafo": "G43",
            "dataset": "ca-GrQc (LCC e sub400)",
            "origem_lcc": source_lcc,
            "origem_lcc_original_id": source_lcc_orig,
            "origem_sub400": source_sub400,
            "origem_sub400_original_id": source_sub_orig,
            "cronometro": "time.perf_counter()",
            "warmup_por_algoritmo": 1,
            "criterio_n_e_ic": (
                "n = 30 com Normal (Z = 1.96) para algoritmos na LCC e Bellman-Ford no sub400; "
                "n = 10 com t-Student (scipy.stats.t.ppf(0.975, df=9)) fixado para Floyd-Warshall "
                "devido ao custo cúbico O(|V|³)."
            ),
            "grafos": {
                "LCC": {"arquivo": LCC_CSV_PATH.relative_to(PROJECT_ROOT).as_posix(), "num_vertices": n_lcc, "num_arestas": e_lcc},
                "sub400": {"arquivo": SUB400_CSV_PATH.relative_to(PROJECT_ROOT).as_posix(), "num_vertices": n_sub, "num_arestas": e_sub},
            },
            "tempo_total_script_segundos": time.perf_counter() - t_start_all,
        },
        "resultados_algoritmos": resultados_algoritmos,
        "testes_sanidade": sanity_checks,
        "benchmarks": benchmarks,
        "figuras_geradas": fig_paths,
        "tabela_status": build_status_table(benchmarks),
    }

    METRICS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_OUTPUT_PATH.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    del fw_sub_out, adj_lcc, edges_lcc, adj_lcc_unit, weighted_edges_unit, adj_lcc_degw, weighted_edges_degw
    gc.collect()

    print(f"  -> Métricas salvas em: {METRICS_OUTPUT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"  -> Figuras salvas em: {fig_paths['pdf']} e {fig_paths['png']}")


if __name__ == "__main__":
    main()
