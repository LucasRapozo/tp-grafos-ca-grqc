"""Parte I — Análise estrutural do grafo ca-GrQc (G_full e LCC) via python-igraph.

Calcula todas as métricas obrigatórias da Parte I sobre ``G_full`` (5.242 vértices,
14.484 arestas) e sobre a Maior Componente Conexa ``data/processed/graph_lcc.csv``
(4.158 vértices, 13.422 arestas), registra metadados do k-core máximo (43-core, K_44),
salva tudo em ``results/metrics/part1_structural.json`` (incluindo tabela de status)
e gera as visualizações ``results/figures/part1_degree_dist.{png,pdf}`` e
``results/figures/graph_viz.{png,pdf}``.
"""

from __future__ import annotations

import csv
import gc
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import igraph as ig
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from plot_utils import configure_webmedia_style, save_figure

SEED = 42
PROJECT_ROOT = SRC_DIR.parent
RAW_TXT_PATH = PROJECT_ROOT / "data" / "raw" / "CA-GrQc.txt"
FULL_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "graph_full.csv"
LCC_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "graph_lcc.csv"
MAPPINGS_PATH = PROJECT_ROOT / "data" / "processed" / "node_mappings.json"
PREPROCESS_METRICS_PATH = PROJECT_ROOT / "results" / "metrics" / "preprocess.json"
PART1_METRICS_PATH = PROJECT_ROOT / "results" / "metrics" / "part1_structural.json"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def set_seed(seed: int = SEED) -> None:
    """Fixa sementes aleatórias em Python e NumPy para reprodutibilidade."""
    random.seed(seed)
    np.random.seed(seed)


def load_snap_raw_undirected(raw_path: Path) -> tuple[ig.Graph, dict[str, Any]]:
    """Lê CA-GrQc.txt diretamente, simplifica e retorna G_full com metadados de limpeza."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Arquivo bruto não encontrado: {raw_path}")

    nodes: set[int] = set()
    simple_edges: set[tuple[int, int]] = set()
    num_arestas_brutas = 0
    num_auto_loops = 0
    num_duplicadas = 0

    with raw_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            u, v = int(parts[0]), int(parts[1])
            num_arestas_brutas += 1
            nodes.add(u)
            nodes.add(v)
            if u == v:
                num_auto_loops += 1
                continue
            edge = (u, v) if u < v else (v, u)
            if edge in simple_edges:
                num_duplicadas += 1
            else:
                simple_edges.add(edge)

    sorted_nodes = sorted(nodes)
    orig_to_idx = {orig: idx for idx, orig in enumerate(sorted_nodes)}
    mapped_edges = sorted((orig_to_idx[u], orig_to_idx[v]) for u, v in simple_edges)
    graph = ig.Graph(n=len(sorted_nodes), edges=mapped_edges, directed=False)
    meta = {
        "arquivo": raw_path.relative_to(PROJECT_ROOT).as_posix(),
        "num_vertices": graph.vcount(),
        "num_arestas_brutas": num_arestas_brutas,
        "num_auto_loops_removidos": num_auto_loops,
        "num_arestas_duplicadas_removidas": num_duplicadas,
        "num_arestas_simples": graph.ecount(),
    }
    return graph, meta


def load_processed_csv(
    csv_path: Path,
    expected_num_vertices: int | None = None,
) -> ig.Graph:
    """Carrega grafo processado (``graph_full.csv`` ou ``graph_lcc.csv``) no igraph."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Arquivo CSV não encontrado: {csv_path}")

    edges: list[tuple[int, int]] = []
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
            u, v = int(row[0].strip()), int(row[1].strip())
            edges.append((u, v))
            nodes_present.add(u)
            nodes_present.add(v)

    if not nodes_present:
        raise ValueError(f"Grafo vazio em {csv_path}")

    n_vertices = expected_num_vertices if expected_num_vertices is not None else len(nodes_present)
    if expected_num_vertices is None:
        min_id, max_id = min(nodes_present), max(nodes_present)
        if min_id != 0 or max_id != n_vertices - 1:
            raise ValueError(
                f"Os vértices de {csv_path.name} não são contíguos 0..N-1 "
                f"(min={min_id}, max={max_id}, total={n_vertices})."
            )

    graph = ig.Graph(n=n_vertices, edges=edges, directed=False)
    if any(graph.is_loop()) or any(graph.is_multiple()):
        raise ValueError(f"Auto-loops ou arestas múltiplas detectados em {csv_path.name}")
    return graph


def compute_degree_metrics(g: ig.Graph) -> tuple[dict[str, Any], float]:
    """Calcula estatísticas e distribuição completa de graus sobre um grafo."""
    t0 = time.perf_counter()
    degrees = g.degree()
    deg_arr = np.asarray(degrees, dtype=np.int64)
    counts = Counter(degrees)
    distribuicao = {str(k): int(counts[k]) for k in sorted(counts)}

    num_deg_0 = int(np.sum(deg_arr == 0))
    num_deg_1 = int(np.sum(deg_arr == 1))
    non_zero = deg_arr[deg_arr > 0]
    metrics = {
        "minimo": int(np.min(deg_arr)),
        "minimo_nao_isolados": int(np.min(non_zero)) if len(non_zero) > 0 else 0,
        "maximo": int(np.max(deg_arr)),
        "medio": float(np.mean(deg_arr)),
        "mediana": float(np.median(deg_arr)),
        "desvio_padrao": float(np.std(deg_arr, ddof=0)),
        "num_vertices_isolados": num_deg_0,
        "num_vertices_grau_1": num_deg_1,
        "percentual_vertices_grau_1": float(100.0 * num_deg_1 / g.vcount()),
        "num_graus_distintos": len(distribuicao),
        "percentis": {
            "p25": float(np.percentile(deg_arr, 25)),
            "p50": float(np.percentile(deg_arr, 50)),
            "p75": float(np.percentile(deg_arr, 75)),
            "p90": float(np.percentile(deg_arr, 90)),
            "p95": float(np.percentile(deg_arr, 95)),
            "p99": float(np.percentile(deg_arr, 99)),
        },
        "distribuicao": distribuicao,
    }
    elapsed = time.perf_counter() - t0
    return metrics, elapsed


def compute_component_metrics(
    full_graph: ig.Graph,
    lcc_graph: ig.Graph,
    raw_meta: dict[str, Any],
    preprocess_path: Path,
) -> tuple[dict[str, Any], float]:
    """Calcula e compara componentes conexas no grafo completo e na LCC."""
    t0 = time.perf_counter()
    full_sizes = sorted(
        (len(comp) for comp in full_graph.connected_components()),
        reverse=True,
    )
    lcc_sizes = sorted(
        (len(comp) for comp in lcc_graph.connected_components()),
        reverse=True,
    )
    size_dist = {
        str(sz): int(cnt) for sz, cnt in sorted(Counter(full_sizes).items())
    }

    consistente = True
    if preprocess_path.exists():
        prep = json.loads(preprocess_path.read_text(encoding="utf-8"))
        orig_prep = prep["grafo_original_tratado"]
        lcc_prep = prep["grafo_lcc"]
        consistente = (
            orig_prep["num_vertices"] == full_graph.vcount()
            and orig_prep["num_arestas_simples"] == full_graph.ecount()
            and orig_prep["num_componentes_conexas"] == len(full_sizes)
            and lcc_prep["num_vertices"] == lcc_graph.vcount()
            and lcc_prep["num_arestas"] == lcc_graph.ecount()
            and lcc_prep["num_componentes_conexas"] == len(lcc_sizes)
        )

    metrics = {
        "grafo_completo": {
            "fonte": raw_meta["arquivo"],
            "num_vertices": full_graph.vcount(),
            "num_arestas_brutas": raw_meta["num_arestas_brutas"],
            "num_auto_loops_removidos": raw_meta["num_auto_loops_removidos"],
            "num_arestas_duplicadas_removidas": raw_meta["num_arestas_duplicadas_removidas"],
            "num_arestas_simples": full_graph.ecount(),
            "num_componentes": len(full_sizes),
            "maior_componente_vertices": full_sizes[0] if full_sizes else 0,
            "percentual_vertices_na_lcc": float(100.0 * full_sizes[0] / full_graph.vcount()),
            "tamanhos_componentes_top10": full_sizes[:10],
            "tamanhos_componentes_todos": full_sizes,
            "distribuicao_tamanhos": size_dist,
        },
        "depois_lcc": {
            "fonte": LCC_CSV_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "num_vertices": lcc_graph.vcount(),
            "num_arestas": lcc_graph.ecount(),
            "num_componentes": len(lcc_sizes),
            "tamanhos_componentes": lcc_sizes,
            "percentual_vertices_mantidos": float(100.0 * lcc_graph.vcount() / full_graph.vcount()),
            "percentual_arestas_simples_mantidas": float(100.0 * lcc_graph.ecount() / full_graph.ecount()),
        },
        "consistente_com_preprocess_json": consistente,
    }
    elapsed = time.perf_counter() - t0
    return metrics, elapsed


def compute_distance_metrics(lcc_graph: ig.Graph) -> tuple[dict[str, Any], dict[str, float]]:
    """Calcula diâmetro, raio, comprimento médio dos caminhos e excentricidades na LCC."""
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    diametro = int(lcc_graph.diameter(directed=False))
    timings["diametro"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    raio = int(lcc_graph.radius(mode="all"))
    timings["raio"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    comprimento_medio = float(lcc_graph.average_path_length(directed=False))
    timings["comprimento_medio_caminhos"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    ecc = [int(val) for val in lcc_graph.eccentricity(mode="all")]
    timings["excentricidades"] = time.perf_counter() - t0

    if max(ecc) != diametro or min(ecc) != raio:
        raise RuntimeError(
            f"Inconsistência em excentricidades: min={min(ecc)} vs raio={raio}, "
            f"max={max(ecc)} vs diametro={diametro}"
        )

    metrics = {
        "escopo": "Maior Componente Conexa (LCC)",
        "diametro": diametro,
        "raio": raio,
        "comprimento_medio_caminhos": comprimento_medio,
        "excentricidade_media": float(np.mean(ecc)),
        "num_vertices_centro": sum(1 for e in ecc if e == raio),
        "num_vertices_periferia": sum(1 for e in ecc if e == diametro),
    }
    return metrics, timings


def compute_clustering_metrics(g: ig.Graph) -> tuple[dict[str, Any], float]:
    """Calcula clusterização local média (zero e nan), transitividade global e triângulos."""
    t0 = time.perf_counter()
    c_avg_zero = float(g.transitivity_avglocal_undirected(mode="zero"))
    c_avg_nan = float(g.transitivity_avglocal_undirected(mode="nan"))
    c_global = float(g.transitivity_undirected())
    triangles = g.list_triangles()
    num_triangulos = len(triangles)
    del triangles
    elapsed = time.perf_counter() - t0

    metrics = {
        "coeficiente_clusterizacao_medio": c_avg_zero,
        "convencao_principal": "mode='zero' (vértices de grau < 2 recebem C_i = 0, padrão Watts-Strogatz/NetworkX)",
        "coeficiente_clusterizacao_medio_sem_grau_1": c_avg_nan,
        "transitividade_global": c_global,
        "numero_triangulos": num_triangulos,
    }
    return metrics, elapsed


def compute_k_core_structure(
    lcc_graph: ig.Graph,
    num_triangulos_lcc: int,
) -> tuple[dict[str, Any], list[int], float]:
    """Calcula decomposição em k-cores na LCC e extrai metadados do k-core máximo."""
    t0 = time.perf_counter()
    coreness = [int(k) for k in lcc_graph.coreness()]
    k_max = max(coreness)
    kmax_nodes = [idx for idx, c in enumerate(coreness) if c == k_max]
    sub_kmax = lcc_graph.induced_subgraph(kmax_nodes)
    kmax_triangles = sub_kmax.list_triangles()
    n_kmax_triangles = len(kmax_triangles)
    del kmax_triangles
    kmax_comps = len(sub_kmax.connected_components())

    degrees_lcc = lcc_graph.degree()
    core_counts = Counter(coreness)
    distribuicao_coreness_top10 = {
        str(k): int(core_counts[k])
        for k in sorted(core_counts.keys(), reverse=True)[:10]
    }
    is_complete_clique = (
        sub_kmax.ecount() == (sub_kmax.vcount() * (sub_kmax.vcount() - 1)) // 2
    )

    # Analisa também os núcleos subsequentes relevantes (ex.: 34-core) para discussão de coautoria.
    second_tier_k = sorted(core_counts.keys(), reverse=True)[2]
    second_nodes = [idx for idx, c in enumerate(coreness) if c == second_tier_k]
    sub_second = lcc_graph.induced_subgraph(second_nodes)

    estrutura_k_core = {
        "k_maximo": k_max,
        "num_vertices": sub_kmax.vcount(),
        "num_arestas": sub_kmax.ecount(),
        "densidade": float(sub_kmax.density()),
        "e_clique_completa": is_complete_clique,
        "num_componentes_conexas": kmax_comps,
        "percentual_vertices_lcc": float(100.0 * sub_kmax.vcount() / lcc_graph.vcount()),
        "percentual_arestas_lcc": float(100.0 * sub_kmax.ecount() / lcc_graph.ecount()),
        "numero_triangulos_no_k_core_maximo": n_kmax_triangles,
        "percentual_triangulos_da_lcc": float(100.0 * n_kmax_triangles / num_triangulos_lcc),
        "grau_medio_interno": float((2.0 * sub_kmax.ecount()) / sub_kmax.vcount()),
        "grau_medio_na_lcc": float(np.mean([degrees_lcc[idx] for idx in kmax_nodes])),
        "nucleo_secundario_destaque": {
            "k": second_tier_k,
            "num_vertices": sub_second.vcount(),
            "num_arestas": sub_second.ecount(),
            "densidade": float(sub_second.density()),
        },
        "distribuicao_coreness_top10": distribuicao_coreness_top10,
        "observacao_estrutural": (
            f"O k-core máximo (k={k_max}) forma uma clique completa K_{sub_kmax.vcount()} "
            f"de {sub_kmax.vcount()} autores e {sub_kmax.ecount()} arestas "
            f"(densidade={sub_kmax.density():.4f}), típica de um único artigo de colaboração "
            f"massiva (mega-colaboração experimental/observacional em Física), reunindo sozinha "
            f"{100.0 * n_kmax_triangles / num_triangulos_lcc:.2f}% dos triângulos da LCC em "
            f"apenas {100.0 * sub_kmax.vcount() / lcc_graph.vcount():.2f}% dos vértices."
        ),
    }
    del sub_kmax, sub_second
    elapsed = time.perf_counter() - t0
    return estrutura_k_core, coreness, elapsed


def plot_degree_distribution(
    deg_lcc: dict[str, Any],
    deg_full: dict[str, Any],
    figures_dir: Path,
) -> dict[str, str]:
    """Gera gráficos da distribuição de graus da LCC (escala linear e log-log)."""
    configure_webmedia_style()

    dist = {int(k): int(freq) for k, freq in deg_lcc["distribuicao"].items()}
    ks = np.array(sorted(dist.keys()), dtype=np.int64)
    freqs = np.array([dist[int(k)] for k in ks], dtype=np.int64)
    total_v = int(np.sum(freqs))
    pk = freqs / total_v

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.1))

    ax1.bar(ks, freqs, width=0.85, color="#1f77b4", edgecolor="none", alpha=0.88)
    ax1.axvline(
        deg_lcc["mediana"],
        color="#2ca02c",
        linestyle=":",
        linewidth=1.8,
        label=f"Mediana = {deg_lcc['mediana']:.0f}",
    )
    ax1.axvline(
        deg_lcc["medio"],
        color="#d62728",
        linestyle="--",
        linewidth=1.8,
        label=f"Média = {deg_lcc['medio']:.2f}",
    )
    ax1.set_title("(a) Frequência de graus na LCC (escala linear)")
    ax1.set_xlabel("Grau k (número de coautores)")
    ax1.set_ylabel("Número de autores (vértices)")
    ax1.set_xlim(0, int(ks[-1]) + 3)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94)
    ax1.text(
        0.97,
        0.74,
        f"G_full: 1 isolado (k=0)\nMín. LCC = 1 | Máx. = {deg_lcc['maximo']}",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        color="#374151",
        bbox={"boxstyle": "round,pad=0.28", "fc": "#f8fafc", "ec": "#cbd5e1", "alpha": 0.94},
    )

    ax2.loglog(
        ks,
        pk,
        "o",
        markersize=4.4,
        color="#1f77b4",
        alpha=0.85,
        markeredgecolor="#0f3d5e",
        markeredgewidth=0.45,
        label="Dados empíricos P(k)",
    )
    k1_pk = dist[1] / total_v
    ax2.annotate(
        f"k = 1 ({dist[1]} autores)",
        xy=(1.0, k1_pk),
        xytext=(1.15, 0.024),
        ha="left",
        fontsize=8.4,
        bbox={"boxstyle": "round,pad=0.20", "fc": "white", "ec": "#cbd5e1", "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": "#374151", "lw": 0.9},
    )

    # Destaca picos das cliques de coautoria (ex.: k=34 e k=45).
    if 34 in dist:
        ax2.annotate(
            "Picos de cliques\n(ex.: k=34, k=45)",
            xy=(34.0, dist[34] / total_v),
            xytext=(7.8, 0.048),
            fontsize=8.3,
            color="#991b1b",
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#fca5a5", "alpha": 0.94},
            arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 0.95},
        )

    kmax = int(ks[-1])
    kmax_pk = dist[kmax] / total_v
    ax2.annotate(
        f"k_máx = {kmax} ({dist[kmax]} nó)",
        xy=(kmax, kmax_pk),
        xytext=(56.0, 0.0020),
        ha="center",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.20", "fc": "white", "ec": "#cbd5e1", "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": "#374151", "lw": 0.9},
    )
    ax2.set_ylim(1.4e-4, 0.36)
    ax2.set_title("(b) Distribuição empírica P(k) (log–log)")
    ax2.set_xlabel("Grau k (escala log)")
    ax2.set_ylabel("Probabilidade P(k) (escala log)")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94)

    v_lcc_str = f"{total_v:,}".replace(",", ".")
    v_full_str = f"{deg_full['num_vertices']:,}".replace(",", ".")
    fig.suptitle(
        f"Distribuição de Graus da Rede ca-GrQc (LCC: |V|={v_lcc_str}; G_full: |V|={v_full_str})",
        y=0.98,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])

    saved = save_figure(fig, "part1_degree_dist", figures_dir)
    return {
        "png": saved["png"].relative_to(PROJECT_ROOT).as_posix(),
        "pdf": saved["pdf"].relative_to(PROJECT_ROOT).as_posix(),
    }


def _build_nx_ego(
    g: ig.Graph,
    hub_id: int,
    seed: int,
    k_layout: float,
) -> tuple[nx.Graph, ig.Graph, dict[int, np.ndarray], list[tuple[int, int]], list[tuple[int, int]], int]:
    """Extrai ego-network de raio 1 e calcula layout reproducível."""
    ego_nodes = sorted(set(g.neighborhood(hub_id, order=1)))
    ego_ig = g.induced_subgraph(ego_nodes)
    local_to_lcc = {local_id: lcc_id for local_id, lcc_id in enumerate(ego_nodes)}

    nx_ego = nx.Graph()
    nx_ego.add_nodes_from(ego_nodes)
    nx_ego.add_edges_from(
        (local_to_lcc[edge.source], local_to_lcc[edge.target])
        for edge in ego_ig.es
    )
    ego_edges = [(u, v) for u, v in nx_ego.edges() if u == hub_id or v == hub_id]
    inter_edges = [(u, v) for u, v in nx_ego.edges() if u != hub_id and v != hub_id]
    n_louvain = len(ego_ig.community_multilevel())
    pos = nx.spring_layout(nx_ego, k=k_layout, iterations=300, seed=seed)
    return nx_ego, ego_ig, pos, ego_edges, inter_edges, n_louvain


def plot_representative_subgraph(
    g: ig.Graph,
    coreness: list[int],
    lcc_new_to_orig: dict[str, int],
    figures_dir: Path,
    seed: int = SEED,
) -> dict[str, Any]:
    """Plota ego-networks de raio 1 dos dois principais vértices (maior grau vs maior betweenness)."""
    degrees = g.degree()
    betweenness = g.betweenness(directed=False)

    hub_deg = max(range(g.vcount()), key=lambda idx: (degrees[idx], betweenness[idx], -idx))
    hub_betw = max(range(g.vcount()), key=lambda idx: (betweenness[idx], degrees[idx], -idx))

    nx_d, ig_d, pos_d, ego_ed_d, inter_ed_d, louv_d = _build_nx_ego(g, hub_deg, seed=seed, k_layout=0.68)
    nx_b, ig_b, pos_b, ego_ed_b, inter_ed_b, louv_b = _build_nx_ego(g, hub_betw, seed=seed, k_layout=0.52)

    configure_webmedia_style()
    vmin, vmax = min(coreness), max(coreness)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.4))

    panels = [
        {
            "ax": ax1,
            "nx_g": nx_d,
            "ig_g": ig_d,
            "pos": pos_d,
            "ego_edges": ego_ed_d,
            "inter_edges": inter_ed_d,
            "hub_id": hub_deg,
            "title": (
                f"(a) Maior grau: ID {hub_deg} (orig. {lcc_new_to_orig[str(hub_deg)]})\n"
                f"k={degrees[hub_deg]} | {coreness[hub_deg]}-core | {ig_d.ecount()} arestas (dens.={ig_d.density():.3f})"
            ),
            "inter_alpha": 0.11,
            "ego_alpha": 0.28,
        },
        {
            "ax": ax2,
            "nx_g": nx_b,
            "ig_g": ig_b,
            "pos": pos_b,
            "ego_edges": ego_ed_b,
            "inter_edges": inter_ed_b,
            "hub_id": hub_betw,
            "title": (
                f"(b) Maior betweenness: ID {hub_betw} (orig. {lcc_new_to_orig[str(hub_betw)]})\n"
                f"k={degrees[hub_betw]} | {coreness[hub_betw]}-core | {ig_b.ecount()} arestas (dens.={ig_b.density():.3f})"
            ),
            "inter_alpha": 0.65,
            "ego_alpha": 0.35,
        },
    ]

    nodes_collection = None
    for p in panels:
        ax = p["ax"]
        ax.grid(False)
        ax.set_axis_off()
        hub_id = p["hub_id"]
        nx_ego = p["nx_g"]
        pos = p["pos"]

        nx.draw_networkx_edges(
            nx_ego, pos, edgelist=p["ego_edges"],
            width=0.65, alpha=p["ego_alpha"], edge_color="#94a3b8", ax=ax,
        )
        nx.draw_networkx_edges(
            nx_ego, pos, edgelist=p["inter_edges"],
            width=0.70, alpha=p["inter_alpha"], edge_color="#334155", ax=ax,
        )

        nbs = [node for node in nx_ego.nodes() if node != hub_id]
        nb_sizes = [28.0 + 17.0 * math.sqrt(degrees[node]) for node in nbs]
        nb_cores = [coreness[node] for node in nbs]
        nodes_collection = nx.draw_networkx_nodes(
            nx_ego, pos, nodelist=nbs, node_size=nb_sizes, node_color=nb_cores,
            cmap="viridis", vmin=vmin, vmax=vmax, linewidths=0.55,
            edgecolors="#ffffff", alpha=0.95, ax=ax,
        )
        hub_coll = nx.draw_networkx_nodes(
            nx_ego, pos, nodelist=[hub_id], node_size=260, node_color="#d62728",
            linewidths=1.6, edgecolors="#111827", ax=ax,
        )
        hub_coll.set_zorder(6)

        xs = [c[0] for c in pos.values()]
        ys = [c[1] for c in pos.values()]
        x_span = max(xs) - min(xs)
        y_span = max(ys) - min(ys)
        ax.set_xlim(min(xs) - 0.14 * x_span, max(xs) + 0.14 * x_span)
        ax.set_ylim(min(ys) - 0.14 * y_span, max(ys) + 0.14 * y_span)
        ax.set_title(p["title"], fontsize=10.0, pad=6)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Autor central (ego)",
               markerfacecolor="#d62728", markeredgecolor="#111827", markeredgewidth=1.4, markersize=8.5),
        Line2D([0], [0], marker="o", color="w", label="Coautores (tamanho ∝ √k na LCC)",
               markerfacecolor="#21918c", markeredgecolor="#ffffff", markersize=7.5),
        Line2D([0], [0], color="#94a3b8", lw=1.2, alpha=0.7, label="Arestas incidentes ao ego"),
        Line2D([0], [0], color="#334155", lw=1.3, alpha=0.75, label="Arestas entre coautores"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.46, 0.01),
        frameon=True,
        framealpha=0.95,
        fontsize=8.6,
    )
    fig.subplots_adjust(left=0.02, right=0.88, top=0.83, bottom=0.10, wspace=0.08)
    cbar_ax = fig.add_axes([0.905, 0.16, 0.018, 0.64])
    cbar = fig.colorbar(nodes_collection, cax=cbar_ax)
    cbar.set_label("Camada k-core na LCC", fontsize=9.8)

    fig.suptitle(
        "Ego-Networks de Raio 1 na Rede ca-GrQc: Núcleo Denso (43-core) vs Ponte Global",
        y=0.96,
        fontweight="bold",
        fontsize=12.0,
    )

    saved = save_figure(fig, "graph_viz", figures_dir)
    sub_info = {
        "tipo": "ego_networks_comparativas_raio_1",
        "hub_maior_grau": {
            "lcc_id": hub_deg,
            "original_id": lcc_new_to_orig[str(hub_deg)],
            "grau_lcc": int(degrees[hub_deg]),
            "betweenness_lcc": float(betweenness[hub_deg]),
            "coreness_lcc": int(coreness[hub_deg]),
            "num_vertices_ego": ig_d.vcount(),
            "num_arestas_ego": ig_d.ecount(),
            "densidade_ego": float(ig_d.density()),
            "num_comunidades_louvain": louv_d,
        },
        "hub_maior_betweenness": {
            "lcc_id": hub_betw,
            "original_id": lcc_new_to_orig[str(hub_betw)],
            "grau_lcc": int(degrees[hub_betw]),
            "betweenness_lcc": float(betweenness[hub_betw]),
            "coreness_lcc": int(coreness[hub_betw]),
            "num_vertices_ego": ig_b.vcount(),
            "num_arestas_ego": ig_b.ecount(),
            "densidade_ego": float(ig_b.density()),
            "num_comunidades_louvain": louv_b,
        },
        "layout": f"nx.spring_layout(iterations=300, seed={seed})",
        "figuras": {
            "png": saved["png"].relative_to(PROJECT_ROOT).as_posix(),
            "pdf": saved["pdf"].relative_to(PROJECT_ROOT).as_posix(),
        },
    }
    del ig_d, ig_b, nx_d, nx_b
    gc.collect()
    return sub_info


def build_status_table(
    full_graph: ig.Graph,
    lcc_graph: ig.Graph,
    deg_full: dict[str, Any],
    deg_lcc: dict[str, Any],
    comp_metrics: dict[str, Any],
    dist_metrics: dict[str, Any],
    clust_full: dict[str, Any],
    clust_lcc: dict[str, Any],
    estrutura_k_core: dict[str, Any],
    timings: dict[str, float],
) -> list[dict[str, Any]]:
    """Constrói a tabela de status detalhando todas as métricas obrigatórias da Parte I."""
    gc_info = comp_metrics["grafo_completo"]
    return [
        {
            "metrica": "Número de vértices (|V|) e arestas (|E|)",
            "chave_json": "metricas_grafo_completo.basicas / metricas_lcc.basicas",
            "valor_resumo": (
                f"G_full: |V|={full_graph.vcount()}, |E|={full_graph.ecount()} | "
                f"LCC: |V|={lcc_graph.vcount()}, |E|={lcc_graph.ecount()}"
            ),
            "computado": True,
            "status": "Computado",
            "metodo": "python-igraph (vcount, ecount)",
            "tempo_segundos": timings["basicas"],
            "justificativa": "Calculado após remoção dos 12 auto-loops e deduplicação das 14.484 arestas bidirecionais.",
        },
        {
            "metrica": "Grau mínimo, máximo e médio",
            "chave_json": "metricas_grafo_completo.graus / metricas_lcc.graus",
            "valor_resumo": (
                f"G_full: mín={deg_full['minimo']}, máx={deg_full['maximo']}, médio={deg_full['medio']:.4f} | "
                f"LCC: mín={deg_lcc['minimo']}, máx={deg_lcc['maximo']}, médio={deg_lcc['medio']:.4f}"
            ),
            "computado": True,
            "status": "Computado",
            "metodo": "python-igraph (degree)",
            "tempo_segundos": timings["graus"],
            "justificativa": "G_full inclui 1 vértice isolado (grau 0 após remoção de auto-loop); na LCC o grau mínimo é 1.",
        },
        {
            "metrica": "Distribuição de graus",
            "chave_json": "metricas_lcc.graus.distribuicao",
            "valor_resumo": f"LCC: {deg_lcc['num_graus_distintos']} valores distintos | G_full: {deg_full['num_graus_distintos']} valores",
            "computado": True,
            "status": "Computado",
            "metodo": "Contagem exata de frequências de grau",
            "tempo_segundos": timings["graus"],
            "justificativa": "Distribuição completa salva em JSON e visualizada em part1_degree_dist.",
        },
        {
            "metrica": "Densidade",
            "chave_json": "metricas_grafo_completo.basicas.densidade / metricas_lcc.basicas.densidade",
            "valor_resumo": f"G_full={full_graph.density():.6f} | LCC={lcc_graph.density():.6f}",
            "computado": True,
            "status": "Computado",
            "metodo": "python-igraph (density)",
            "tempo_segundos": timings["basicas"],
            "justificativa": "Razão exata 2|E| / (|V|(|V|-1)) calculada em ambos os escopos.",
        },
        {
            "metrica": "Número de componentes conexas e distribuição de tamanhos",
            "chave_json": "componentes_conexas.grafo_completo",
            "valor_resumo": (
                f"{gc_info['num_componentes']} componentes (LCC={gc_info['maior_componente_vertices']} vértices, "
                f"{gc_info['percentual_vertices_na_lcc']:.2f}%)"
            ),
            "computado": True,
            "status": "Computado",
            "metodo": "python-igraph (connected_components)",
            "tempo_segundos": timings["componentes"],
            "justificativa": "G_full possui 355 componentes (1 gigante + 354 pequenas de tamanho 1 a 14); LCC tem 1 componente.",
        },
        {
            "metrica": "Diâmetro (LCC)",
            "chave_json": "metricas_lcc.distancias.diametro",
            "valor_resumo": str(dist_metrics["diametro"]),
            "computado": True,
            "status": "Computado",
            "metodo": "python-igraph (diameter exato)",
            "tempo_segundos": timings["diametro"],
            "justificativa": "Calculado exatamente na LCC, pois o diâmetro no grafo desconexo G_full é infinito.",
        },
        {
            "metrica": "Raio (LCC)",
            "chave_json": "metricas_lcc.distancias.raio",
            "valor_resumo": str(dist_metrics["raio"]),
            "computado": True,
            "status": "Computado",
            "metodo": "python-igraph (radius exato)",
            "tempo_segundos": timings["raio"],
            "justificativa": "Menor excentricidade exata entre todos os 4.158 vértices da LCC.",
        },
        {
            "metrica": "Comprimento médio dos caminhos (LCC)",
            "chave_json": "metricas_lcc.distancias.comprimento_medio_caminhos",
            "valor_resumo": f"{dist_metrics['comprimento_medio_caminhos']:.6f}",
            "computado": True,
            "status": "Computado",
            "metodo": "python-igraph (average_path_length exato)",
            "tempo_segundos": timings["comprimento_medio_caminhos"],
            "justificativa": "Média exata sobre todos os 4.158 * 4.157 / 2 pares distintos da LCC.",
        },
        {
            "metrica": "Coeficiente de clusterização médio",
            "chave_json": "metricas_lcc.clusterizacao.coeficiente_clusterizacao_medio",
            "valor_resumo": (
                f"LCC={clust_lcc['coeficiente_clusterizacao_medio']:.6f} | "
                f"G_full={clust_full['coeficiente_clusterizacao_medio']:.6f} (mode='zero')"
            ),
            "computado": True,
            "status": "Computado",
            "metodo": "python-igraph (transitivity_avglocal_undirected)",
            "tempo_segundos": timings["clusterizacao_lcc"],
            "justificativa": "Convenção Watts-Strogatz (mode='zero'); mode='nan' e transitividade global salvos complementarmente.",
        },
        {
            "metrica": "Número de triângulos",
            "chave_json": "metricas_grafo_completo.clusterizacao.numero_triangulos / metricas_lcc.clusterizacao.numero_triangulos",
            "valor_resumo": f"G_full={clust_full['numero_triangulos']} | LCC={clust_lcc['numero_triangulos']}",
            "computado": True,
            "status": "Computado",
            "metodo": "python-igraph (list_triangles)",
            "tempo_segundos": timings["clusterizacao_lcc"],
            "justificativa": "Contagem exata; os 481 triângulos fora da LCC pertencem às componentes menores.",
        },
        {
            "metrica": "Decomposição k-core máxima (complementar)",
            "chave_json": "metricas_lcc.estrutura_k_core",
            "valor_resumo": (
                f"k_máx={estrutura_k_core['k_maximo']}, clique K_{estrutura_k_core['num_vertices']} "
                f"({estrutura_k_core['num_arestas']} E, {estrutura_k_core['percentual_triangulos_da_lcc']:.2f}% triângulos)"
            ),
            "computado": True,
            "status": "Computado",
            "metodo": "python-igraph (coreness + induced_subgraph)",
            "tempo_segundos": timings["k_core"],
            "justificativa": "Identifica clique de mega-coautoria relevante para distribuição de graus e robustez.",
        },
    ]


def main() -> None:
    """Executa toda a análise estrutural da Parte I e salva métricas e gráficos."""
    set_seed(SEED)
    t_total = time.perf_counter()

    print("[1/5] Carregando G_full e LCC tratados no python-igraph...")
    raw_graph, raw_meta = load_snap_raw_undirected(RAW_TXT_PATH)
    mappings = json.loads(MAPPINGS_PATH.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    full_graph = load_processed_csv(FULL_CSV_PATH, expected_num_vertices=int(mappings["full_num_vertices"]))
    lcc_graph = load_processed_csv(LCC_CSV_PATH)
    t_basicas = time.perf_counter() - t0

    if full_graph.vcount() != raw_graph.vcount() or full_graph.ecount() != raw_graph.ecount():
        raise RuntimeError("Divergência entre graph_full.csv e CA-GrQc.txt simplificado.")

    print(
        f"  -> G_full: |V|={full_graph.vcount()}, |E|={full_graph.ecount()}, dens={full_graph.density():.6f}"
    )
    print(
        f"  -> LCC:    |V|={lcc_graph.vcount()}, |E|={lcc_graph.ecount()}, dens={lcc_graph.density():.6f}"
    )

    print("[2/5] Calculando distribuição de graus e componentes conexas...")
    deg_full, t_deg_full = compute_degree_metrics(full_graph)
    deg_full["num_vertices"] = full_graph.vcount()
    deg_lcc, t_deg_lcc = compute_degree_metrics(lcc_graph)
    deg_lcc["num_vertices"] = lcc_graph.vcount()
    comp_metrics, t_comp = compute_component_metrics(
        full_graph, lcc_graph, raw_meta, PREPROCESS_METRICS_PATH
    )
    del raw_graph
    gc.collect()

    print("[3/5] Calculando distâncias exatas na LCC (diâmetro, raio e caminho médio)...")
    dist_metrics, dist_timings = compute_distance_metrics(lcc_graph)
    print(
        f"  -> Diâmetro={dist_metrics['diametro']}, Raio={dist_metrics['raio']}, "
        f"L={dist_metrics['comprimento_medio_caminhos']:.6f}"
    )

    print("[4/5] Calculando clusterização, triângulos (G_full e LCC) e k-core máximo...")
    clust_full, t_clust_full = compute_clustering_metrics(full_graph)
    clust_lcc, t_clust_lcc = compute_clustering_metrics(lcc_graph)
    estrutura_k_core, coreness, t_kcore = compute_k_core_structure(
        lcc_graph, clust_lcc["numero_triangulos"]
    )
    print(
        f"  -> G_full: C(zero)={clust_full['coeficiente_clusterizacao_medio']:.6f}, Tri={clust_full['numero_triangulos']}"
    )
    print(
        f"  -> LCC:    C(zero)={clust_lcc['coeficiente_clusterizacao_medio']:.6f}, Tri={clust_lcc['numero_triangulos']}, "
        f"{estrutura_k_core['k_maximo']}-core: |V|={estrutura_k_core['num_vertices']}, dens={estrutura_k_core['densidade']:.4f}"
    )

    print("[5/5] Gerando figuras (distribuição de graus e ego-networks) e salvando JSON...")
    degree_fig_paths = plot_degree_distribution(deg_lcc, deg_full, FIGURES_DIR)
    sub_viz_info = plot_representative_subgraph(
        lcc_graph, coreness, mappings["lcc_novo_para_original"], FIGURES_DIR, seed=SEED
    )

    timings = {
        "basicas": t_basicas,
        "graus": t_deg_full + t_deg_lcc,
        "componentes": t_comp,
        "clusterizacao_full": t_clust_full,
        "clusterizacao_lcc": t_clust_lcc,
        "k_core": t_kcore,
        **dist_timings,
    }
    status_table = build_status_table(
        full_graph,
        lcc_graph,
        deg_full,
        deg_lcc,
        comp_metrics,
        dist_metrics,
        clust_full,
        clust_lcc,
        estrutura_k_core,
        timings,
    )

    payload = {
        "metadata": {
            "seed": SEED,
            "codigo_matricula_grafo": "G43",
            "dataset": "ca-GrQc (arXiv GR-QC collaboration network)",
            "arquivo_entrada_raw": RAW_TXT_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "arquivo_entrada_full": FULL_CSV_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "arquivo_entrada_lcc": LCC_CSV_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "biblioteca_principal": f"python-igraph {ig.__version__}",
            "tempo_total_segundos": time.perf_counter() - t_total,
        },
        "metricas_grafo_completo": {
            "basicas": {
                "num_vertices": full_graph.vcount(),
                "num_arestas": full_graph.ecount(),
                "densidade": float(full_graph.density()),
            },
            "graus": deg_full,
            "componentes_conexas": comp_metrics["grafo_completo"],
            "clusterizacao": clust_full,
            "distancias": {
                "computado": False,
                "motivo": (
                    "Grafo desconexo (355 componentes conexas); diâmetro, raio e comprimento "
                    "médio dos caminhos são indefinidos/infinitos entre componentes distintas e "
                    "foram computados exatamente sobre a LCC."
                ),
            },
        },
        "metricas_lcc": {
            "basicas": {
                "num_vertices": lcc_graph.vcount(),
                "num_arestas": lcc_graph.ecount(),
                "densidade": float(lcc_graph.density()),
            },
            "graus": deg_lcc,
            "distancias": dist_metrics,
            "clusterizacao": clust_lcc,
            "estrutura_k_core": estrutura_k_core,
        },
        "componentes_conexas": comp_metrics,
        "figuras_geradas": {
            "distribuicao_graus": degree_fig_paths,
            "visualizacao_subgrafo": sub_viz_info["figuras"],
        },
        "subgrafo_visualizacao": sub_viz_info,
        "tabela_status": status_table,
    }

    PART1_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PART1_METRICS_PATH.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    del full_graph, lcc_graph, coreness
    gc.collect()

    print(f"  -> JSON salvo em: {PART1_METRICS_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"  -> Figuras salvas em: {degree_fig_paths['png']} e {sub_viz_info['figuras']['png']}")


if __name__ == "__main__":
    main()
