"""Pré-processamento da rede de colaboração SNAP ca-GrQc (arXiv GR-QC, G43).

Executa o diagnóstico completo do arquivo bruto ``data/raw/CA-GrQc.txt``
(formato TSV com cabeçalho comentado ``#``) e gera os grafos tratados:
1. Validação de formato texto puro (ou gzip transparente) e contagem de linhas
   comentadas, arestas brutas, auto-loops e pares duplicados/bidirecionais;
2. Conversão para grafo simples não direcionado ``G_full`` com reindexação
   contígua ``0..N-1`` e cálculo das estatísticas globais e de componentes;
3. Extração da Maior Componente Conexa (LCC, ``graph_lcc.csv``) com
   reindexação contígua ``0..|V_LCC|-1``;
4. Amostragem determinística de subgrafo conexo induzido de 400 vértices via
   BFS (``seed=42``, ``graph_sub400.csv``) para algoritmos O(|V|^3);
5. Exportação dos mapeamentos em ``data/processed/node_mappings.json`` e das
   métricas completas em ``results/metrics/preprocess.json``.
"""

from __future__ import annotations

import argparse
import csv
import gc
import gzip
import json
import random
from collections import Counter, deque
from pathlib import Path

import numpy as np

SEED = 42
DEFAULT_RAW_FILE = "CA-GrQc.txt"
SUBGRAPH_SIZE = 400

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FULL_OUTPUT_PATH = PROCESSED_DIR / "graph_full.csv"
LCC_OUTPUT_PATH = PROCESSED_DIR / "graph_lcc.csv"
SUB400_OUTPUT_PATH = PROCESSED_DIR / "graph_sub400.csv"
MAPPINGS_OUTPUT_PATH = PROCESSED_DIR / "node_mappings.json"
METRICS_OUTPUT_PATH = PROJECT_ROOT / "results" / "metrics" / "preprocess.json"

JUSTIFICATIVA_TRATAMENTO = (
    "O arquivo bruto CA-GrQc.txt representa a rede de coautoria da categoria arXiv "
    "General Relativity and Quantum Cosmology (G43 para a matrícula 224215942). "
    "Cada colaboração não direcionada aparece gravada nos dois sentidos (u->v e v->u) "
    "com 12 auto-loops explícitos e 355 componentes conexas após a simplificação. "
    "Preserva-se G_full para estatísticas globais e distribuição das 355 componentes, "
    "extrai-se a Maior Componente Conexa (LCC) para métricas baseadas em caminhos, "
    "algoritmos clássicos e simulações de robustez, e gera-se um subgrafo conexo "
    "induzido de 400 vértices via BFS (seed=42) especificamente para algoritmos de "
    "custo cúbico O(|V|^3) e matrizes densas (Floyd-Warshall)."
)


def set_seed(seed: int = SEED) -> None:
    """Fixa a semente aleatória em Python e NumPy para reprodutibilidade."""
    random.seed(seed)
    np.random.seed(seed)


def find_connected_components(
    nodes: set[int],
    adj: dict[int, list[int]],
) -> list[list[int]]:
    """Retorna as componentes conexas ordenadas da maior para a menor.

    Percorre vértices e vizinhos em ordem crescente para garantir determinismo
    independente da ordem de iteração de conjuntos ou dicionários.
    """
    visited: set[int] = set()
    components: list[list[int]] = []

    for start in sorted(nodes):
        if start in visited:
            continue
        component: list[int] = []
        queue: deque[int] = deque([start])
        visited.add(start)

        while queue:
            curr = queue.popleft()
            component.append(curr)
            for nb in adj[curr]:
                if nb not in visited:
                    visited.add(nb)
                    queue.append(nb)

        component.sort()
        components.append(component)

    components.sort(key=lambda comp: (-len(comp), comp[0]))
    return components


def _summarize_degrees(degrees: list[int], num_edges: int) -> dict:
    """Calcula estatísticas de grau e densidade a partir da lista de graus."""
    n = len(degrees)
    if n == 0:
        return {
            "grau_minimo": 0,
            "grau_minimo_nao_isolados": 0,
            "grau_maximo": 0,
            "grau_medio": 0.0,
            "grau_mediano": 0.0,
            "densidade": 0.0,
        }

    non_zero = [d for d in degrees if d > 0]
    grau_medio = (2.0 * num_edges) / n
    densidade = (2.0 * num_edges) / (n * (n - 1)) if n > 1 else 0.0
    return {
        "grau_minimo": min(degrees),
        "grau_minimo_nao_isolados": min(non_zero) if non_zero else 0,
        "grau_maximo": max(degrees),
        "grau_medio": grau_medio,
        "grau_mediano": float(np.median(np.asarray(degrees, dtype=np.int64))),
        "densidade": densidade,
    }


def compute_degree_stats(num_vertices: int, edges: list[tuple[int, int]]) -> dict:
    """Calcula graus mínimo/máximo/médio/mediano e densidade para vértices 0..n-1."""
    degrees = [0] * num_vertices
    for u, v in edges:
        degrees[u] += 1
        degrees[v] += 1
    return _summarize_degrees(degrees, len(edges))


def inspect_file_encoding(raw_path: Path) -> dict:
    """Verifica se o arquivo bruto é texto puro ou compactado em gzip."""
    with raw_path.open("rb") as handle:
        magic = handle.read(2)
    is_gzip = magic == b"\x1f\x8b"
    return {
        "arquivo": raw_path.name,
        "tamanho_bytes": raw_path.stat().st_size,
        "compactado_gzip": is_gzip,
        "formato_texto_puro": not is_gzip,
    }


def load_and_inspect_snap_txt(
    raw_path: Path,
) -> tuple[dict, set[int], set[tuple[int, int]], dict[int, list[int]], list[list[int]]]:
    """Lê o arquivo SNAP TSV, remove auto-loops/duplicatas e retorna grafo completo simples."""
    file_info = inspect_file_encoding(raw_path)
    opener = gzip.open if file_info["compactado_gzip"] else Path.open

    nodes: set[int] = set()
    simple_edges: set[tuple[int, int]] = set()
    seen_directed: set[tuple[int, int]] = set()
    self_loop_nodes: list[int] = []
    comment_lines: list[str] = []

    num_linhas_totais = 0
    num_linhas_vazias = 0
    num_arestas_brutas = 0
    num_auto_loops = 0
    num_arestas_duplicadas_direcionadas = 0
    num_arestas_duplicadas_nao_direcionadas = 0

    ctx = (
        gzip.open(raw_path, "rt", encoding="utf-8")
        if file_info["compactado_gzip"]
        else raw_path.open("r", encoding="utf-8")
    )
    with ctx as handle:
        for line in handle:
            num_linhas_totais += 1
            stripped = line.strip()
            if not stripped:
                num_linhas_vazias += 1
                continue
            if stripped.startswith("#"):
                comment_lines.append(stripped)
                continue

            parts = stripped.split()
            if len(parts) < 2:
                raise ValueError(
                    f"Linha malformada #{num_linhas_totais} em {raw_path.name}: {stripped!r}"
                )

            u = int(parts[0])
            v = int(parts[1])
            num_arestas_brutas += 1
            nodes.add(u)
            nodes.add(v)

            if u == v:
                num_auto_loops += 1
                self_loop_nodes.append(u)
                continue

            if (u, v) in seen_directed:
                num_arestas_duplicadas_direcionadas += 1
            else:
                seen_directed.add((u, v))

            edge = (u, v) if u < v else (v, u)
            if edge in simple_edges:
                num_arestas_duplicadas_nao_direcionadas += 1
            else:
                simple_edges.add(edge)

    del seen_directed

    adj: dict[int, list[int]] = {node: [] for node in nodes}
    for u, v in simple_edges:
        adj[u].append(v)
        adj[v].append(u)
    for node in adj:
        adj[node].sort()

    isolated_orig_ids = sorted(node for node in nodes if len(adj[node]) == 0)
    components = find_connected_components(nodes, adj)
    num_componentes = len(components)
    comp_sizes = [len(comp) for comp in components]
    comp_size_dist = {
        str(size): int(freq) for size, freq in sorted(Counter(comp_sizes).items())
    }

    lcc_nodes = set(components[0]) if components else set()
    lcc_num_edges = sum(
        1 for u, v in simple_edges if u in lcc_nodes and v in lcc_nodes
    )

    sorted_nodes = sorted(nodes)
    ids_contiguos = (
        sorted_nodes[0] == 0 and sorted_nodes[-1] == len(sorted_nodes) - 1
        if sorted_nodes
        else False
    )

    deg_stats = _summarize_degrees(
        [len(adj[node]) for node in nodes],
        len(simple_edges),
    )

    diag = {
        **file_info,
        "num_linhas_totais": num_linhas_totais,
        "num_linhas_comentario": len(comment_lines),
        "linhas_comentario": comment_lines,
        "num_linhas_vazias": num_linhas_vazias,
        "num_arestas_brutas": num_arestas_brutas,
        "num_auto_loops_removidos": num_auto_loops,
        "ids_originais_auto_loops": sorted(self_loop_nodes),
        "num_arestas_duplicadas_direcionadas": num_arestas_duplicadas_direcionadas,
        "num_arestas_duplicadas_nao_direcionadas_removidas": num_arestas_duplicadas_nao_direcionadas,
        "num_vertices": len(nodes),
        "id_minimo_original": min(nodes) if nodes else None,
        "id_maximo_original": max(nodes) if nodes else None,
        "ids_contiguos_originalmente": ids_contiguos,
        "num_arestas_simples": len(simple_edges),
        "num_vertices_isolados_pos_limpeza": len(isolated_orig_ids),
        "ids_originais_isolados_pos_limpeza": isolated_orig_ids,
        "num_componentes_conexas": num_componentes,
        "tamanhos_componentes_top10": comp_sizes[:10],
        "tamanhos_componentes_todos": comp_sizes,
        "distribuicao_tamanhos_componentes": comp_size_dist,
        "lcc_num_vertices": len(lcc_nodes),
        "lcc_num_arestas": lcc_num_edges,
        "lcc_percentual_vertices": (100.0 * len(lcc_nodes) / len(nodes)) if nodes else 0.0,
        "lcc_percentual_arestas": (100.0 * lcc_num_edges / len(simple_edges)) if simple_edges else 0.0,
        **deg_stats,
    }
    return diag, nodes, simple_edges, adj, components


def build_reindexed_full_graph(
    nodes: set[int],
    simple_edges: set[tuple[int, int]],
) -> tuple[list[tuple[int, int]], dict[int, int], dict]:
    """Reindexa o grafo completo tratado (G_full) para IDs contíguos 0..|V|-1."""
    sorted_orig = sorted(nodes)
    orig_to_new = {orig: idx for idx, orig in enumerate(sorted_orig)}
    new_to_orig = {idx: orig for idx, orig in enumerate(sorted_orig)}

    full_edges = sorted(
        (
            min(orig_to_new[u], orig_to_new[v]),
            max(orig_to_new[u], orig_to_new[v]),
        )
        for u, v in simple_edges
    )

    deg_stats = compute_degree_stats(len(sorted_orig), full_edges)
    full_stats = {
        "arquivo": FULL_OUTPUT_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "num_vertices": len(sorted_orig),
        "num_arestas": len(full_edges),
        "reindexado_0_a_n_menos_1": True,
        **deg_stats,
    }
    return full_edges, new_to_orig, full_stats


def extract_lcc(
    nodes: set[int],
    simple_edges: set[tuple[int, int]],
    components: list[list[int]],
) -> tuple[list[tuple[int, int]], dict[int, list[int]], dict[int, int], dict]:
    """Extrai a maior componente conexa (LCC) e reindexa vértices para 0..|V_LCC|-1."""
    if not components:
        raise ValueError("O grafo não possui vértices para extração da LCC.")

    lcc_orig_nodes = components[0]
    lcc_orig_set = set(lcc_orig_nodes)
    orig_to_new = {orig: idx for idx, orig in enumerate(lcc_orig_nodes)}
    new_to_orig = {idx: orig for idx, orig in enumerate(lcc_orig_nodes)}

    lcc_edges = sorted(
        (
            min(orig_to_new[u], orig_to_new[v]),
            max(orig_to_new[u], orig_to_new[v]),
        )
        for u, v in simple_edges
        if u in lcc_orig_set and v in lcc_orig_set
    )

    lcc_adj: dict[int, list[int]] = {idx: [] for idx in range(len(lcc_orig_nodes))}
    for u, v in lcc_edges:
        lcc_adj[u].append(v)
        lcc_adj[v].append(u)
    for idx in lcc_adj:
        lcc_adj[idx].sort()

    lcc_comps = find_connected_components(set(lcc_adj.keys()), lcc_adj)
    if len(lcc_comps) != 1:
        raise RuntimeError(
            f"LCC extraída deveria ser conexa, mas possui {len(lcc_comps)} componentes."
        )

    num_vertices = len(lcc_orig_nodes)
    num_arestas = len(lcc_edges)
    deg_stats = compute_degree_stats(num_vertices, lcc_edges)

    lcc_stats = {
        "arquivo": LCC_OUTPUT_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "num_vertices": num_vertices,
        "num_arestas": num_arestas,
        "num_vertices_fora_lcc": len(nodes) - num_vertices,
        "num_arestas_fora_lcc": len(simple_edges) - num_arestas,
        "percentual_vertices_mantidos": (100.0 * num_vertices / len(nodes)) if nodes else 0.0,
        "percentual_arestas_simples_mantidas": (
            (100.0 * num_arestas / len(simple_edges)) if simple_edges else 0.0
        ),
        "reindexado_0_a_n_menos_1": True,
        "num_componentes_conexas": len(lcc_comps),
        "conexo": len(lcc_comps) == 1,
        **deg_stats,
    }
    return lcc_edges, lcc_adj, new_to_orig, lcc_stats


def sample_bfs_induced_subgraph(
    lcc_adj: dict[int, list[int]],
    lcc_edges: list[tuple[int, int]],
    lcc_new_to_orig: dict[int, int],
    target_size: int = SUBGRAPH_SIZE,
    seed: int = SEED,
) -> tuple[list[tuple[int, int]], dict[int, int], dict]:
    """Amostra subgrafo conexo induzido via BFS determinístico e reindexa 0..k-1."""
    if target_size <= 0:
        raise ValueError(f"target_size deve ser positivo, recebido: {target_size}")
    if len(lcc_adj) < target_size:
        raise ValueError(
            f"LCC possui apenas {len(lcc_adj)} vértices; impossível amostrar {target_size}."
        )

    set_seed(seed)
    sorted_lcc_nodes = sorted(lcc_adj.keys())
    start_lcc_id = random.choice(sorted_lcc_nodes)

    visited: set[int] = {start_lcc_id}
    queue: deque[int] = deque([start_lcc_id])
    while queue and len(visited) < target_size:
        curr = queue.popleft()
        for nb in lcc_adj[curr]:
            if nb not in visited:
                visited.add(nb)
                queue.append(nb)
                if len(visited) == target_size:
                    break

    if len(visited) != target_size:
        raise RuntimeError(
            f"BFS coletou {len(visited)} vértices ao invés de {target_size}."
        )

    sampled_lcc_sorted = sorted(visited)
    lcc_to_sub = {lcc_id: sub_id for sub_id, lcc_id in enumerate(sampled_lcc_sorted)}
    sub_to_orig = {
        sub_id: lcc_new_to_orig[lcc_id]
        for sub_id, lcc_id in enumerate(sampled_lcc_sorted)
    }

    sub_edges = sorted(
        (
            min(lcc_to_sub[u], lcc_to_sub[v]),
            max(lcc_to_sub[u], lcc_to_sub[v]),
        )
        for u, v in lcc_edges
        if u in visited and v in visited
    )

    sub_nodes = set(range(target_size))
    sub_adj: dict[int, list[int]] = {i: [] for i in range(target_size)}
    for u, v in sub_edges:
        sub_adj[u].append(v)
        sub_adj[v].append(u)
    for i in sub_adj:
        sub_adj[i].sort()

    sub_comps = find_connected_components(sub_nodes, sub_adj)
    if len(sub_comps) != 1:
        raise RuntimeError(
            f"Subgrafo amostrado deveria ser conexo, mas tem {len(sub_comps)} componentes."
        )

    deg_stats = compute_degree_stats(target_size, sub_edges)
    sub_stats = {
        "arquivo": SUB400_OUTPUT_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "metodo": "BFS determinístico (vizinhos em ordem crescente) com extração de subgrafo induzido",
        "justificativa": (
            f"Subgrafo conexo induzido de {target_size} vértices necessário para algoritmos de "
            "complexidade cúbica O(|V|^3) em matriz densa (Floyd-Warshall) e comparação assintótica "
            "de Bellman-Ford O(|V|*|E|)."
        ),
        "seed": seed,
        "vertice_inicial_bfs_id_original": lcc_new_to_orig[start_lcc_id],
        "vertice_inicial_bfs_id_lcc": start_lcc_id,
        "vertice_inicial_bfs_novo_id": lcc_to_sub[start_lcc_id],
        "num_vertices": target_size,
        "num_arestas": len(sub_edges),
        "reindexado_0_a_n_menos_1": True,
        "num_componentes_conexas": len(sub_comps),
        "conexo": len(sub_comps) == 1,
        **deg_stats,
    }
    return sub_edges, sub_to_orig, sub_stats


def save_edge_list_csv(edges: list[tuple[int, int]], output_path: Path) -> None:
    """Salva lista de arestas em CSV UTF-8 com cabeçalho node_1,node_2."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["node_1", "node_2"])
        writer.writerows(edges)


def save_json(data: dict, output_path: Path) -> None:
    """Salva dicionário em JSON formatado UTF-8."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def parse_args() -> argparse.Namespace:
    """Processa argumentos de linha de comando."""
    parser = argparse.ArgumentParser(
        description="Diagnóstico e pré-processamento do dataset SNAP ca-GrQc (G43)."
    )
    parser.add_argument(
        "--raw-file",
        type=str,
        default=DEFAULT_RAW_FILE,
        help=f"Nome do arquivo em data/raw/ a tratar (padrão: {DEFAULT_RAW_FILE}).",
    )
    parser.add_argument(
        "--subgraph-size",
        type=int,
        default=SUBGRAPH_SIZE,
        help=f"Número de vértices do subgrafo conexo BFS (padrão: {SUBGRAPH_SIZE}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Semente aleatória para reprodutibilidade (padrão: {SEED}).",
    )
    return parser.parse_args()


def main() -> None:
    """Executa o pipeline completo de diagnóstico e pré-processamento."""
    args = parse_args()
    set_seed(args.seed)

    raw_path = RAW_DIR / args.raw_file
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Arquivo de entrada não encontrado: {raw_path.relative_to(PROJECT_ROOT).as_posix()}"
        )

    print(f"[1/4] Lendo e diagnosticando {raw_path.relative_to(PROJECT_ROOT).as_posix()}...")
    orig_diag, nodes, simple_edges, adj, components = load_and_inspect_snap_txt(raw_path)
    print(
        f"  -> Formato texto puro: {orig_diag['formato_texto_puro']} | "
        f"linhas_comentário={orig_diag['num_linhas_comentario']} | "
        f"arestas_brutas={orig_diag['num_arestas_brutas']}"
    )
    print(
        f"  -> Auto-loops removidos: {orig_diag['num_auto_loops_removidos']} | "
        f"duplicadas bidirecionais removidas: {orig_diag['num_arestas_duplicadas_nao_direcionadas_removidas']}"
    )
    print(
        f"  -> G_full simplificado: |V|={orig_diag['num_vertices']}, |E|={orig_diag['num_arestas_simples']}, "
        f"componentes={orig_diag['num_componentes_conexas']}, isolados={orig_diag['num_vertices_isolados_pos_limpeza']}"
    )

    print("\n[2/4] Construindo G_full reindexado e extraindo a Maior Componente Conexa (LCC)...")
    full_edges, full_new_to_orig, full_stats = build_reindexed_full_graph(nodes, simple_edges)
    lcc_edges, lcc_adj, lcc_new_to_orig, lcc_stats = extract_lcc(
        nodes, simple_edges, components
    )
    del nodes, simple_edges, adj, components
    gc.collect()

    print(
        f"  -> LCC: |V|={lcc_stats['num_vertices']} ({lcc_stats['percentual_vertices_mantidos']:.2f}%), "
        f"|E|={lcc_stats['num_arestas']} ({lcc_stats['percentual_arestas_simples_mantidas']:.2f}%), "
        f"grau_medio={lcc_stats['grau_medio']:.4f}, densidade={lcc_stats['densidade']:.6f}"
    )

    print(
        f"\n[3/4] Amostrando subgrafo conexo induzido de {args.subgraph_size} vértices "
        f"via BFS (seed={args.seed})..."
    )
    sub_edges, sub_to_orig, sub_stats = sample_bfs_induced_subgraph(
        lcc_adj=lcc_adj,
        lcc_edges=lcc_edges,
        lcc_new_to_orig=lcc_new_to_orig,
        target_size=args.subgraph_size,
        seed=args.seed,
    )
    del lcc_adj
    gc.collect()

    print(
        f"  -> Subgrafo {args.subgraph_size}: vértice inicial original={sub_stats['vertice_inicial_bfs_id_original']} "
        f"(LCC ID={sub_stats['vertice_inicial_bfs_id_lcc']}, sub ID={sub_stats['vertice_inicial_bfs_novo_id']}), "
        f"|V|={sub_stats['num_vertices']}, |E|={sub_stats['num_arestas']}, "
        f"grau_medio={sub_stats['grau_medio']:.4f}, densidade={sub_stats['densidade']:.6f}"
    )

    print("\n[4/4] Salvando grafos processados, mapeamentos e métricas JSON...")
    save_edge_list_csv(full_edges, FULL_OUTPUT_PATH)
    save_edge_list_csv(lcc_edges, LCC_OUTPUT_PATH)
    save_edge_list_csv(sub_edges, SUB400_OUTPUT_PATH)

    mappings_payload = {
        "dataset": "ca-GrQc (G43)",
        "arquivo_raw": args.raw_file,
        "seed": args.seed,
        "full_num_vertices": full_stats["num_vertices"],
        "full_novo_para_original": {
            str(new_id): orig_id for new_id, orig_id in full_new_to_orig.items()
        },
        "lcc_reindexado_0_a_n_menos_1": lcc_stats["reindexado_0_a_n_menos_1"],
        "lcc_novo_para_original": {
            str(new_id): orig_id for new_id, orig_id in lcc_new_to_orig.items()
        },
        "sub400_reindexado_0_a_n_menos_1": sub_stats["reindexado_0_a_n_menos_1"],
        "sub400_vertice_inicial_id_original": sub_stats["vertice_inicial_bfs_id_original"],
        "sub400_vertice_inicial_id_lcc": sub_stats["vertice_inicial_bfs_id_lcc"],
        "sub400_vertice_inicial_novo_id": sub_stats["vertice_inicial_bfs_novo_id"],
        "sub400_novo_para_original": {
            str(new_id): orig_id for new_id, orig_id in sub_to_orig.items()
        },
    }
    save_json(mappings_payload, MAPPINGS_OUTPUT_PATH)

    metrics_payload = {
        "metadata": {
            "seed": args.seed,
            "codigo_matricula_grafo": "G43",
            "dataset_selecionado": "ca-GrQc (General Relativity and Quantum Cosmology)",
            "fonte_snap": "https://snap.stanford.edu/data/ca-GrQc.html",
            "justificativa_escolha": JUSTIFICATIVA_TRATAMENTO,
            "caminho_raw": raw_path.relative_to(PROJECT_ROOT).as_posix(),
            "caminho_full": FULL_OUTPUT_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "caminho_lcc": LCC_OUTPUT_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "caminho_sub400": SUB400_OUTPUT_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "caminho_mapeamento_ids": MAPPINGS_OUTPUT_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "subgrafo_tamanho_alvo": args.subgraph_size,
            "metodo_amostragem_subgrafo": (
                f"BFS determinístico com ordenação crescente de vizinhos a partir de "
                f"vértice inicial sorteado com seed={args.seed}, seguido de indução "
                "completa de arestas e reindexação contígua 0..N-1"
            ),
        },
        "grafo_original_tratado": orig_diag,
        "grafo_completo_reindexado": full_stats,
        "grafo_lcc": lcc_stats,
        "grafo_sub400": sub_stats,
    }
    save_json(metrics_payload, METRICS_OUTPUT_PATH)

    print("  -> Arquivos gerados com sucesso:")
    print(f"     * {FULL_OUTPUT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"     * {LCC_OUTPUT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"     * {SUB400_OUTPUT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"     * {MAPPINGS_OUTPUT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"     * {METRICS_OUTPUT_PATH.relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
