"""Parte III — Propriedades avançadas de redes complexas (ca-GrQc / G43).

Responde às 4 questões obrigatórias da Parte III + Item Extra sobre
``data/processed/graph_lcc.csv`` (|V|=4.158, |E|=13.422) usando
``python-igraph`` e ``seed = 42``:
1. Small-World (implementação manual, sem funções prontas): compara L(G) e C(G)
   contra M = 30 redes Erdős-Rényi equivalentes G(n, m);
2. Lei de Potência e Cutoff: PMF P(k) e CCDF P(K >= k) em escala log-log, ajuste
   linear para estimar gama, ajuste truncado com cutoff exponencial e análise
   das cliques de coautoria (43-core e 34-core);
3. Robustez (falhas aleatórias, T = 30, r = floor(0.05 * n) = 207): mede métricas
   A (tamanho relativo e absoluto da LCC), B (nº de componentes), C (distância
   média na LCC) e D (fração de nós isolados), gerando boxplots (média ± dp);
4. Ataque direcionado (top 5% por Degree e por Betweenness exato): compara S_rand
   vs S_cent, curvas progressivas 0%..5% e papel das pontes vs cliques;
5. Extra: comparação empírica com os modelos Erdős-Rényi (ER), Barabási-Albert
   (BA, m=3) e Watts-Strogatz (WS, nei=3, p=0,05).
"""

from __future__ import annotations

import csv
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import igraph as ig
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy import stats

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from plot_utils import configure_webmedia_style, save_figure

SEED = 42
Z_95 = 1.96
N_ER_REPS = 30
N_MODEL_REPS = 10
ROBUSTNESS_REPS = 30
REMOVAL_FRACTION = 0.05
BA_M = 3
WS_NEI = 3
WS_P = 0.05

PROJECT_ROOT = SRC_DIR.parent
LCC_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "graph_lcc.csv"
METRICS_OUTPUT_PATH = PROJECT_ROOT / "results" / "metrics" / "part3_advanced.json"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def set_seed(seed: int = SEED) -> None:
    """Fixa sementes aleatórias em Python e NumPy para reprodutibilidade."""
    random.seed(seed)
    np.random.seed(seed)


def load_lcc_graph(csv_path: Path) -> ig.Graph:
    """Carrega a LCC tratada (vértices contíguos 0..N-1) em um grafo igraph."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {csv_path}")

    edges: list[tuple[int, int]] = []
    nodes_present: set[int] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header != ["node_1", "node_2"]:
            raise ValueError(f"Cabeçalho inesperado em {csv_path.name}: {header}")
        for row in reader:
            if not row:
                continue
            u, v = int(row[0].strip()), int(row[1].strip())
            edges.append((u, v))
            nodes_present.add(u)
            nodes_present.add(v)

    n = len(nodes_present)
    if n == 0 or min(nodes_present) != 0 or max(nodes_present) != n - 1:
        raise ValueError(f"Vértices em {csv_path.name} não são contíguos 0..N-1.")

    graph = ig.Graph(n=n, edges=edges, directed=False)
    if any(graph.is_loop()) or any(graph.is_multiple()):
        raise ValueError("O grafo LCC contém auto-loops ou arestas múltiplas.")
    return graph


def summarize_sample(values: list[float], use_z: bool = True) -> dict[str, Any]:
    """Calcula estatísticas descritivas (média, dp, mediana, quartis e IC 95%)."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se_val = std_val / math.sqrt(n) if n > 0 else 0.0
    crit = Z_95 if (use_z or n >= 30) else float(stats.t.ppf(0.975, df=max(n - 1, 1)))
    margin = crit * se_val
    q1 = float(np.percentile(arr, 25))
    med = float(np.median(arr))
    q3 = float(np.percentile(arr, 75))
    return {
        "n": n,
        "media": mean_val,
        "desvio_padrao": std_val,
        "mediana": med,
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "minimo": float(np.min(arr)),
        "maximo": float(np.max(arr)),
        "margem_erro_95": margin,
        "ic_95": [mean_val - margin, mean_val + margin],
    }


def compute_ccdf_from_degrees(
    degrees: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula PMF P(k) e CCDF empírica P(K >= k) a partir de um vetor de graus."""
    positive = degrees[degrees > 0]
    ks, counts = np.unique(positive, return_counts=True)
    total = float(np.sum(counts))
    pmf = counts.astype(np.float64) / total
    ccdf = np.cumsum(counts[::-1])[::-1].astype(np.float64) / total
    return ks.astype(np.int64), pmf, ccdf


def analyze_small_world_and_er(
    g: ig.Graph,
    n_er: int = N_ER_REPS,
    seed: int = SEED,
) -> tuple[dict[str, Any], dict[str, Any], tuple[np.ndarray, np.ndarray]]:
    """Analisa Small-World manualmente (sem funções prontas) contra M redes ER equivalentes."""
    t0 = time.perf_counter()
    n = g.vcount()
    m = g.ecount()
    k_avg = (2.0 * m) / n

    L_real = float(g.average_path_length(directed=False))
    C_real = float(g.transitivity_avglocal_undirected(mode="zero"))
    C_global_real = float(g.transitivity_undirected())

    er_L: list[float] = []
    er_C: list[float] = []
    er_trans: list[float] = []
    er_diam: list[int] = []
    er_kmax: list[int] = []
    er_tri: list[int] = []
    er_lcc_sizes: list[int] = []
    er_isolated_counts: list[int] = []
    er_all_degrees: list[np.ndarray] = []

    for i in range(n_er):
        random.seed(seed + i)
        er = ig.Graph.Erdos_Renyi(n=n, m=m, directed=False)
        comps = er.connected_components()
        lcc_er = comps.giant()

        degs = np.asarray(er.degree(), dtype=np.int64)
        er_all_degrees.append(degs)
        er_lcc_sizes.append(lcc_er.vcount())
        er_isolated_counts.append(int(np.sum(degs == 0)))
        er_kmax.append(int(np.max(degs)))
        er_L.append(float(lcc_er.average_path_length(directed=False)))
        er_C.append(float(er.transitivity_avglocal_undirected(mode="zero")))
        er_trans.append(float(er.transitivity_undirected()))
        er_diam.append(int(lcc_er.diameter(directed=False)))
        tris = er.list_triangles()
        er_tri.append(len(tris))

        del tris, er, lcc_er, comps
        if (i + 1) % 10 == 0:
            gc.collect()

    L_rand_stats = summarize_sample(er_L, use_z=True)
    C_rand_stats = summarize_sample(er_C, use_z=True)
    L_rand_mean = L_rand_stats["media"]
    C_rand_mean = C_rand_stats["media"]

    # Razões manuais Small-World: lambda = L / L_rand, gamma = C / C_rand, sigma = gamma / lambda
    lambda_L = L_real / L_rand_mean
    gamma_C = C_real / C_rand_mean
    sigma_sw = gamma_C / lambda_L

    trans_rand_mean = float(np.mean(er_trans))
    L_er_analitico = math.log(n) / math.log(k_avg)
    C_er_analitico = k_avg / n

    ks_er, _, ccdf_er = compute_ccdf_from_degrees(np.concatenate(er_all_degrees))
    del er_all_degrees
    gc.collect()

    num_er_com_isolados = sum(1 for c in er_isolated_counts if c > 0)
    small_world_data = {
        "implementacao_manual": True,
        "num_realizacoes_er": n_er,
        "parametros_referencia": {
            "n": n,
            "m": m,
            "grau_medio": k_avg,
        },
        "rede_real": {
            "L_real": L_real,
            "C_real": C_real,
            "C_global_real": C_global_real,
        },
        "redes_aleatorias_er": {
            "L_random": L_rand_stats,
            "C_random": C_rand_stats,
            "transitividade_global_media": trans_rand_mean,
            "lcc_tamanho_min": int(min(er_lcc_sizes)),
            "lcc_tamanho_max": int(max(er_lcc_sizes)),
            "num_realizacoes_com_isolados": num_er_com_isolados,
            "observacao_metodologica": (
                f"Em todas as {n_er} realizações Erdős-Rényi G({n}, {m}), L_random foi calculado "
                "sobre a maior componente conexa (LCC) de cada réplica para contornar vértices "
                f"isolados ({num_er_com_isolados}/{n_er} réplicas apresentaram 1 a "
                f"{max(er_isolated_counts)} nós isolados; menor LCC={min(er_lcc_sizes)}/{n}), "
                "enquanto C_random utilizou mode='zero' sobre todos os n vértices."
            ),
        },
        "comparacao_manual": {
            "lambda_L_sobre_L_rand": lambda_L,
            "gamma_C_sobre_C_rand": gamma_C,
            "sigma_sw_manual": sigma_sw,
            "razao_transitividade_global": C_global_real / trans_rand_mean,
            "L_er_analitico_lnN_sobre_lnk": L_er_analitico,
            "C_er_analitico_k_sobre_n": C_er_analitico,
            "e_small_world": bool(sigma_sw > 1.0 and gamma_C > 10.0 and lambda_L < 2.0),
            "interpretacao": (
                f"A rede ca-GrQc apresenta forte regime Small-World: L(G) = {L_real:.4f} é próximo "
                f"de L_random = {L_rand_mean:.4f} (lambda = {lambda_L:.3f}), enquanto C(G) = "
                f"{C_real:.4f} é {gamma_C:.1f}x superior ao modelo aleatório equivalente "
                f"(C_random = {C_rand_mean:.5f}), resultando em sigma_SW = {sigma_sw:.2f} >> 1."
            ),
        },
        "tempo_segundos": time.perf_counter() - t0,
    }

    er_model_summary = {
        "modelo": f"Erdős-Rényi G({n}, {m})",
        "n_realizacoes": n_er,
        "num_vertices": {"media": float(n), "desvio_padrao": 0.0},
        "num_arestas": {"media": float(m), "desvio_padrao": 0.0},
        "grau_medio": {"media": k_avg, "desvio_padrao": 0.0},
        "grau_maximo": {"media": float(np.mean(er_kmax)), "desvio_padrao": float(np.std(er_kmax, ddof=1))},
        "comprimento_medio_caminhos": {"media": L_rand_mean, "desvio_padrao": L_rand_stats["desvio_padrao"]},
        "coeficiente_clusterizacao_medio": {"media": C_rand_mean, "desvio_padrao": C_rand_stats["desvio_padrao"]},
        "transitividade_global": {"media": trans_rand_mean, "desvio_padrao": float(np.std(er_trans, ddof=1))},
        "diametro": {"media": float(np.mean(er_diam)), "desvio_padrao": float(np.std(er_diam, ddof=1))},
        "numero_triangulos": {"media": float(np.mean(er_tri)), "desvio_padrao": float(np.std(er_tri, ddof=1))},
    }
    return small_world_data, er_model_summary, (ks_er, ccdf_er)


def analyze_power_law(
    g: ig.Graph,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Analisa distribuição de graus, CCDF log-log, expoente gama e cutoff exponencial."""
    t0 = time.perf_counter()
    degs = np.asarray(g.degree(), dtype=np.int64)
    ks, pmf, ccdf = compute_ccdf_from_degrees(degs)

    fits: dict[str, dict[str, Any]] = {}
    for k_min in (1, 3, 5, 10, 15):
        mask = ks >= k_min
        log_k = np.log10(ks[mask].astype(np.float64))
        log_ccdf = np.log10(ccdf[mask].astype(np.float64))
        reg = stats.linregress(log_k, log_ccdf)

        gamma_ccdf = 1.0 - float(reg.slope)
        tail = degs[degs >= k_min].astype(np.float64)
        gamma_mle = 1.0 + len(tail) / float(np.sum(np.log(tail / max(k_min - 0.5, 0.5))))
        se_mle = (gamma_mle - 1.0) / math.sqrt(len(tail))

        y_pred = reg.intercept + reg.slope * log_k
        rss = float(np.sum((log_ccdf - y_pred) ** 2))
        m_pts = len(log_k)
        aic = m_pts * math.log(rss / m_pts) + 2 * 2

        fits[f"k_min_{k_min}"] = {
            "k_min": k_min,
            "num_vertices_cauda": int(len(tail)),
            "percentual_vertices_cauda": float(100.0 * len(tail) / len(degs)),
            "num_pontos_distintos_ccdf": int(m_pts),
            "inclinacao_ccdf": float(reg.slope),
            "intercepto_log10": float(reg.intercept),
            "gamma_ccdf": gamma_ccdf,
            "r2": float(reg.rvalue ** 2),
            "erro_padrao_inclinacao": float(reg.stderr),
            "p_value": float(reg.pvalue),
            "gamma_mle": float(gamma_mle),
            "erro_padrao_mle": float(se_mle),
            "aic_log10_ccdf": aic,
        }

    # Modelo truncado com cutoff exponencial para k >= 3:
    # log10 P(K >= k) = a + b * log10(k) + c * k
    mask_cut = ks >= 3
    k_cut = ks[mask_cut].astype(np.float64)
    y_cut = np.log10(ccdf[mask_cut].astype(np.float64))
    X_cut = np.column_stack([np.ones_like(k_cut), np.log10(k_cut), k_cut])
    beta, _, _, _ = np.linalg.lstsq(X_cut, y_cut, rcond=None)
    y_cut_pred = X_cut @ beta
    rss_cut = float(np.sum((y_cut - y_cut_pred) ** 2))
    tss_cut = float(np.sum((y_cut - np.mean(y_cut)) ** 2))
    r2_cut = 1.0 - rss_cut / tss_cut
    m_cut = len(k_cut)
    aic_cut = m_cut * math.log(rss_cut / m_cut) + 2 * 3
    kappa_cutoff = -1.0 / (float(beta[2]) * math.log(10.0)) if beta[2] < 0 else float("inf")

    cutoff_fit = {
        "k_min": 3,
        "modelo": "log10(P(K >= k)) = a + b*log10(k) + c*k (lei de potência com cutoff exponencial)",
        "intercepto_a": float(beta[0]),
        "inclinacao_b": float(beta[1]),
        "gamma_truncado_aprox": 1.0 - float(beta[1]),
        "coef_exponencial_c": float(beta[2]),
        "escala_cutoff_kappa": kappa_cutoff,
        "r2": float(r2_cut),
        "aic_log10_ccdf": aic_cut,
        "delta_aic_vs_linear_puro_k3": float(fits["k_min_3"]["aic_log10_ccdf"] - aic_cut),
    }

    # Quantifica picos discretos de cliques de coautoria na distribuição de graus.
    coreness = np.asarray(g.coreness(), dtype=np.int64)
    k_max_core = int(np.max(coreness))
    deg_counts = {int(k): int(np.sum(degs == k)) for k in ks}
    clique_spikes = {
        "k_23_autores": deg_counts.get(23, 0),
        "k_34_autores": deg_counts.get(34, 0),
        "k_42_autores": deg_counts.get(42, 0),
        "k_45_autores": deg_counts.get(45, 0),
        "num_vertices_k_core_maximo": int(np.sum(coreness == k_max_core)),
        "k_core_maximo": k_max_core,
        "grau_maximo_observado": int(np.max(degs)),
    }

    fit3 = fits["k_min_3"]
    power_law_data = {
        "criterio_ajuste_principal": (
            f"k_min = 3 (mediana da LCC; {fit3['num_vertices_cauda']} vértices = "
            f"{fit3['percentual_vertices_cauda']:.1f}% da cauda), complementado por k_min = 5 e cutoff exponencial"
        ),
        "ajustes": fits,
        "ajuste_cutoff_exponencial": cutoff_fit,
        "picos_cliques_coautoria": clique_spikes,
        "conclusao": (
            f"A rede não segue uma lei de potência pura: embora a cauda possua forte "
            f"heterogeneidade e cauda pesada (em k >= 3, gamma_CCDF = {fit3['gamma_ccdf']:.4f}, "
            f"R² = {fit3['r2']:.4f}, gamma_MLE = {fit3['gamma_mle']:.4f}), há truncamento finito em "
            f"k_máx = {clique_spikes['grau_maximo_observado']}, curvatura côncava bem modelada por "
            f"cutoff exponencial (R² = {r2_cut:.4f}, kappa ≈ {kappa_cutoff:.1f}, ΔAIC = "
            f"{cutoff_fit['delta_aic_vs_linear_puro_k3']:.1f}) e picos discretos nos graus 23, 34 e 42–45 "
            "causados por artigos multi-autores (incluindo a clique completa K_44 do 43-core)."
        ),
        "tempo_segundos": time.perf_counter() - t0,
    }
    return power_law_data, ks, pmf, ccdf


def evaluate_after_removal(g: ig.Graph, remove_set: set[int]) -> dict[str, Any]:
    """Avalia as métricas A (LCC), B (componentes), C (distância média) e D (isolados)."""
    n_orig = g.vcount()
    keep = [v for v in range(n_orig) if v not in remove_set]
    sub = g.induced_subgraph(keep)
    n_rem = sub.vcount()

    comps = sub.connected_components()
    lcc = comps.giant()
    lcc_size = lcc.vcount()
    num_comps = len(comps)
    dist_media_lcc = float(lcc.average_path_length(directed=False)) if lcc_size > 1 else 0.0
    num_isolados = sum(1 for d in sub.degree() if d == 0)
    frac_isolados = float(num_isolados / n_rem) if n_rem > 0 else 0.0

    res = {
        "metrica_A_tamanho_lcc": lcc_size,
        "S_fracao_original": float(lcc_size / n_orig),
        "S_fracao_restante": float(lcc_size / n_rem) if n_rem > 0 else 0.0,
        "metrica_B_num_componentes": num_comps,
        "metrica_C_distancia_media_lcc": dist_media_lcc,
        "num_nos_isolados": num_isolados,
        "metrica_D_fracao_isolados": frac_isolados,
    }
    del sub, lcc, comps
    return res


def _lcc_fraction_after_removal(g: ig.Graph, remove_set: set[int]) -> float:
    """Calcula rapidamente S = |V_LCC| / |V| para a curva progressiva 0%..5%."""
    n_orig = g.vcount()
    if not remove_set:
        return 1.0
    keep = [v for v in range(n_orig) if v not in remove_set]
    sub = g.induced_subgraph(keep)
    lcc_size = max(len(comp) for comp in sub.connected_components())
    del sub
    return float(lcc_size / n_orig)


def analyze_robustness(
    g: ig.Graph,
    t_reps: int = ROBUSTNESS_REPS,
    frac: float = REMOVAL_FRACTION,
    seed: int = SEED,
) -> dict[str, Any]:
    """Simula falhas aleatórias (T=30) vs ataques direcionados por degree e betweenness exato."""
    t0 = time.perf_counter()
    n = g.vcount()
    r = int(math.floor(frac * n))
    n_restante = n - r

    baseline = {
        "metrica_A_tamanho_lcc": n,
        "S_fracao_original": 1.0,
        "metrica_B_num_componentes": 1,
        "metrica_C_distancia_media_lcc": float(g.average_path_length(directed=False)),
        "num_nos_isolados": 0,
        "metrica_D_fracao_isolados": 0.0,
    }

    rng = np.random.default_rng(seed)
    perms = [rng.permutation(n) for _ in range(t_reps)]

    rand_A: list[float] = []
    rand_S: list[float] = []
    rand_B: list[float] = []
    rand_C: list[float] = []
    rand_D: list[float] = []
    rand_iso_counts: list[int] = []

    for i in range(t_reps):
        remove_set = set(perms[i][:r].tolist())
        metrics_i = evaluate_after_removal(g, remove_set)
        rand_A.append(float(metrics_i["metrica_A_tamanho_lcc"]))
        rand_S.append(metrics_i["S_fracao_original"])
        rand_B.append(float(metrics_i["metrica_B_num_componentes"]))
        rand_C.append(metrics_i["metrica_C_distancia_media_lcc"])
        rand_D.append(metrics_i["metrica_D_fracao_isolados"])
        rand_iso_counts.append(int(metrics_i["num_nos_isolados"]))
        if (i + 1) % 10 == 0:
            gc.collect()

    degrees = g.degree()
    t_betw_0 = time.perf_counter()
    betweenness = g.betweenness(directed=False)
    t_betw = time.perf_counter() - t_betw_0

    coreness = g.coreness()
    k_max_core = max(coreness)
    core_max_set = {idx for idx, c in enumerate(coreness) if c == k_max_core}
    core_34_set = {idx for idx, c in enumerate(coreness) if c == 34}

    ranking_deg = sorted(range(n), key=lambda v: (-degrees[v], v))
    ranking_betw = sorted(range(n), key=lambda v: (-betweenness[v], v))

    top_deg = ranking_deg[:r]
    top_betw = ranking_betw[:r]
    top_deg_set = set(top_deg)
    top_betw_set = set(top_betw)

    attack_deg = evaluate_after_removal(g, top_deg_set)
    attack_betw = evaluate_after_removal(g, top_betw_set)

    frac_steps = [0.00, 0.01, 0.02, 0.03, 0.04, 0.05]
    curve_data: list[dict[str, Any]] = []
    for f in frac_steps:
        k_rem = int(math.floor(f * n))
        s_rand_f = [
            _lcc_fraction_after_removal(g, set(perm[:k_rem].tolist()))
            for perm in perms
        ]
        s_deg_f = _lcc_fraction_after_removal(g, set(ranking_deg[:k_rem]))
        s_betw_f = _lcc_fraction_after_removal(g, set(ranking_betw[:k_rem]))
        curve_data.append(
            {
                "fracao_removida": f,
                "num_removidos": k_rem,
                "S_rand_media": float(np.mean(s_rand_f)),
                "S_rand_desvio_padrao": float(np.std(s_rand_f, ddof=1)) if k_rem > 0 else 0.0,
                "S_cent_degree": s_deg_f,
                "S_cent_betweenness": s_betw_f,
            }
        )

    del perms
    gc.collect()

    overlap = len(top_deg_set & top_betw_set)
    deg_in_kmax = len(top_deg_set & core_max_set)
    betw_in_kmax = len(top_betw_set & core_max_set)
    deg_in_34 = len(top_deg_set & core_34_set)
    betw_in_34 = len(top_betw_set & core_34_set)

    return {
        "parametros": {
            "fracao_remocao": frac,
            "r_removidos": r,
            "n_original": n,
            "n_restante": n_restante,
            "T_repeticoes_aleatorias": t_reps,
            "seed": seed,
            "tempo_betweenness_exato_segundos": t_betw,
        },
        "baseline_intacto": baseline,
        "remocao_aleatoria": {
            "metrica_A_tamanho_lcc": {
                **summarize_sample(rand_A, use_z=True),
                "amostras": [int(x) for x in rand_A],
            },
            "S_rand_fracao_original": {
                **summarize_sample(rand_S, use_z=True),
                "amostras": rand_S,
            },
            "metrica_B_num_componentes": {
                **summarize_sample(rand_B, use_z=True),
                "amostras": [int(x) for x in rand_B],
            },
            "metrica_C_distancia_media_lcc": {
                **summarize_sample(rand_C, use_z=True),
                "amostras": rand_C,
            },
            "metrica_D_fracao_isolados": {
                **summarize_sample(rand_D, use_z=True),
                "amostras": rand_D,
                "contagens_isolados": rand_iso_counts,
            },
        },
        "ataque_direcionado": {
            "degree_fixo": {
                **attack_deg,
                "grau_corte_top_r": degrees[top_deg[-1]],
                "vertices_no_k_core_maximo_removidos": deg_in_kmax,
                "vertices_no_34_core_removidos": deg_in_34,
                "top10_removidos": top_deg[:10],
            },
            "betweenness_exato_fixo": {
                **attack_betw,
                "betweenness_corte_top_r": float(betweenness[top_betw[-1]]),
                "vertices_no_k_core_maximo_removidos": betw_in_kmax,
                "vertices_no_34_core_removidos": betw_in_34,
                "top10_removidos": top_betw[:10],
            },
            "sobreposicao_rankings": {
                "intersecao_top_r": overlap,
                "percentual_intersecao": float(100.0 * overlap / r),
                "analise_comparativa": (
                    f"A sobreposição entre os top {r} vértices por degree e betweenness é de "
                    f"{overlap}/{r} ({100.0 * overlap / r:.1f}%). O ranking por degree consome "
                    f"{deg_in_kmax} nós do {k_max_core}-core (clique K_44) e {deg_in_34} nós do 34-core "
                    f"(reduzindo a LCC para {attack_deg['metrica_A_tamanho_lcc']} nós, S={100.0*attack_deg['S_fracao_original']:.2f}%), "
                    f"enquanto o ataque por betweenness atinge apenas {betw_in_kmax} nós do {k_max_core}-core "
                    f"e prioriza pontes estruturais entre grupos de pesquisa, derrubando a LCC para "
                    f"{attack_betw['metrica_A_tamanho_lcc']} nós (S={100.0*attack_betw['S_fracao_original']:.2f}%) "
                    f"e fragmentando a rede em {attack_betw['metrica_B_num_componentes']} componentes."
                ),
            },
        },
        "curva_progressiva_0_a_5_porcento": curve_data,
        "tempo_segundos": time.perf_counter() - t0,
    }


def _evaluate_model_ensemble(
    model_name: str,
    builder: Any,
    n_reps: int,
    seed_offset: int,
    seed: int = SEED,
) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray]]:
    """Executa um ensemble de grafos sintéticos e resume métricas estruturais + CCDF."""
    vs, es, k_avgs, k_maxs, ls, cs, transs, diams, tris = [], [], [], [], [], [], [], [], []
    all_degs: list[np.ndarray] = []

    for i in range(n_reps):
        random.seed(seed + seed_offset + i)
        gm = builder()
        comps = gm.connected_components()
        lcc_m = comps.giant()
        degs = np.asarray(gm.degree(), dtype=np.int64)
        all_degs.append(degs)

        vs.append(gm.vcount())
        es.append(gm.ecount())
        k_avgs.append((2.0 * gm.ecount()) / gm.vcount())
        k_maxs.append(int(np.max(degs)))
        ls.append(float(lcc_m.average_path_length(directed=False)))
        cs.append(float(gm.transitivity_avglocal_undirected(mode="zero")))
        transs.append(float(gm.transitivity_undirected()))
        diams.append(int(lcc_m.diameter(directed=False)))
        t_list = gm.list_triangles()
        tris.append(len(t_list))

        del t_list, gm, lcc_m, comps
        gc.collect()

    ks_m, _, ccdf_m = compute_ccdf_from_degrees(np.concatenate(all_degs))
    del all_degs
    gc.collect()

    summary = {
        "modelo": model_name,
        "n_realizacoes": n_reps,
        "num_vertices": {"media": float(np.mean(vs)), "desvio_padrao": float(np.std(vs, ddof=1))},
        "num_arestas": {"media": float(np.mean(es)), "desvio_padrao": float(np.std(es, ddof=1))},
        "grau_medio": {"media": float(np.mean(k_avgs)), "desvio_padrao": float(np.std(k_avgs, ddof=1))},
        "grau_maximo": {"media": float(np.mean(k_maxs)), "desvio_padrao": float(np.std(k_maxs, ddof=1))},
        "comprimento_medio_caminhos": {"media": float(np.mean(ls)), "desvio_padrao": float(np.std(ls, ddof=1))},
        "coeficiente_clusterizacao_medio": {"media": float(np.mean(cs)), "desvio_padrao": float(np.std(cs, ddof=1))},
        "transitividade_global": {"media": float(np.mean(transs)), "desvio_padrao": float(np.std(transs, ddof=1))},
        "diametro": {"media": float(np.mean(diams)), "desvio_padrao": float(np.std(diams, ddof=1))},
        "numero_triangulos": {"media": float(np.mean(tris)), "desvio_padrao": float(np.std(tris, ddof=1))},
    }
    return summary, (ks_m, ccdf_m)


def analyze_synthetic_models(
    g: ig.Graph,
    er_summary: dict[str, Any],
    er_ccdf: tuple[np.ndarray, np.ndarray],
    n_reps: int = N_MODEL_REPS,
    seed: int = SEED,
) -> tuple[dict[str, Any], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Compara a rede real (ca-GrQc LCC) contra modelos ER, Barabási-Albert (BA) e Watts-Strogatz (WS)."""
    t0 = time.perf_counter()
    n = g.vcount()
    m = g.ecount()
    degs_real = np.asarray(g.degree(), dtype=np.int64)
    ks_real, _, ccdf_real = compute_ccdf_from_degrees(degs_real)

    real_tris = g.list_triangles()
    real_summary = {
        "modelo": "Rede Real (ca-GrQc LCC)",
        "n_realizacoes": 1,
        "num_vertices": {"media": float(n), "desvio_padrao": 0.0},
        "num_arestas": {"media": float(m), "desvio_padrao": 0.0},
        "grau_medio": {"media": (2.0 * m) / n, "desvio_padrao": 0.0},
        "grau_maximo": {"media": float(np.max(degs_real)), "desvio_padrao": 0.0},
        "comprimento_medio_caminhos": {"media": float(g.average_path_length(directed=False)), "desvio_padrao": 0.0},
        "coeficiente_clusterizacao_medio": {"media": float(g.transitivity_avglocal_undirected(mode="zero")), "desvio_padrao": 0.0},
        "transitividade_global": {"media": float(g.transitivity_undirected()), "desvio_padrao": 0.0},
        "diametro": {"media": float(g.diameter(directed=False)), "desvio_padrao": 0.0},
        "numero_triangulos": {"media": float(len(real_tris)), "desvio_padrao": 0.0},
    }
    del real_tris

    ba_summary, ba_ccdf = _evaluate_model_ensemble(
        model_name=f"Barabási-Albert (BA, m={BA_M})",
        builder=lambda: ig.Graph.Barabasi(n=n, m=BA_M, directed=False),
        n_reps=n_reps,
        seed_offset=100,
        seed=seed,
    )
    ws_summary, ws_ccdf = _evaluate_model_ensemble(
        model_name=f"Watts-Strogatz (WS, nei={WS_NEI}, p={WS_P})",
        builder=lambda: ig.Graph.Watts_Strogatz(dim=1, size=n, nei=WS_NEI, p=WS_P),
        n_reps=n_reps,
        seed_offset=200,
        seed=seed,
    )

    models_data = {
        "real": real_summary,
        "erdos_renyi": er_summary,
        "barabasi_albert": ba_summary,
        "watts_strogatz": ws_summary,
        "sintese_comparativa": (
            "Nenhum dos três modelos isoladamente explica toda a topologia de ca-GrQc: "
            f"ER gera baixa clusterização (C ≈ {er_summary['coeficiente_clusterizacao_medio']['media']:.4f}) "
            f"e graus estreitos (k_máx ≈ {er_summary['grau_maximo']['media']:.1f}); "
            f"BA (m={BA_M}) captura cauda pesada e hubs (k_máx ≈ {ba_summary['grau_maximo']['media']:.1f}), "
            f"mas subestima drasticamente a clusterização (C ≈ {ba_summary['coeficiente_clusterizacao_medio']['media']:.4f} "
            f"vs {real_summary['coeficiente_clusterizacao_medio']['media']:.4f}) e encurta L; "
            f"WS (nei={WS_NEI}, p={WS_P}) aproxima a alta clusterização (C ≈ {ws_summary['coeficiente_clusterizacao_medio']['media']:.2f}) "
            f"e caminho curto (L ≈ {ws_summary['comprimento_medio_caminhos']['media']:.2f}), "
            f"porém não forma hubs (k_máx ≈ {ws_summary['grau_maximo']['media']:.1f} vs "
            f"{real_summary['grau_maximo']['media']:.0f})."
        ),
        "tempo_segundos": time.perf_counter() - t0,
    }
    ccdfs = {
        "Real": (ks_real, ccdf_real),
        "ER": er_ccdf,
        "BA": ba_ccdf,
        "WS": ws_ccdf,
    }
    return models_data, ccdfs


def plot_power_law(
    ks: np.ndarray,
    pmf: np.ndarray,
    ccdf: np.ndarray,
    pl_data: dict[str, Any],
    figures_dir: Path,
) -> dict[str, str]:
    """Gera gráfico de 2 painéis com P(k) e CCDF log-log (linear e cutoff exponencial)."""
    configure_webmedia_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.2))

    # Painel (a): PMF P(k) em escala log-log
    ax1.loglog(
        ks, pmf, "o", markersize=4.4, color="#1f77b4", alpha=0.85,
        markeredgecolor="#0f3d5e", markeredgewidth=0.4, label="PMF empírica P(k)",
    )
    idx_34 = int(np.argmin(np.abs(ks - 34)))
    ax1.annotate(
        "Picos de cliques\n(k=23, 34, 42–45)",
        xy=(float(ks[idx_34]), float(pmf[idx_34])),
        xytext=(5.5, 0.042),
        fontsize=8.3,
        color="#111827",
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#d62728", "alpha": 0.93},
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.0},
    )
    ax1.set_title("(a) Densidade empírica de graus P(k)")
    ax1.set_xlabel("Grau k (escala log)")
    ax1.set_ylabel("P(K = k) (escala log)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94)

    # Painel (b): CCDF P(K >= k) + retas lineares (k>=3, k>=5) + curva com cutoff exponencial
    ax2.loglog(
        ks, ccdf, "o", markersize=4.0, color="#1f77b4", alpha=0.80,
        markeredgecolor="#0f3d5e", markeredgewidth=0.4, label="CCDF empírica P(K ≥ k)",
    )

    fit3 = pl_data["ajustes"]["k_min_3"]
    k3 = ks[ks >= 3].astype(np.float64)
    y3 = 10.0 ** (fit3["intercepto_log10"] + fit3["inclinacao_ccdf"] * np.log10(k3))
    ax2.loglog(
        k3, y3, "--", linewidth=1.9, color="#d62728",
        label=f"Linear k ≥ 3: γ = {fit3['gamma_ccdf']:.2f} (R² = {fit3['r2']:.3f})",
    )

    fit5 = pl_data["ajustes"]["k_min_5"]
    k5 = ks[ks >= 5].astype(np.float64)
    y5 = 10.0 ** (fit5["intercepto_log10"] + fit5["inclinacao_ccdf"] * np.log10(k5))
    ax2.loglog(
        k5, y5, ":", linewidth=1.8, color="#2ca02c",
        label=f"Linear k ≥ 5: γ = {fit5['gamma_ccdf']:.2f} (R² = {fit5['r2']:.3f})",
    )

    cut = pl_data["ajuste_cutoff_exponencial"]
    y_cut = 10.0 ** (cut["intercepto_a"] + cut["inclinacao_b"] * np.log10(k3) + cut["coef_exponencial_c"] * k3)
    ax2.loglog(
        k3, y_cut, "-", linewidth=2.1, color="#111827",
        label=f"Cutoff exp. k ≥ 3 (R² = {cut['r2']:.3f})",
    )

    ax2.set_title("(b) CCDF log–log: Lei de Potência vs Cutoff")
    ax2.set_xlabel("Grau k (escala log)")
    ax2.set_ylabel("CCDF P(K ≥ k) (escala log)")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=8.0)

    fig.suptitle(
        "Análise de Lei de Potência e Cutoff Exponencial da Rede ca-GrQc (LCC)",
        y=0.98,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    saved = save_figure(fig, "part3_powerlaw", figures_dir)
    return {
        "png": saved["png"].relative_to(PROJECT_ROOT).as_posix(),
        "pdf": saved["pdf"].relative_to(PROJECT_ROOT).as_posix(),
    }


def plot_robustness_boxplots(
    rob_data: dict[str, Any],
    figures_dir: Path,
) -> dict[str, str]:
    """Gera grade 2x2 de boxplots (com média ± dp) para métricas A–D vs ataques 5%."""
    configure_webmedia_style()
    rand = rob_data["remocao_aleatoria"]
    atk_deg = rob_data["ataque_direcionado"]["degree_fixo"]
    atk_betw = rob_data["ataque_direcionado"]["betweenness_exato_fixo"]
    params = rob_data["parametros"]
    r = params["r_removidos"]
    n_rem = params["n_restante"]

    panels = [
        {
            "title": "(a) Métrica A: Tamanho relativo da LCC (%)",
            "ylabel": "Fração relativa S = |V_LCC| / |V| (%)",
            "samples": [100.0 * x for x in rand["S_rand_fracao_original"]["amostras"]],
            "mean": 100.0 * rand["S_rand_fracao_original"]["media"],
            "std": 100.0 * rand["S_rand_fracao_original"]["desvio_padrao"],
            "deg_val": 100.0 * atk_deg["S_fracao_original"],
            "betw_val": 100.0 * atk_betw["S_fracao_original"],
            "fmt": "{:.2f}%",
            "extra": f"({rand['metrica_A_tamanho_lcc']['media']:.0f} nós)",
        },
        {
            "title": "(b) Métrica B: Nº de componentes conexas",
            "ylabel": "Número de componentes",
            "samples": rand["metrica_B_num_componentes"]["amostras"],
            "mean": rand["metrica_B_num_componentes"]["media"],
            "std": rand["metrica_B_num_componentes"]["desvio_padrao"],
            "deg_val": atk_deg["metrica_B_num_componentes"],
            "betw_val": atk_betw["metrica_B_num_componentes"],
            "fmt": "{:.1f}",
            "extra": "",
        },
        {
            "title": "(c) Métrica C: Distância média na LCC",
            "ylabel": "Comprimento médio L (LCC)",
            "samples": rand["metrica_C_distancia_media_lcc"]["amostras"],
            "mean": rand["metrica_C_distancia_media_lcc"]["media"],
            "std": rand["metrica_C_distancia_media_lcc"]["desvio_padrao"],
            "deg_val": atk_deg["metrica_C_distancia_media_lcc"],
            "betw_val": atk_betw["metrica_C_distancia_media_lcc"],
            "fmt": "{:.3f}",
            "extra": "",
        },
        {
            "title": "(d) Métrica D: Fração de nós isolados (%)",
            "ylabel": f"Nós isolados nos {n_rem:,} restantes (%)".replace(",", "."),
            "samples": [100.0 * x for x in rand["metrica_D_fracao_isolados"]["amostras"]],
            "mean": 100.0 * rand["metrica_D_fracao_isolados"]["media"],
            "std": 100.0 * rand["metrica_D_fracao_isolados"]["desvio_padrao"],
            "deg_val": 100.0 * atk_deg["metrica_D_fracao_isolados"],
            "betw_val": 100.0 * atk_betw["metrica_D_fracao_isolados"],
            "fmt": "{:.2f}%",
            "extra": "",
        },
    ]

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.2))
    jitter_rng = np.random.default_rng(SEED)

    for ax, p in zip(axes.flat, panels):
        samples = np.asarray(p["samples"], dtype=np.float64)
        ax.boxplot(
            samples, positions=[1.0], widths=0.34, patch_artist=True, showfliers=False,
            boxprops={"facecolor": "#bfdbfe", "edgecolor": "#1d4ed8", "linewidth": 1.2},
            medianprops={"color": "#1e3a8a", "linewidth": 1.6},
            whiskerprops={"color": "#1d4ed8", "linewidth": 1.1},
            capprops={"color": "#1d4ed8", "linewidth": 1.1},
        )
        xs = 1.0 + jitter_rng.uniform(-0.08, 0.08, size=len(samples))
        ax.scatter(xs, samples, s=16, color="#2563eb", alpha=0.45, zorder=3)

        ax.errorbar(
            1.28, p["mean"], yerr=p["std"], fmt="D", color="#111827",
            markersize=6.5, elinewidth=1.6, capsize=4.5, zorder=5,
        )
        extra_line = f"\n{p['extra']}" if p["extra"] else ""
        mean_str = f"Média = {p['fmt'].format(p['mean'])}\n± {p['fmt'].format(p['std'])}{extra_line}"
        ax.text(
            1.35, p["mean"], mean_str, va="center", ha="left", fontsize=8.1, color="#111827",
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#9ca3af", "alpha": 0.92},
        )

        ax.axhline(p["deg_val"], color="#d97706", linestyle="--", linewidth=1.6, zorder=4)
        ax.axhline(p["betw_val"], color="#dc2626", linestyle="-.", linewidth=1.7, zorder=4)

        all_vals = np.concatenate([samples, [p["deg_val"], p["betw_val"], p["mean"] - p["std"], p["mean"] + p["std"]]])
        vmin, vmax = float(np.min(all_vals)), float(np.max(all_vals))
        span = max(vmax - vmin, 1e-6)
        ax.set_ylim(vmin - 0.14 * span, vmax + 0.16 * span)
        ax.set_xlim(0.65, 1.94)
        ax.set_xticks([1.0, 1.28])
        ax.set_xticklabels(["Boxplot (T=30)", "Média ± dp"], fontsize=9.0)
        ax.set_title(p["title"], fontsize=10.5)
        ax.set_ylabel(p["ylabel"], fontsize=9.5)

    legend_handles = [
        Line2D([0], [0], color="#1d4ed8", lw=6, alpha=0.35, label="Falha aleatória 5% (T=30, boxplots)"),
        Line2D([0], [0], marker="D", color="#111827", lw=1.5, markersize=6, label="Média ± Desvio Padrão (T=30)"),
        Line2D([0], [0], color="#d97706", linestyle="--", lw=1.7, label="Ataque direcionado 5%: Degree (fixo)"),
        Line2D([0], [0], color="#dc2626", linestyle="-.", lw=1.7, label="Ataque direcionado 5%: Betweenness exato (fixo)"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", ncol=2,
        bbox_to_anchor=(0.5, 0.955), frameon=True, framealpha=0.95, fontsize=8.8,
    )
    fig.suptitle(
        f"Robustez à Remoção de 5% dos Vértices (r = {r}): Métricas A–D",
        y=0.995,
        fontweight="bold",
        fontsize=12.0,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.89])
    saved = save_figure(fig, "part3_robustness_boxplots", figures_dir)
    return {
        "png": saved["png"].relative_to(PROJECT_ROOT).as_posix(),
        "pdf": saved["pdf"].relative_to(PROJECT_ROOT).as_posix(),
    }


def plot_robustness_compare(
    rob_data: dict[str, Any],
    figures_dir: Path,
) -> dict[str, str]:
    """Gera gráfico comparativo S_rand vs S_cent (curva progressiva 0%..5% e barras em 5%)."""
    configure_webmedia_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.2))
    r = rob_data["parametros"]["r_removidos"]

    curve = rob_data["curva_progressiva_0_a_5_porcento"]
    fracs = np.array([100.0 * row["fracao_removida"] for row in curve], dtype=np.float64)
    s_rand_m = np.array([100.0 * row["S_rand_media"] for row in curve], dtype=np.float64)
    s_rand_sd = np.array([100.0 * row["S_rand_desvio_padrao"] for row in curve], dtype=np.float64)
    s_deg = np.array([100.0 * row["S_cent_degree"] for row in curve], dtype=np.float64)
    s_betw = np.array([100.0 * row["S_cent_betweenness"] for row in curve], dtype=np.float64)

    ax1.fill_between(
        fracs, s_rand_m - s_rand_sd, s_rand_m + s_rand_sd,
        color="#2563eb", alpha=0.18, label="Aleatório (±1 dp, T=30)",
    )
    ax1.plot(fracs, s_rand_m, "o-", color="#1d4ed8", linewidth=2.0, markersize=5.5, label="S_rand (média, T=30)")
    ax1.plot(fracs, s_deg, "s--", color="#d97706", linewidth=2.0, markersize=5.5, label="S_cent (Degree fixo)")
    ax1.plot(fracs, s_betw, "^-.", color="#dc2626", linewidth=2.0, markersize=6.0, label="S_cent (Betweenness exato)")

    min_curve = float(min(np.min(s_rand_m - s_rand_sd), np.min(s_deg), np.min(s_betw)))
    ax1.set_title("(a) Degradação progressiva da LCC (0% a 5%)")
    ax1.set_xlabel("Fração de vértices removidos (%)")
    ax1.set_ylabel("Fração relativa da LCC S = |V_LCC| / |V| (%)")
    ax1.set_xticks(fracs)
    ax1.set_ylim(max(0.0, min_curve - 8.0), 102.5)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=8.2)

    rand_s = rob_data["remocao_aleatoria"]["S_rand_fracao_original"]
    rand_a = rob_data["remocao_aleatoria"]["metrica_A_tamanho_lcc"]
    rand_b = rob_data["remocao_aleatoria"]["metrica_B_num_componentes"]
    atk_deg = rob_data["ataque_direcionado"]["degree_fixo"]
    atk_betw = rob_data["ataque_direcionado"]["betweenness_exato_fixo"]

    labels = ["Falha aleatória\n(S_rand, T=30)", "Ataque Degree\n(S_cent, top 5%)", "Ataque Betweenness\n(S_cent, top 5%)"]
    vals = [
        100.0 * rand_s["media"],
        100.0 * atk_deg["S_fracao_original"],
        100.0 * atk_betw["S_fracao_original"],
    ]
    errs = [100.0 * rand_s["desvio_padrao"], 0.0, 0.0]
    bar_colors = ["#1d4ed8", "#d97706", "#dc2626"]
    annotations = [
        f"{vals[0]:.2f}%\n(LCC ≈ {rand_a['media']:.0f}; B ≈ {rand_b['media']:.1f})",
        f"{vals[1]:.2f}%\n(LCC = {atk_deg['metrica_A_tamanho_lcc']}; B = {atk_deg['metrica_B_num_componentes']})",
        f"{vals[2]:.2f}%\n(LCC = {atk_betw['metrica_A_tamanho_lcc']}; B = {atk_betw['metrica_B_num_componentes']})",
    ]

    x_pos = np.arange(len(labels))
    bars = ax2.bar(x_pos, vals, yerr=errs, width=0.52, color=bar_colors, alpha=0.88, edgecolor="#111827", capsize=4.5)
    for bar, err, text in zip(bars, errs, annotations):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + err + 1.4,
            text, ha="center", va="bottom", fontsize=7.8, color="#111827",
        )

    y_low = max(0.0, math.floor((min(vals) - 18.0) / 5.0) * 5.0)
    ax2.set_title(f"(b) Remoção de 5% (r = {r})")
    ax2.set_ylabel("Fração relativa da LCC S (%)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=8.6)
    ax2.set_xlim(-0.62, 2.58)
    ax2.set_ylim(y_low, 108.0)
    ax2.grid(False, axis="x")

    fig.suptitle(
        "Comparação de Robustez: Falhas Aleatórias (S_rand) vs Ataques Direcionados (S_cent)",
        y=0.98,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    saved = save_figure(fig, "part3_robustness_compare", figures_dir)
    return {
        "png": saved["png"].relative_to(PROJECT_ROOT).as_posix(),
        "pdf": saved["pdf"].relative_to(PROJECT_ROOT).as_posix(),
    }


def plot_models_comparison(
    models_data: dict[str, Any],
    ccdfs: dict[str, tuple[np.ndarray, np.ndarray]],
    figures_dir: Path,
) -> dict[str, str]:
    """Gera comparação entre Rede Real (ca-GrQc) e modelos ER, Barabási-Albert e Watts-Strogatz."""
    configure_webmedia_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.2))

    styles = {
        "Real": {"color": "#111827", "marker": "o", "ls": "-", "ms": 3.8, "label": "Rede Real (ca-GrQc LCC)"},
        "ER": {"color": "#1f77b4", "marker": "s", "ls": "--", "ms": 3.2, "label": "Erdős-Rényi (ER)"},
        "BA": {"color": "#d62728", "marker": "^", "ls": "-.", "ms": 3.4, "label": f"Barabási-Albert (BA, m={BA_M})"},
        "WS": {"color": "#2ca02c", "marker": "d", "ls": ":", "ms": 3.8, "label": f"Watts-Strogatz (WS, p={WS_P})"},
    }

    for key, st in styles.items():
        ks_m, ccdf_m = ccdfs[key]
        ax1.loglog(
            ks_m, ccdf_m, linestyle=st["ls"], marker=st["marker"], markersize=st["ms"],
            color=st["color"], linewidth=1.5, alpha=0.88, label=st["label"],
        )

    ax1.set_title("(a) CCDF P(K ≥ k): Rede Real vs Modelos")
    ax1.set_xlabel("Grau k (escala log)")
    ax1.set_ylabel("CCDF P(K ≥ k) (escala log)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=8.2)

    real_m = models_data["real"]
    metrics_keys = [
        ("comprimento_medio_caminhos", "Caminho médio L"),
        ("coeficiente_clusterizacao_medio", "Clusterização C"),
        ("grau_maximo", "Grau máximo k_máx"),
    ]
    model_keys = [
        ("erdos_renyi", "ER", "#1f77b4"),
        ("barabasi_albert", "BA", "#d62728"),
        ("watts_strogatz", "WS", "#2ca02c"),
    ]

    x = np.arange(len(metrics_keys))
    width = 0.25
    ax2.axhline(1.0, color="#111827", linestyle="--", linewidth=1.3, label="Rede Real (razão = 1,0)")

    all_ratios: list[float] = []
    for idx, (m_key, m_label, color) in enumerate(model_keys):
        ratios = [models_data[m_key][k]["media"] / real_m[k]["media"] for k, _ in metrics_keys]
        all_ratios.extend(ratios)
        bars = ax2.bar(
            x + (idx - 1) * width, ratios, width=width, color=color,
            alpha=0.86, edgecolor="#1f2937", linewidth=0.5, label=m_label,
        )
        for bar, r_val in zip(bars, ratios):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                r_val * 1.16,
                f"{r_val:.2f}×" if r_val >= 0.05 else f"{r_val:.3f}×",
                ha="center", va="bottom", fontsize=7.3, color="#111827",
            )

    min_r = min(all_ratios)
    max_r = max(all_ratios)
    ax2.set_yscale("log")
    ax2.set_ylim(max(1e-4, min_r * 0.45), max(16.0, max_r * 4.0))
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in metrics_keys], fontsize=9.0)
    ax2.set_ylabel("Razão Modelo / Rede Real (escala log)")
    ax2.set_title("(b) Comparação estrutural normalizada")
    ax2.grid(False, axis="x")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.2, ncol=2)

    fig.suptitle(
        "Item Extra — Rede Real (ca-GrQc LCC) vs Modelos Clássicos ER, BA e WS",
        y=0.98,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    saved = save_figure(fig, "part3_models_compare", figures_dir)
    return {
        "png": saved["png"].relative_to(PROJECT_ROOT).as_posix(),
        "pdf": saved["pdf"].relative_to(PROJECT_ROOT).as_posix(),
    }


def build_status_table(
    sw_data: dict[str, Any],
    pl_data: dict[str, Any],
    rob_data: dict[str, Any],
    models_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Constrói tabela de status das entregas da Parte III e Item Extra."""
    comp = sw_data["comparacao_manual"]
    fit3 = pl_data["ajustes"]["k_min_3"]
    cut = pl_data["ajuste_cutoff_exponencial"]
    ra_s = rob_data["remocao_aleatoria"]["S_rand_fracao_original"]
    ad = rob_data["ataque_direcionado"]["degree_fixo"]
    ab = rob_data["ataque_direcionado"]["betweenness_exato_fixo"]
    r = rob_data["parametros"]["r_removidos"]

    return [
        {
            "analise": "1. Propriedade Small-World (implementação manual)",
            "chave_json": "small_world",
            "valor_resumo": (
                f"lambda={comp['lambda_L_sobre_L_rand']:.3f}, "
                f"gamma={comp['gamma_C_sobre_C_rand']:.2f}x, "
                f"sigma_SW={comp['sigma_sw_manual']:.2f}"
            ),
            "computado": True,
            "status": "Computado",
            "justificativa": (
                f"Comparação manual sem nx.sigma/nx.omega contra M={sw_data['num_realizacoes_er']} "
                "grafos ER equivalentes."
            ),
        },
        {
            "analise": "2. Lei de Potência e Cutoff (PMF + CCDF log-log)",
            "chave_json": "power_law",
            "valor_resumo": (
                f"k>=3: gamma_CCDF={fit3['gamma_ccdf']:.4f} (R²={fit3['r2']:.4f}); "
                f"cutoff R²={cut['r2']:.4f}"
            ),
            "computado": True,
            "status": "Computado",
            "justificativa": "Inclui ajustes lineares para k_min in {1,3,5,10,15}, MLE e ajuste com cutoff exponencial.",
        },
        {
            "analise": f"3. Robustez — Falhas aleatórias 5% (T=30, r={r})",
            "chave_json": "robustez.remocao_aleatoria",
            "valor_resumo": (
                f"S_rand={100.0*ra_s['media']:.2f}%±{100.0*ra_s['desvio_padrao']:.2f}%, "
                f"B={rob_data['remocao_aleatoria']['metrica_B_num_componentes']['media']:.1f}, "
                f"L={rob_data['remocao_aleatoria']['metrica_C_distancia_media_lcc']['media']:.3f}"
            ),
            "computado": True,
            "status": "Computado",
            "justificativa": "T=30 repetições aleatórias com seed=42 medindo métricas A, B, C e D.",
        },
        {
            "analise": f"4. Robustez — Ataque direcionado 5% (Degree e Betweenness exato, r={r})",
            "chave_json": "robustez.ataque_direcionado",
            "valor_resumo": (
                f"Degree S={100.0*ad['S_fracao_original']:.2f}% (B={ad['metrica_B_num_componentes']}); "
                f"Betweenness S={100.0*ab['S_fracao_original']:.2f}% (B={ab['metrica_B_num_componentes']})"
            ),
            "computado": True,
            "status": "Computado",
            "justificativa": "Ranking fixo top r por degree e betweenness exato no igraph + curva 0%..5%.",
        },
        {
            "analise": "Extra. Comparação com modelos ER, Barabási-Albert e Watts-Strogatz",
            "chave_json": "comparacao_modelos_extra",
            "valor_resumo": (
                f"ER (L={models_data['erdos_renyi']['comprimento_medio_caminhos']['media']:.2f}, "
                f"C={models_data['erdos_renyi']['coeficiente_clusterizacao_medio']['media']:.4f}); "
                f"BA (L={models_data['barabasi_albert']['comprimento_medio_caminhos']['media']:.2f}, "
                f"C={models_data['barabasi_albert']['coeficiente_clusterizacao_medio']['media']:.4f}); "
                f"WS (L={models_data['watts_strogatz']['comprimento_medio_caminhos']['media']:.2f}, "
                f"C={models_data['watts_strogatz']['coeficiente_clusterizacao_medio']['media']:.4f})"
            ),
            "computado": True,
            "status": "Computado",
            "justificativa": f"Ensembles equivalentes em vértices (M={N_ER_REPS} ER; M={N_MODEL_REPS} BA m={BA_M} e WS nei={WS_NEI}, p={WS_P}).",
        },
    ]


def main() -> None:
    """Executa todas as análises avançadas da Parte III e gera figuras e JSON."""
    set_seed(SEED)
    t_total = time.perf_counter()

    print("[1/5] Carregando LCC tratada do ca-GrQc no python-igraph...")
    g = load_lcc_graph(LCC_CSV_PATH)
    print(f"  -> LCC carregada: |V|={g.vcount()}, |E|={g.ecount()}")

    print("[2/5] Executando análise Small-World manual (M=30 redes ER equivalentes)...")
    sw_data, er_summary, er_ccdf = analyze_small_world_and_er(g, n_er=N_ER_REPS, seed=SEED)
    comp = sw_data["comparacao_manual"]
    print(
        f"  -> L(G)={sw_data['rede_real']['L_real']:.4f}, L_rand={sw_data['redes_aleatorias_er']['L_random']['media']:.4f} "
        f"| C(G)={sw_data['rede_real']['C_real']:.4f}, C_rand={sw_data['redes_aleatorias_er']['C_random']['media']:.5f} "
        f"| σ_SW={comp['sigma_sw_manual']:.2f}"
    )

    print("[3/5] Analisando Lei de Potência, CCDF log-log e cutoff exponencial...")
    pl_data, ks, pmf, ccdf = analyze_power_law(g)
    fit3 = pl_data["ajustes"]["k_min_3"]
    cut = pl_data["ajuste_cutoff_exponencial"]
    print(
        f"  -> k >= 3: γ_CCDF={fit3['gamma_ccdf']:.4f} (R²={fit3['r2']:.4f}, γ_MLE={fit3['gamma_mle']:.4f}) | "
        f"Cutoff R²={cut['r2']:.4f} (κ={cut['escala_cutoff_kappa']:.1f})"
    )

    print("[4/5] Simulando robustez (T=30 falhas aleatórias 5% vs ataque degree/betweenness)...")
    rob_data = analyze_robustness(g, t_reps=ROBUSTNESS_REPS, frac=REMOVAL_FRACTION, seed=SEED)
    ra_s = rob_data["remocao_aleatoria"]["S_rand_fracao_original"]
    ra_a = rob_data["remocao_aleatoria"]["metrica_A_tamanho_lcc"]
    ad = rob_data["ataque_direcionado"]["degree_fixo"]
    ab = rob_data["ataque_direcionado"]["betweenness_exato_fixo"]
    print(
        f"  -> Aleatório: S={100*ra_s['media']:.2f}%±{100*ra_s['desvio_padrao']:.2f}% (LCC={ra_a['media']:.1f}) | "
        f"Degree: S={100*ad['S_fracao_original']:.2f}% (LCC={ad['metrica_A_tamanho_lcc']}, B={ad['metrica_B_num_componentes']}) | "
        f"Betweenness: S={100*ab['S_fracao_original']:.2f}% (LCC={ab['metrica_A_tamanho_lcc']}, B={ab['metrica_B_num_componentes']})"
    )

    print("[5/5] Comparando com modelos clássicos (ER, BA, WS), gerando figuras e salvando JSON...")
    models_data, ccdfs = analyze_synthetic_models(
        g, er_summary=er_summary, er_ccdf=er_ccdf, n_reps=N_MODEL_REPS, seed=SEED
    )

    fig_pl = plot_power_law(ks, pmf, ccdf, pl_data, FIGURES_DIR)
    fig_box = plot_robustness_boxplots(rob_data, FIGURES_DIR)
    fig_cmp = plot_robustness_compare(rob_data, FIGURES_DIR)
    fig_mod = plot_models_comparison(models_data, ccdfs, FIGURES_DIR)

    payload = {
        "metadata": {
            "seed": SEED,
            "codigo_matricula_grafo": "G43",
            "dataset": "ca-GrQc (LCC)",
            "arquivo_entrada": LCC_CSV_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "biblioteca_principal": f"python-igraph {ig.__version__}",
            "tempo_total_segundos": time.perf_counter() - t_total,
        },
        "small_world": sw_data,
        "power_law": pl_data,
        "robustez": rob_data,
        "comparacao_modelos_extra": models_data,
        "figuras_geradas": {
            "power_law": fig_pl,
            "robustness_boxplots": fig_box,
            "robustness_compare": fig_cmp,
            "models_compare": fig_mod,
        },
        "tabela_status": build_status_table(sw_data, pl_data, rob_data, models_data),
    }

    METRICS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_OUTPUT_PATH.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    del g, ccdfs
    gc.collect()

    print(f"  -> JSON salvo em: {METRICS_OUTPUT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    print("  -> Figuras salvas em results/figures/part3_*.{png,pdf}")


if __name__ == "__main__":
    main()
