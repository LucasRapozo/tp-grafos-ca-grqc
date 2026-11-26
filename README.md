# Análise Estrutural, Algorítmica e de Redes Complexas — SNAP `ca-GrQc` (`G43`)

Trabalho Prático da disciplina **MATA53 — Teoria dos Grafos** (Departamento de Ciência da Computação — Instituto de Computação — Universidade Federal da Bahia, **UFBA**), ministrada pelo Prof. Bruno Pereira dos Santos.

- **Autor:** Lucas Pereira Rapozo (Matrícula: `224215942`)
- **Contato:** lucaspereirarapozo@gmail.com
- **Repositório GitHub:** https://github.com/lucasrapozo/tp-grafos-ca-grqc
- **Relatório Científico Final (WebMedia LaTeX):** [`224215942.pdf`](224215942.pdf) (cópia espelho em [`report/224215942.pdf`](report/224215942.pdf))

---

## 1. Determinação do Grafo ($f(M)$) e Descrição do Dataset

A seleção determinística do grafo no catálogo da disciplina utiliza:

$$f(M) = \big((\text{soma dos dígitos de } M) \times (\text{últimos 2 dígitos de } M + 1)\big) \bmod 129$$

(adotando-se $129$ se o resto modular for igual a $0$). Para $M = 224215942$:

- **Soma dos dígitos:** $2 + 2 + 4 + 2 + 1 + 5 + 9 + 4 + 2 = 31$
- **Últimos dois dígitos $+ 1$:** $42 + 1 = 43$
- **Cálculo:** $31 \times 43 = 1.333 = 10 \times 129 + 43 \implies f(224215942) = \mathbf{43} \implies \textbf{Grafo G43}$

Na planilha `ANALISANDO-SNAP-DATASET`, o índice **G43** corresponde à rede **`ca-GrQc`** (*General Relativity and Quantum Cosmology collaboration network*), obtida do repositório SNAP (<https://snap.stanford.edu/data/ca-GrQc.html>).

### Sobre o dataset `ca-GrQc` e o pré-processamento
O grafo representa colaborações científicas em artigos submetidos à categoria *General Relativity and Quantum Cosmology* do *arXiv* entre janeiro de 1993 e abril de 2003 (124 meses). Vértices representam autores e uma aresta não direcionada $\{u, v\}$ indica coautoria em pelo menos um artigo.

O arquivo bruto [`data/raw/CA-GrQc.txt`](data/raw/CA-GrQc.txt) (`351.704` bytes, texto puro TSV com `4` linhas de cabeçalho `#`) registra `28.980` linhas direcionadas. Ao convertê-lo para **grafo simples não direcionado** em [`src/01_preprocess.py`](src/01_preprocess.py):
- Foram removidos **`12` auto-loops** (`6` deles em vértices da maior componente conexa) e deduplicados **`14.484` pares bidirecionais** (`0` duplicatas direcionadas exatas);
- Resultaram **`14.484` arestas simples** em $G_{\text{full}}$ e **`13.422` arestas simples** na LCC — explicando exatamente a diferença em relação aos valores exibidos no portal do SNAP (`14.496` e `13.428` arestas, que contabilizam os `12` e `6` auto-loops, respectivamente);
- O vértice original **`12295`**, cuja única ocorrência bruta era um auto-loop, permaneceu em $G_{\text{full}}$ como o único **vértice isolado** (grau `0`).

| Estágio / Arquivo | Vértices ($|V|$) | Arestas ($|E|$) | Comp. Conexas | Grau mín./máx. | Grau médio ($\langle k \rangle$) | Densidade |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| Bruto ([`CA-GrQc.txt`](data/raw/CA-GrQc.txt)) | 5.242 | 28.980 | — | — | — | — |
| Completo ([`graph_full.csv`](data/processed/graph_full.csv)) | 5.242 | 14.484 | 355 | 0 / 81 | 5,5261 | 0,001054 |
| LCC ([`graph_lcc.csv`](data/processed/graph_lcc.csv)) | 4.158 | 13.422 | 1 | 1 / 81 | 6,4560 | 0,001553 |
| Subgrafo ([`graph_sub400.csv`](data/processed/graph_sub400.csv)) | 400 | 931 | 1 | 1 / 30 | 4,6550 | 0,011667 |

---

## 2. Estrutura do Repositório

```text
tp-grafos-ca-grqc/
├── data/
│   ├── raw/
│   │   └── CA-GrQc.txt                  # Arquivo bruto SNAP ca-GrQc (TSV)
│   └── processed/
│       ├── graph_full.csv               # Grafo completo simples (5.242 V, 14.484 E)
│       ├── graph_lcc.csv                # Maior componente conexa (4.158 V, 13.422 E)
│       ├── graph_sub400.csv             # Subgrafo conexo BFS (400 V, 931 E, seed=42)
│       └── node_mappings.json           # Mapeamento completo entre IDs originais e reindexados
├── src/
│   ├── 01_preprocess.py                 # Limpeza, grafo completo, LCC e amostragem BFS (seed=42)
│   ├── 02_structural.py                 # Parte I: métricas exatas (python-igraph) e figuras
│   ├── 03_algorithms.py                 # Parte II: 9 algoritmos em Python puro + benchmarks IC 95%
│   └── 04_advanced.py                   # Parte III: Small-World manual, Power-Law/Cutoff, Robustez e Modelos
├── notebooks/
│   └── analise_completa.ipynb           # Notebook consolidado executável ponta a ponta
├── results/
│   ├── metrics/
│   │   ├── preprocess.json              # Fonte única de verdade do pré-processamento
│   │   ├── part1_structural.json        # Métricas estruturais exatas (G_full e LCC)
│   │   ├── part2_benchmarks.json        # Tempos, IC 95% e validação cruzada da Parte II
│   │   └── part3_advanced.json          # Resultados de Small-World, Power-Law, Robustez e Extra
│   └── figures/                         # 7 pares de figuras vetoriais (.pdf) e raster (.png 300 DPI)
├── report/
│   ├── main.tex                         # Artigo científico no padrão WebMedia
│   ├── references.bib                   # Referências BibTeX
│   ├── webmedia.cls                     # Classe oficial do template WebMedia
│   └── 224215942.pdf                    # Cópia compilada do relatório
├── 224215942.pdf                        # Entrega final do artigo na raiz do projeto
├── requirements.txt                     # Dependências Python fixadas
└── README.md                            # Documentação principal
```

---

## 3. Instalação e Reprodução Completa (WSL + LaTeX)

O projeto utiliza um ambiente virtual Python dedicado no **WSL** (`.venv`) com `seed = 42` em todas as etapas estocásticas.

### 3.1. Configuração do ambiente `.venv` no WSL
```bash
wsl python3 -m venv .venv
wsl .venv/bin/python3 -m pip install --upgrade pip
wsl .venv/bin/python3 -m pip install -r requirements.txt
```

### 3.2. Execução sequencial do pipeline Python (`seed = 42`)
```bash
wsl .venv/bin/python3 src/01_preprocess.py
wsl .venv/bin/python3 src/02_structural.py
wsl .venv/bin/python3 src/03_algorithms.py
wsl .venv/bin/python3 src/04_advanced.py
```

Para reexecutar o notebook consolidado de ponta a ponta:
```bash
wsl .venv/bin/python3 -m jupyter nbconvert --to notebook --execute --inplace notebooks/analise_completa.ipynb
```

### 3.3. Compilação do artigo WebMedia em LaTeX
No diretório `report/`, com MiKTeX ou TeX Live instalado:
```powershell
cd report
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
Copy-Item main.pdf ..\224215942.pdf -Force
Copy-Item main.pdf 224215942.pdf -Force
```

---

## 4. Síntese dos Resultados Obtidos (`results/metrics/*.json`)

### 4.1. Parte I — Análise Estrutural ([`part1_structural.json`](results/metrics/part1_structural.json))
- **Grafo Completo ($G_{\text{full}}$):** `5.242` vértices, `14.484` arestas, densidade `0,001054`, grau mín./med./médio/máx. `0 / 3,0 / 5,5261 / 81`, `355` componentes conexas (`177` díades, `98` tríades, `1` isolado), clusterização média $C_{\text{zero}} = 0{,}529636$ (`C_nan = 0,686536`), transitividade global `0,629842` e `48.260` triângulos.
- **Maior Componente Conexa (LCC):** `4.158` vértices (`79,32%`), `13.422` arestas (`92,67%`), densidade `0,001553`, grau médio `6,4560`, diâmetro exato `17`, raio `9`, caminho médio $L = 6{,}049380$, $C_{\text{zero}} = 0{,}556878$ (`C_nan = 0,664800`), transitividade `0,628894` e `47.779` triângulos.
- **Núcleo denso (*43-core*):** forma uma **clique completa exata $K_{44}$** (`44` vértices = `1,06%` da LCC, `946` arestas = `7,05%`, densidade `1,0000`) que concentra **`13.244` triângulos (`27,72%`)**; secundariamente, o *34-core* forma outra clique completa $K_{35}$ (`35` V, `595` E).

| Distribuição de Graus (LCC) | Ego-networks: Hub (`3.347`) vs. Broker (`2.128`) |
| :---: | :---: |
| ![Distribuição de graus](results/figures/part1_degree_dist.png) | ![Ego-networks comparativas](results/figures/graph_viz.png) |

### 4.2. Parte II — Algoritmos Clássicos e Benchmarks ([`part2_benchmarks.json`](results/metrics/part2_benchmarks.json))
Origens fixas em $s = 3.347$ (ID original `21012`) na LCC e $s = 80$ (ID original `5547`) no `sub400`, com **11/11 testes internos de sanidade aprovados**:

| Algoritmo | Escopo | Complexidade | $n$ (IC) | Média (ms) | DP (ms) | IC 95% (ms) | Resultado principal |
| :--- | :---: | :--- | :---: | ---: | ---: | :---: | :--- |
| BFS | LCC | $O(\|V\|+\|E\|)$ | 30 ($Z$) | 2,343 | 0,900 | [2,021; 2,665] | 4.158 alc., dist. máx. 10 |
| Eulerianidade | LCC | $O(\|V\|+\|E\|)$ | 30 ($Z$) | 3,797 | 1,502 | [3,260; 4,335] | Não Euleriano (2.230 ímp.) |
| DFS iterativa | LCC | $O(\|V\|+\|E\|)$ | 30 ($Z$) | 5,703 | 2,076 | [4,960; 6,445] | 4.158 visitados |
| Dijkstra ($w=1$) | LCC | $O((\|V\|+\|E\|)\log \|V\|)$ | 30 ($Z$) | 8,753 | 5,574 | [6,758; 10,748] | 100% idêntico ao BFS |
| Tarjan (Pontes/Artic.) | LCC | $O(\|V\|+\|E\|)$ | 30 ($Z$) | 10,224 | 2,290 | [9,405; 11,043] | 788 pontes; 701 artic. |
| Kruskal (AGM) | LCC | $O(\|E\|\log \|E\|)$ | 30 ($Z$) | 11,858 | 1,568 | [11,297; 12,419] | 4.157 arestas, peso 4.157 |
| Prim (AGM) | LCC | $O((\|V\|+\|E\|)\log \|V\|)$ | 30 ($Z$) | 16,850 | 2,415 | [15,986; 17,715] | 4.157 arestas, peso 4.157 |
| Bellman-Ford (canônico) | `sub400` | $O(\|V\|\cdot\|E\|)$ | 30 ($Z$) | 84,815 | 17,643 | [78,502; 91,129] | 399 it., 0 ciclos neg. |
| Floyd-Warshall | `sub400` | $O(\|V\|^3)$ | 10 ($t$) | 1.929,578 | 290,083 | [1.722,065; 2.137,090] | diâm. 7, $L_{\text{sub}} = 4{,}5725$ |

- **Bellman-Ford *early-stop*:** convergiu em `5` iterações em `1,164 ± 0,197 ms` (aceleração de **`72,89×`**).
- **Validação cruzada AGM com pesos derivados $w(u,v) = \deg_{\text{LCC}}(u)+\deg_{\text{LCC}}(v)$:** Prim e Kruskal convergiram exatamente para o peso total **`60.626`**.

![Benchmarks de tempo dos algoritmos da Parte II](results/figures/part2_times.png)

### 4.3. Parte III — Redes Complexas e Modelos Clássicos ([`part3_advanced.json`](results/metrics/part3_advanced.json))
1. **Small-World (cálculo manual contra $M=30$ redes ER):** $L(G) = 6{,}0494$ vs. $L_{\text{random}} = 4{,}6789 \pm 0{,}0035$ ($\lambda = 1{,}293$); $C(G) = 0{,}5569$ vs. $C_{\text{random}} = 0{,}00151 \pm 0{,}00026$ ($\gamma_{\text{SW}} = 368{,}06$) $\implies$ **$\sigma_{\text{SW}} = 284{,}67 \gg 1$**.
2. **Lei de Potência e *Cutoff*:** ajuste linear na CCDF em $k \ge 3$ resulta em $\hat{\gamma}_{\text{CCDF}} = 3{,}1349$ ($R^2 = 0{,}8839$, $\hat{\gamma}_{\text{MLE}} = 2{,}0417$), mas o modelo com **corte exponencial** alcança **$R^2 = 0{,}9905$** ($\kappa \approx 13{,}50$, $\Delta\text{AIC} = 155{,}70$) devido a limitações finitas ($k_{\max} = 81$) e picos discretos de cliques ($k = 23, 34, 42, 45$).
3. **Robustez ($r = 207$ vértices removidos, $5\%$):**
   - **Falha aleatória ($T=30$):** $S_{\text{rand}} = 92{,}85\% \pm 0{,}41\%$ (`3.860,7 ± 17,1` nós), $B = 49{,}8$, $L_{\text{LCC}}' = 6{,}112$, $f_{\text{iso}} = 0{,}79\%$.
   - **Ataque por *Degree* fixo:** $S_{\text{cent}} = 88{,}24\%$ (`3.669` nós), $B = 121$, $L_{\text{LCC}}' = 7{,}193$, $f_{\text{iso}} = 1{,}85\%$ (`73` isolados).
   - **Ataque por *Betweenness* exato:** $S_{\text{cent}} = \mathbf{74{,}46\%}$ (`3.096` nós), $B = \mathbf{334}$, $L_{\text{LCC}}' = \mathbf{9{,}788}$, $f_{\text{iso}} = \mathbf{4{,}99\%}$ (`197` isolados).
4. **Descoberta principal:** apenas **`66/207` (`31,9%`)** de interseção entre o top 5% por *degree* e *betweenness* — o ranking de grau concentra-se em cliques fechadas ($K_{44}$ e $K_{35}$), enquanto o *betweenness* atinge os pesquisadores-ponte entre grupos científicos.
5. **Item Extra (Modelos Clássicos, $n = 4.158$):** ER ($L = 4{,}68, C = 0{,}0015, k_{\max} = 17{,}9$), BA ($m=3$: $L = 4{,}14, C = 0{,}0070, k_{\max} = 140{,}2$) e WS ($\text{nei}=3, p=0{,}05$: $L = 7{,}72, C = 0{,}4459, k_{\max} = 9{,}6$).

| Lei de Potência e *Cutoff* | Boxplots de Robustez (Métricas A–D) |
| :---: | :---: |
| ![Power Law e Cutoff](results/figures/part3_powerlaw.png) | ![Boxplots de Robustez](results/figures/part3_robustness_boxplots.png) |

| Falha Aleatória vs. Ataque Direcionado | Comparação com Modelos Clássicos (ER, BA, WS) |
| :---: | :---: |
| ![Comparação de Robustez](results/figures/part3_robustness_compare.png) | ![Modelos Clássicos](results/figures/part3_models_compare.png) |
