"""Utilitários de padronização visual e exportação de gráficos para o relatório WebMedia."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def configure_webmedia_style() -> None:
    """Configura estilo tipográfico e visual compatível com o template WebMedia (sigconf)."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9.5,
            "figure.titlesize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def save_figure(
    fig: plt.Figure,
    filename_stem: str,
    figures_dir: Path,
    dpi: int = 300,
) -> dict[str, Path]:
    """Salva figura em formatos vetorial (.pdf) e raster (.png 300 DPI) com corte justo."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = figures_dir / f"{filename_stem}.pdf"
    png_path = figures_dir / f"{filename_stem}.png"

    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    return {"pdf": pdf_path, "png": png_path}
