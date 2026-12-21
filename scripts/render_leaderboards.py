"""Render the leaderboards of fev-bench and fev-text as HTML fragments, from the results files in `benchmarks/`.

The benchmark pages of the docs (`docs/benchmarks/`) load these fragments when they open, so the leaderboards follow
`main` in every docs version (`.github/workflows/leaderboards.yml` publishes them on every change to `benchmarks/`).

    python scripts/render_leaderboards.py --out-dir leaderboards/
"""

import argparse
import sys
from pathlib import Path

import markdown
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parent.parent
FEV_TEXT = REPO / "benchmarks" / "fev_text"
sys.path.append(str(FEV_TEXT / "scripts"))


def _table(df: pd.DataFrame) -> str:
    header = "| " + " | ".join(df.columns) + " |\n|" + "|".join("---" for _ in df.columns) + "|\n"
    return header + "".join("| " + " | ".join(str(v) for v in row) + " |\n" for row in df.itertuples(index=False))


def _tabs(tables: dict[str, str]) -> str:
    """Tabs of tables as Material for MkDocs renders them (pymdownx.tabbed)."""
    text = "\n".join(
        f'=== "{name}"\n\n' + "".join(f"    {line}\n" for line in table.splitlines()) for name, table in tables.items()
    )
    return markdown.markdown(
        text,
        extensions=["tables", "pymdownx.superfences", "pymdownx.tabbed"],
        extension_configs={"pymdownx.tabbed": {"alternate_style": True}},
    )


# Submitted metadata ends up in the docs as HTML, so no character of it may act as Markdown or HTML.
_SPECIAL = set("\\`*_[]()<>&|!#\"'{}")


def _text(value) -> str:
    return "".join(f"&#{ord(c)};" if c in _SPECIAL else c for c in str(value))


def _link(name, url) -> str:
    if not str(url).startswith(("https://", "http://")):
        return _text(name)  # no link to anything but a web page
    return f'<a href="{_text(url)}">{_text(name)}</a>'


def _fmt(x: float, digits: int = 1) -> str:
    return "—" if pd.isna(x) else f"{x:.{digits}f}"


def fev_bench() -> str:
    from fev_bench_metadata import hidden_model_names, load_model_metadata
    from generate_fev_bench_figures import DEFAULT_RESULTS_DIR, compute_leaderboard, load_summaries

    summaries = load_summaries(DEFAULT_RESULTS_DIR)
    summaries = summaries[~summaries["model_name"].isin(hidden_model_names())]
    meta = load_model_metadata()
    tables = {}
    for metric, label in [("SQL", "Probabilistic forecast (SQL)"), ("MASE", "Point forecast (MASE)")]:
        lb = compute_leaderboard(summaries, metric)
        rows = pd.DataFrame(
            {
                "Model": [_link(meta[m]["display_name"], meta[m]["url"]) for m in lb["model_name"]],
                "Organization": [_text(meta[m]["organization"]) for m in lb["model_name"]],
                "Type": [_text(meta[m]["model_type"]) for m in lb["model_name"]],
                "Win rate (%)": lb["win_rate"].map(_fmt),
                "Skill score (%)": lb["skill_score"].map(_fmt),
                "Median runtime per 100 series (s)": lb["median_e2e_time_s_per100"].map(_fmt),
            }
        )
        tables[label] = _table(rows)
    return _tabs(tables)


def fev_text() -> str:
    from leaderboard import compute_leaderboard

    meta = {k: v for k, v in yaml.safe_load((FEV_TEXT / "models.yaml").read_text()).items() if not v.get("hidden")}
    items, summaries, name_to_key = [], [], {}
    for key in meta:
        items.append(pd.read_csv(FEV_TEXT / "results" / f"{key}_items.csv"))
        summary = pd.read_csv(FEV_TEXT / "results" / f"{key}.csv")
        summaries.append(summary)
        name_to_key[summary["model_name"].iloc[0]] = key
    items, summaries = pd.concat(items), pd.concat(summaries)
    tables = {}
    for metric, label in [("MQL", "Probabilistic forecast (MQL)"), ("MAE", "Point forecast (MAE)")]:
        lb = compute_leaderboard(items, metric_column=metric, summaries=summaries)
        m = [meta[name_to_key[name]] for name in lb.index]
        rows = pd.DataFrame(
            {
                "Model": [_link(x["display_name"], x["url"]) for x in m],
                "Organization": [_text(x["organization"]) for x in m],
                "Win rate (%)": (100 * lb["win_rate"]).map(_fmt).to_numpy(),
                "Skill score (%)": (100 * lb["skill_score"]).map(_fmt).to_numpy(),
                "Mean runtime per 100 items (s)": lb["mean_e2e_time_s_per100"].map(lambda x: _fmt(x, 0)).to_numpy(),
            }
        )
        tables[label] = _table(rows)
    return _tabs(tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, render in {"fev-bench": fev_bench, "fev-text": fev_text}.items():
        (args.out_dir / f"{name}.html").write_text(render())
        print(f"Wrote {args.out_dir / name}.html")


if __name__ == "__main__":
    main()
