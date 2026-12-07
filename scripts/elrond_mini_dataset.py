#!/usr/bin/env python3
"""
Generate the specialist SFT dataset (`elrond_mini_sft.jsonl`) and imatrix
calibration corpus (`calib_elrond_mini.txt`) for Elrond-mini-test-llm
(LFM2.5-2.6B) across 11 technical and scientific publishing domains.
"""

import argparse
import json
from pathlib import Path

SYSTEM_PROMPT = (
    "You are Elrond-mini, a concise technical and scientific publishing "
    "specialist fluent in R, Python, HTML, CSS, Markdown, TypeScript, Quarto, "
    "R Markdown, Jupyter Notebooks, RTF, and IMRaD scientific writing."
)


def _sample_ipynb() -> str:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12.0"},
        },
        "cells": [
            {
                "cell_type": "markdown",
                "id": "hdr-1",
                "metadata": {},
                "source": ["# Exploratory Summary\n", "Compute mean and SD."],
            },
            {
                "cell_type": "code",
                "id": "code-1",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import numpy as np\n",
                    "x = np.array([12.4, 14.1, 13.8, 15.0])\n",
                    "print(f'mean={x.mean():.2f}, sd={x.std(ddof=1):.2f}')",
                ],
            },
        ],
    }
    return json.dumps(nb, indent=2)


def _sample_rtf() -> str:
    return (
        r"{\rtf1\ansi\deff0"
        r"{\fonttbl{\f0\froman Times New Roman;}{\f1\fmodern Courier New;}}"
        r"\pard\sa120\b Results Summary\b0\par "
        r"\pard\sa120 The linear mixed-effects model converged with "
        r"{\i p} < 0.001 (\f1 R^2 = 0.84\f0).\par}"
    )


def build_samples() -> list[dict]:
    ipynb_str = _sample_ipynb()
    rtf_str = _sample_rtf()

    # Sanity-check structured formats before emitting.
    parsed_nb = json.loads(ipynb_str)
    assert parsed_nb["nbformat"] == 4 and len(parsed_nb["cells"]) == 2
    assert rtf_str.startswith(r"{\rtf1") and rtf_str.count("{") == rtf_str.count("}")

    pairs = [
        (
            "r",
            "Write an R function using dplyr to summarize mean and SD of `value` by `group`.",
            "```r\nlibrary(dplyr)\n\nsummarize_groups <- function(df) {\n"
            "  df |>\n    group_by(group) |>\n"
            "    summarise(\n      n = n(),\n"
            "      mean_val = mean(value, na.rm = TRUE),\n"
            "      sd_val = sd(value, na.rm = TRUE),\n"
            "      .groups = \"drop\"\n    )\n}\n```",
        ),
        (
            "r",
            "Fit a linear model in R predicting `mpg` from `wt` and `hp` and extract R-squared.",
            "```r\nfit <- lm(mpg ~ wt + hp, data = mtcars)\n"
            "summary(fit)$adj.r.squared\n```",
        ),
        (
            "python",
            "Write a typed Python dataclass `SampleStats` with a classmethod from a sequence of floats.",
            "```python\nfrom dataclasses import dataclass\nfrom statistics import mean, stdev\n"
            "from typing import Sequence\n\n@dataclass(frozen=True)\nclass SampleStats:\n"
            "    n: int\n    mean: float\n    sd: float\n\n    @classmethod\n"
            "    def from_values(cls, xs: Sequence[float]) -> \"SampleStats\":\n"
            "        return cls(len(xs), mean(xs), stdev(xs) if len(xs) > 1 else 0.0)\n```",
        ),
        (
            "python",
            "Write a pytest unit test verifying `SampleStats.from_values`.",
            "```python\nimport pytest\n\ndef test_sample_stats():\n"
            "    s = SampleStats.from_values([2.0, 4.0, 6.0])\n"
            "    assert s.n == 3\n    assert s.mean == pytest.approx(4.0)\n"
            "    assert s.sd == pytest.approx(2.0)\n```",
        ),
        (
            "html",
            "Create a semantic HTML5 article card with accessible figure and caption.",
            "```html\n<article class=\"paper-card\" aria-labelledby=\"paper-title\">\n"
            "  <header>\n    <h2 id=\"paper-title\">Benchmark Results</h2>\n"
            "    <time datetime=\"2026-12-07\">December 7, 2026</time>\n  </header>\n"
            "  <figure>\n    <img src=\"fig1.png\" alt=\"Latency comparison bar chart\" />\n"
            "    <figcaption>Figure 1: P99 latency across quantizers.</figcaption>\n"
            "  </figure>\n</article>\n```",
        ),
        (
            "css",
            "Write responsive CSS Grid styling with custom properties and dark-mode support.",
            "```css\n:root {\n  --bg: #ffffff;\n  --fg: #111827;\n  --gap: 1.25rem;\n}\n"
            "@media (prefers-color-scheme: dark) {\n"
            "  :root { --bg: #0f172a; --fg: #f8fafc; }\n}\n"
            ".grid-layout {\n  display: grid;\n"
            "  grid-template-columns: repeat(auto-fit, minmax(18rem, 1fr));\n"
            "  gap: var(--gap);\n  background: var(--bg);\n  color: var(--fg);\n}\n```",
        ),
        (
            "markdown",
            "Format a Markdown summary table with inline LaTeX math and a callout.",
            "> [!NOTE]\n> Metrics averaged over 5 runs.\n\n"
            "| Model | Perplexity ($\\text{PPL}$) | Size (GB) |\n| --- | ---: | ---: |\n"
            "| `Q4_K_M` | $8.42 \\pm 0.05$ | 1.68 |\n",
        ),
        (
            "scientific_writing",
            "Draft an IMRaD Methods subsection and matching BibTeX entry for a 10-fold CV study.",
            "### Methods\n\nWe evaluated predictive accuracy using stratified 10-fold "
            "cross-validation with fixed random seeds ($s = 42$). Model calibration was "
            "assessed via Brier score and 95% bootstrap confidence intervals ($B = 1000$) "
            "[@vaswani2017attention].\n\n```bibtex\n@inproceedings{vaswani2017attention,\n"
            "  title     = {Attention Is All You Need},\n"
            "  author    = {Vaswani, Ashish and Shazeer, Noam},\n"
            "  booktitle = {Advances in Neural Information Processing Systems},\n"
            "  year      = {2017}\n}\n```",
        ),
        (
            "typescript",
            "Write a strict TypeScript generic API result discriminated union and parser.",
            "```ts\nexport type ApiResult<T> =\n"
            "  | { ok: true; data: T }\n"
            "  | { ok: false; error: string };\n\n"
            "export async function fetchJson<T>(url: string): Promise<ApiResult<T>> {\n"
            "  const res = await fetch(url);\n"
            "  if (!res.ok) return { ok: false, error: `HTTP ${res.status}` };\n"
            "  return { ok: true, data: (await res.json()) as T };\n}\n```",
        ),
        (
            "quarto",
            "Create a minimal Quarto (`.qmd`) document with YAML metadata, bibliography, and a cross-referenced figure chunk.",
            "```markdown\n---\ntitle: \"Cohort Analysis\"\nformat:\n  html:\n    toc: true\n"
            "bibliography: refs.bib\n---\n\nSee @fig-dist for the observed distribution.\n\n"
            "```{r}\n#| label: fig-dist\n#| fig-cap: \"Sample distribution.\"\n"
            "hist(rnorm(200), main = \"\", xlab = \"Value\")\n```\n```",
        ),
        (
            "rmarkdown",
            "Create an R Markdown (`.Rmd`) snippet with setup chunk, `knitr::kable`, and inline R.",
            "```markdown\n---\ntitle: \"Lab Report\"\noutput: html_document\n---\n\n"
            "```{r setup, include=FALSE}\nknitr::opts_chunk$set(echo = FALSE, message = FALSE)\n"
            "n_obs <- nrow(mtcars)\n```\n\nThe dataset contains `r n_obs` observations.\n\n"
            "```{r}\nknitr::kable(head(mtcars[, 1:4]), digits = 2)\n```\n```",
        ),
        (
            "ipynb",
            "Generate a valid nbformat v4.5 Jupyter Notebook (`.ipynb`) JSON with one markdown cell and one Python cell.",
            f"```json\n{ipynb_str}\n```",
        ),
        (
            "rtf",
            "Generate a valid RTF (`{\\rtf1...}`) document containing a bold heading and formatted statistical result.",
            f"```rtf\n{rtf_str}\n```",
        ),
    ]

    return [
        {
            "domain": domain,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ],
        }
        for domain, user_msg, assistant_msg in pairs
    ]


def build_calibration_corpus(samples: list[dict]) -> str:
    blocks = []
    for item in samples:
        user_txt = item["messages"][1]["content"]
        asst_txt = item["messages"][2]["content"]
        blocks.append(f"### Domain: {item['domain']}\n{user_txt}\n{asst_txt}\n")
    return "\n".join(blocks)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate Elrond-mini SFT JSONL and imatrix calibration corpus."
    )
    ap.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for elrond_mini_sft.jsonl and calib_elrond_mini.txt",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = build_samples()
    sft_path = out_dir / "elrond_mini_sft.jsonl"
    calib_path = out_dir / "calib_elrond_mini.txt"

    with sft_path.open("w", encoding="utf-8") as f:
        for row in samples:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    calib_path.write_text(build_calibration_corpus(samples), encoding="utf-8")
    print(f"Wrote {len(samples)} SFT records -> {sft_path}")
    print(f"Wrote calibration corpus ({calib_path.stat().st_size} bytes) -> {calib_path}")


if __name__ == "__main__":
    main()
