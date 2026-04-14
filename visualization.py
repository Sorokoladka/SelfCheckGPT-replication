"""
Графики для презентации: сравнение методов SelfCheckGPT,
распределения scores, ROC/PR кривые, heatmap галл��цинаций.
"""

import textwrap
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from sklearn.metrics import confusion_matrix as sk_confusion_matrix

# Единый стиль для всех графиков
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.2)
COLORS = {
    "GPT-3": "#4C72B0",
    "Qwen3.5-9B": "#DD8452",
}
METHOD_COLORS = {
    "SelfCheck-NLI": "#4C72B0",
    "SelfCheck-BERTScore": "#55A868",
    "SelfCheck-Ngram": "#C44E52",
}
FIGSIZE_WIDE = (12, 6)
FIGSIZE_SQUARE = (8, 6)


def _save_or_show(fig, save_path):
    """Сохранение фигуры или показ."""
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Сохранено: {save_path}")
    plt.show()
    plt.close(fig)


def plot_auc_pr_comparison(gpt3_results, qwen_results, title=None, save_path=None):
    """
    Grouped bar chart: AUC-PR для GPT-3 vs Qwen3.5-9B по методам.

    Args:
        gpt3_results: dict {"SelfCheck-NLI": 0.694, ...}
        qwen_results: dict {"SelfCheck-NLI": ..., ...}
    """
    methods = list(gpt3_results.keys())
    gpt3_vals = [gpt3_results[m] for m in methods]
    qwen_vals = [qwen_results[m] for m in methods]

    x = np.arange(len(methods))
    width = 0.35

    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    bars1 = ax.bar(
        x - width / 2,
        gpt3_vals,
        width,
        label="GPT-3 (оригинал)",
        color=COLORS["GPT-3"],
        edgecolor="white",
        linewidth=0.5,
    )
    bars2 = ax.bar(
        x + width / 2,
        qwen_vals,
        width,
        label="Qwen3.5-9B (наш)",
        color=COLORS["Qwen3.5-9B"],
        edgecolor="white",
        linewidth=0.5,
    )

    # Значения над столбцами
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
            )

    ax.set_ylabel("AUC-PR", fontsize=13)
    ax.set_title(title or "Сравнение AUC-PR: GPT-3 vs Qwen3.5-9B", fontsize=15)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=11)
    ax.legend(fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _save_or_show(fig, save_path)


def plot_score_distributions(
    scores_factual, scores_nonfactual, method_name, save_path=None
):
    """
    Violin plot: распределение scores для factual vs non-factual предложе��ий.

    Args:
        scores_factual: array — scores предложений, помеченных как factual
        scores_nonfactual: array — scores предложений, помеченных как non-factual
    """
    import pandas as pd

    data = pd.DataFrame(
        {
            "score": np.concatenate([scores_factual, scores_nonfactual]),
            "label": (
                ["Factual"] * len(scores_factual)
                + ["Non-Factual"] * len(scores_nonfactual)
            ),
        }
    )

    fig, ax = plt.subplots(figsize=FIGSIZE_SQUARE)
    sns.violinplot(
        data=data,
        x="label",
        y="score",
        palette=["#55A868", "#C44E52"],
        inner="quartile",
        ax=ax,
    )

    ax.set_title(f"Распределение scores: {method_name}", fontsize=14)
    ax.set_xlabel("")
    ax.set_ylabel("Hallucination Score", fontsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _save_or_show(fig, save_path)


def plot_roc_curves(roc_data, title=None, save_path=None):
    """
    ROC кривые для нескольких методов.

    Args:
        roc_data: dict {"Method (model)": (fpr, tpr, auc), ...}
    """
    fig, ax = plt.subplots(figsize=FIGSIZE_SQUARE)

    linestyles = ["-", "--", "-.", ":"]
    colors = list(METHOD_COLORS.values()) + ["#8172B2", "#CCB974"]

    for i, (name, (fpr, tpr, auc_val)) in enumerate(roc_data.items()):
        ax.plot(
            fpr,
            tpr,
            label=f"{name} (AUC={auc_val:.3f})",
            linestyle=linestyles[i % len(linestyles)],
            color=colors[i % len(colors)],
            linewidth=2,
        )

    ax.plot([0, 1], [0, 1], "k--", alpha=0.3, linewidth=1)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(title or "ROC кривы��", fontsize=14)
    ax.legend(fontsize=10, loc="lower right")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _save_or_show(fig, save_path)


def plot_precision_recall_curves(pr_data, title=None, save_path=None):
    """
    Precision-Recall кривые для нескольких методов.

    Args:
        pr_data: dict {"Method (model)": (precision, recall, auc_pr), ...}
    """
    fig, ax = plt.subplots(figsize=FIGSIZE_SQUARE)

    linestyles = ["-", "--", "-.", ":"]
    colors = list(METHOD_COLORS.values()) + ["#8172B2", "#CCB974"]

    for i, (name, (precision, recall, auc_pr)) in enumerate(pr_data.items()):
        ax.plot(
            recall,
            precision,
            label=f"{name} (AUC-PR={auc_pr:.3f})",
            linestyle=linestyles[i % len(linestyles)],
            color=colors[i % len(colors)],
            linewidth=2,
        )

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(title or "Precision-Recall кривые", fontsize=14)
    ax.legend(fontsize=10, loc="upper right")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _save_or_show(fig, save_path)


def plot_hallucination_heatmap(
    sentences, scores, method_name, title=None, save_path=None
):
    """
    Визуализация предложений с цветовой шкалой (зелёный→красный).
    Каждое предложение — строка, цвет отражает уровень галлюцинации.

    Args:
        sentences: list[str]
        scores: list[float] — hallucination scores (0=factual, 1=hallucinated)
    """
    n = len(sentences)
    if n == 0:
        return

    # Цветовая карта: зелёный → жёлтый → красный
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "hallucination", ["#2ecc71", "#f1c40f", "#e74c3c"]
    )

    fig, ax = plt.subplots(figsize=(14, max(3, n * 0.8)))

    for i, (sent, score) in enumerate(zip(sentences, scores)):
        color = cmap(min(score, 1.0))
        # Обрезаем длинные предложения
        wrapped = textwrap.fill(sent, width=90)
        ax.barh(i, score, color=color, edgecolor="white", height=0.8)
        ax.text(
            0.02, i, wrapped, va="center", ha="left", fontsize=9, fontfamily="monospace"
        )

    ax.set_yticks(range(n))
    ax.set_yticklabels([f"S{i+1}" for i in range(n)], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Hallucination Score", fontsize=12)
    ax.set_title(
        title or f"Уровень галлюцинаций по предложениям ({method_name})", fontsize=13
    )
    ax.set_xlim(0, 1.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("Score", fontsize=11)

    _save_or_show(fig, save_path)


def plot_passage_correlation(
    passage_scores, passage_labels, method_name, corr_value=None, save_path=None
):
    """
    Scatter plot: passage-level predicted score vs actual hallucination fraction.

    Args:
        passage_scores: array — средний score по пассажу
        passage_labels: array — средний label по пассажу
        corr_value: float — Spearman rho (если уже вычислен)
    """
    fig, ax = plt.subplots(figsize=FIGSIZE_SQUARE)

    ax.scatter(
        passage_labels,
        passage_scores,
        alpha=0.6,
        s=50,
        color=COLORS["GPT-3"],
        edgecolor="white",
        linewidth=0.5,
    )

    # Линия тренда
    if len(passage_scores) > 2:
        z = np.polyfit(passage_labels, passage_scores, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(passage_labels), max(passage_labels), 100)
        ax.plot(x_line, p(x_line), "--", color="#C44E52", linewidth=2, alpha=0.8)

    if corr_value is not None:
        ax.text(
            0.05,
            0.95,
            f"Spearman $\\rho$ = {corr_value:.3f}",
            transform=ax.transAxes,
            fontsize=12,
            va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8),
        )

    ax.set_xlabel("Доля non-factual предложений (ground truth)", fontsize=12)
    ax.set_ylabel("Средний hallucination score", fontsize=12)
    ax.set_title(f"Корреляция на уровне пассажей: {method_name}", fontsize=13)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _save_or_show(fig, save_path)


def plot_confusion_matrix(y_true, y_pred, method_name, threshold=0.5, save_path=None):
    """
    Confusion matrix heatmap.

    Args:
        y_true: array — true labels (0/1)
        y_pred: array — predicted scores (будут бинаризованы по threshold)
    """
    predicted = (np.array(y_pred) >= threshold).astype(int)
    cm = sk_confusion_matrix(y_true, predicted)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Factual", "Non-Factual"],
        yticklabels=["Factual", "Non-Factual"],
        ax=ax,
        cbar_kws={"shrink": 0.8},
    )

    ax.set_xlabel("Предсказано", fontsize=12)
    ax.set_ylabel("Истинное значение", fontsize=12)
    ax.set_title(f"Confusion Matrix: {method_name} (порог={threshold})", fontsize=13)

    _save_or_show(fig, save_path)


def plot_scores_comparison_boxplot(
    gpt3_scores, qwen_scores, method_name, save_path=None
):
    """
    Boxplot сравнение распределений scores между GPT-3 и Qwen.

    Args:
        gpt3_scores: array — все sentence-level scores для GPT-3
        qwen_scores: array — все sentence-level scores дл�� Qwen
    """
    import pandas as pd

    data = pd.DataFrame(
        {
            "score": np.concatenate([gpt3_scores, qwen_scores]),
            "model": (["GPT-3"] * len(gpt3_scores) + ["Qwen3.5-9B"] * len(qwen_scores)),
        }
    )

    fig, ax = plt.subplots(figsize=FIGSIZE_SQUARE)
    sns.boxplot(
        data=data,
        x="model",
        y="score",
        palette=[COLORS["GPT-3"], COLORS["Qwen3.5-9B"]],
        ax=ax,
    )

    ax.set_title(
        f"Распределение scores: GPT-3 vs Qwen3.5-9B ({method_name})", fontsize=13
    )
    ax.set_xlabel("")
    ax.set_ylabel("Hallucination Score", fontsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    _save_or_show(fig, save_path)


def plot_summary_table(results_dict, save_path=None):
    """
    Итоговая таблица метрик в виде matplotlib table.

    Args:
        results_dict: {
            "Method": [...],
            "AUC-PR (GPT-3 orig)": [...],
            "AUC-PR (GPT-3 replic)": [...],
            "AUC-PR (Qwen)": [...],
            "Spearman rho": [...]
        }
    """
    import pandas as pd

    df = pd.DataFrame(results_dict)

    fig, ax = plt.subplots(figsize=(14, 3))
    ax.axis("off")

    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)

    # Стилизация заголовков
    for j in range(len(df.columns)):
        table[0, j].set_facecolor("#4C72B0")
        table[0, j].set_text_props(color="white", fontweight="bold")

    ax.set_title("Итоговые результаты экспериментов", fontsize=14, pad=20)

    _save_or_show(fig, save_path)


# =============================================================================
# Иллюстративные диаграммы для презентации
# =============================================================================


def plot_selfcheckgpt_pipeline(save_path=None):
    """
    Схема пайплайна SelfCheckGPT:
    Prompt → LLM → Main Response + N Samples → Consistency Check → Scores
    """
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")

    box_style = dict(
        boxstyle="round,pad=0.4", facecolor="#EBF5FB", edgecolor="#2980B9", linewidth=2
    )
    box_green = dict(
        boxstyle="round,pad=0.4", facecolor="#E8F8F5", edgecolor="#27AE60", linewidth=2
    )
    box_red = dict(
        boxstyle="round,pad=0.4", facecolor="#FDEDEC", edgecolor="#E74C3C", linewidth=2
    )
    box_yellow = dict(
        boxstyle="round,pad=0.4", facecolor="#FEF9E7", edgecolor="#F39C12", linewidth=2
    )
    arrow = dict(arrowstyle="->,head_width=0.3", color="#2C3E50", linewidth=2)

    # Prompt
    ax.annotate(
        'Prompt\n"Write a biography\nof {Person}"',
        xy=(0.8, 2.5),
        fontsize=11,
        ha="center",
        va="center",
        bbox=box_style,
    )

    # LLM
    ax.annotate(
        "LLM\n(Qwen3.5-9B)",
        xy=(2.8, 2.5),
        fontsize=12,
        ha="center",
        va="center",
        bbox=box_yellow,
        fontweight="bold",
    )

    # Arrow prompt → LLM
    ax.annotate("", xy=(2.0, 2.5), xytext=(1.5, 2.5), arrowprops=arrow)

    # Main response
    ax.annotate(
        'Main Response R\n"John was born in 1985\nin London..."',
        xy=(5.0, 4.0),
        fontsize=10,
        ha="center",
        va="center",
        bbox=box_green,
    )

    # Sampled responses
    ax.annotate(
        'Sample S₁\n"John was born in 1985\nin Manchester..."',
        xy=(5.0, 2.5),
        fontsize=9,
        ha="center",
        va="center",
        bbox=box_style,
    )
    ax.annotate(
        'Sample S₂\n"John was born in 1986\nin London..."',
        xy=(5.0, 1.0),
        fontsize=9,
        ha="center",
        va="center",
        bbox=box_style,
    )

    # Arrows LLM → responses
    ax.annotate("", xy=(4.0, 4.0), xytext=(3.5, 3.0), arrowprops=arrow)
    ax.annotate("", xy=(4.0, 2.5), xytext=(3.5, 2.5), arrowprops=arrow)
    ax.annotate("", xy=(4.0, 1.0), xytext=(3.5, 2.0), arrowprops=arrow)

    # Temperature labels
    ax.text(3.6, 3.8, "t=0.7", fontsize=9, color="#27AE60", fontstyle="italic")
    ax.text(3.6, 2.8, "t=1.0", fontsize=9, color="#2980B9", fontstyle="italic")
    ax.text(3.6, 1.3, "t=1.0", fontsize=9, color="#2980B9", fontstyle="italic")

    # Consistency check
    ax.annotate(
        "Проверка\nконсистентности\n(NLI / BERTScore\n/ N-gram)",
        xy=(7.5, 2.5),
        fontsize=11,
        ha="center",
        va="center",
        bbox=box_yellow,
        fontweight="bold",
    )

    # Arrows responses → check
    ax.annotate("", xy=(6.5, 3.0), xytext=(6.0, 4.0), arrowprops=arrow)
    ax.annotate("", xy=(6.5, 2.5), xytext=(6.0, 2.5), arrowprops=arrow)
    ax.annotate("", xy=(6.5, 2.0), xytext=(6.0, 1.0), arrowprops=arrow)

    # Scores
    ax.annotate(
        "Hallucination\nScores\n[0.12, 0.87, 0.34, ...]",
        xy=(9.5, 2.5),
        fontsize=11,
        ha="center",
        va="center",
        bbox=box_red,
    )

    # Arrow check → scores
    ax.annotate("", xy=(8.7, 2.5), xytext=(8.3, 2.5), arrowprops=arrow)

    ax.set_title("Пайплайн SelfCheckGPT", fontsize=16, fontweight="bold", pad=15)

    _save_or_show(fig, save_path)


def plot_consistency_example(save_path=None):
    """
    Пример: одно предложение проверяется на консистентность с 3 сэмплами.
    Левая часть: factual (консистентно), правая: hallucination (противоречия).
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for ax_idx, (ax, case) in enumerate(zip(axes, ["factual", "hallucination"])):
        ax.set_xlim(0, 10)
        ax.set_ylim(-0.5, 8)
        ax.axis("off")

        if case == "factual":
            ax.set_title(
                "Факт -> Консистентно (низкий score)",
                fontsize=13,
                fontweight="bold",
                color="#27AE60",
                pad=10,
            )
            main_sent = "Albert Einstein was born\nin Ulm, Germany in 1879."
            samples = [
                "Einstein was born in 1879\nin Ulm, Germany.",
                "Born in Ulm, Germany,\nEinstein came into the world\nin 1879.",
                "In 1879, Albert Einstein\nwas born in Ulm, Germany.",
            ]
            verdicts = ["Entailment", "Entailment", "Entailment"]
            verdict_colors = ["#27AE60"] * 3
            score_text = "Score = 0.05 (factual)"
            score_color = "#27AE60"
        else:
            ax.set_title(
                "Галлюцинация -> Противоречия (высокий score)",
                fontsize=13,
                fontweight="bold",
                color="#E74C3C",
                pad=10,
            )
            main_sent = "Einstein graduated from\nHarvard University in 1900."
            samples = [
                "Einstein studied at\nETH Zurich, graduating\nin 1900.",
                "He completed his studies\nat the Polytechnic\nin Zurich.",
                "Einstein graduated from\nthe University of Zurich\nin 1905.",
            ]
            verdicts = ["Contradiction", "Contradiction", "Contradiction"]
            verdict_colors = ["#E74C3C"] * 3
            score_text = "Score = 0.92 (hallucination)"
            score_color = "#E74C3C"

        # Main sentence box
        box_main = dict(
            boxstyle="round,pad=0.5",
            facecolor="#FEF9E7",
            edgecolor="#F39C12",
            linewidth=2.5,
        )
        ax.text(
            5,
            7.0,
            f"Предложение:\n{main_sent}",
            fontsize=10,
            ha="center",
            va="center",
            bbox=box_main,
            fontfamily="monospace",
        )

        # Sample boxes and verdicts
        box_sample = dict(
            boxstyle="round,pad=0.4",
            facecolor="#EBF5FB",
            edgecolor="#2980B9",
            linewidth=1.5,
        )

        y_positions = [4.8, 3.0, 1.2]
        for i, (sample, verdict, vc) in enumerate(
            zip(samples, verdicts, verdict_colors)
        ):
            y = y_positions[i]
            ax.text(
                3.5,
                y,
                f"Сэмпл {i+1}:\n{sample}",
                fontsize=9,
                ha="center",
                va="center",
                bbox=box_sample,
                fontfamily="monospace",
            )

            # Verdict badge
            ax.text(
                7.5,
                y,
                verdict,
                fontsize=11,
                ha="center",
                va="center",
                color=vc,
                fontweight="bold",
                bbox=dict(
                    boxstyle="round,pad=0.3",
                    facecolor="white",
                    edgecolor=vc,
                    linewidth=2,
                ),
            )

            # Arrow from main to sample
            ax.annotate(
                "",
                xy=(3.5, y + 0.8),
                xytext=(4.0, 6.2),
                arrowprops=dict(
                    arrowstyle="->", color="#7F8C8D", linewidth=1.5, linestyle="--"
                ),
            )

        # Final score
        ax.text(
            5,
            -0.2,
            score_text,
            fontsize=14,
            ha="center",
            va="center",
            fontweight="bold",
            color=score_color,
            bbox=dict(
                boxstyle="round,pad=0.4",
                facecolor="white",
                edgecolor=score_color,
                linewidth=2.5,
            ),
        )

    fig.suptitle(
        "Принцип работы SelfCheckGPT: консистентность vs противоречие",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    _save_or_show(fig, save_path)


def plot_methods_table_with_example(save_path=None):
    """
    Таблица трёх методов + пример scoring одного предложения.
    """
    fig, (ax_table, ax_example) = plt.subplots(
        2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [1, 1.2]}
    )

    # --- Верхняя часть: таблица методов ---
    ax_table.axis("off")

    table_data = [
        [
            "SelfCheck-NLI",
            "DeBERTa-v3-large\n(MNLI)",
            "Entailment /\nContradiction",
            "0 или 1\n(среднее)",
        ],
        [
            "SelfCheck-BERTScore",
            "RoBERTa-large",
            "Семантическая\nблизость",
            "[0, 1]\n(1 - max sim)",
        ],
        [
            "SelfCheck-Ngram",
            "Статистический\n(без модели)",
            "N-gram overlap\nс сэмплами",
            "neg log prob",
        ],
    ]
    col_labels = ["Метод", "Модель", "Принцип", "Score"]

    table = ax_table.table(
        cellText=table_data,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
        colWidths=[0.25, 0.25, 0.25, 0.25],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.2)

    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#2C3E50")
        table[0, j].set_text_props(color="white", fontweight="bold", fontsize=12)
    for i in range(1, 4):
        table[i, 0].set_text_props(fontweight="bold")
        for j in range(4):
            table[i, j].set_facecolor("#F8F9FA" if i % 2 == 0 else "white")

    ax_table.set_title("Методы SelfCheckGPT", fontsize=14, fontweight="bold", pad=15)

    # --- Нижняя часть: пример scoring ---
    ax_example.axis("off")
    ax_example.set_xlim(0, 10)
    ax_example.set_ylim(0, 5)

    # Sentence
    ax_example.text(
        5,
        4.3,
        'Предложение: "He received his PhD from MIT in 1975."',
        fontsize=12,
        ha="center",
        va="center",
        fontfamily="monospace",
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="#FEF9E7",
            edgecolor="#F39C12",
            linewidth=2,
        ),
    )

    # 3 method scores
    methods_ex = [
        ("SelfCheck-NLI", 0.83, "#E74C3C", "2/3 сэмплов -> Contradiction"),
        ("SelfCheck-BERTScore", 0.71, "#E67E22", "Низкая sim с лучшим предложением"),
        ("SelfCheck-Ngram", 0.65, "#F39C12", "Редкие n-gram'ы в сэмплах"),
    ]

    for i, (name, score, color, explanation) in enumerate(methods_ex):
        y = 2.8 - i * 1.1
        ax_example.barh(
            y, score * 4, left=1.5, height=0.5, color=color, alpha=0.7, edgecolor=color
        )
        ax_example.text(
            1.3, y, name, fontsize=11, ha="right", va="center", fontweight="bold"
        )
        ax_example.text(
            1.5 + score * 4 + 0.15,
            y,
            f"{score:.2f}",
            fontsize=12,
            ha="left",
            va="center",
            fontweight="bold",
            color=color,
        )
        ax_example.text(
            6.5,
            y,
            explanation,
            fontsize=10,
            ha="left",
            va="center",
            color="#555555",
            fontstyle="italic",
        )

    ax_example.text(
        5,
        0.3,
        "-> Все методы согласны: предложение вероятно содержит галлюцинацию",
        fontsize=12,
        ha="center",
        va="center",
        fontweight="bold",
        color="#E74C3C",
    )

    ax_example.set_title(
        "Пример: scoring одного предложения тремя методами",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )

    fig.tight_layout()
    _save_or_show(fig, save_path)


def plot_experiment_setup(save_path=None):
    """
    Схема экспериментальной установки:
    WikiBio → Prompts → Qwen / GPT-3 → SelfCheckGPT → Comparison
    """
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    box_data = dict(
        boxstyle="round,pad=0.4", facecolor="#EBF5FB", edgecolor="#2980B9", linewidth=2
    )
    box_model = dict(
        boxstyle="round,pad=0.4", facecolor="#FEF9E7", edgecolor="#F39C12", linewidth=2
    )
    box_eval = dict(
        boxstyle="round,pad=0.4", facecolor="#E8F8F5", edgecolor="#27AE60", linewidth=2
    )
    box_result = dict(
        boxstyle="round,pad=0.4", facecolor="#FDEDEC", edgecolor="#E74C3C", linewidth=2
    )
    arrow = dict(arrowstyle="->,head_width=0.3", color="#2C3E50", linewidth=2)

    # WikiBio Dataset
    ax.text(
        1.2,
        3.5,
        "WikiBio GPT-3\nDataset\n(238 биографий)",
        fontsize=11,
        ha="center",
        va="center",
        bbox=box_data,
    )

    # Prompts
    ax.text(
        3.5,
        3.5,
        '238 промптов\n"Write a bio\nof {Person}"',
        fontsize=10,
        ha="center",
        va="center",
        bbox=box_data,
    )
    ax.annotate("", xy=(2.7, 3.5), xytext=(2.0, 3.5), arrowprops=arrow)

    # GPT-3 branch (top)
    ax.text(
        5.8,
        5.5,
        "GPT-3\n(оригинальные\nданные)",
        fontsize=11,
        ha="center",
        va="center",
        bbox=box_model,
        fontweight="bold",
    )
    ax.annotate("", xy=(5.0, 5.0), xytext=(4.2, 4.0), arrowprops=arrow)

    # Qwen branch (bottom)
    ax.text(
        5.8,
        1.5,
        "Qwen3.5-9B\n4-bit NF4",
        fontsize=11,
        ha="center",
        va="center",
        bbox=box_model,
        fontweight="bold",
    )
    ax.annotate("", xy=(5.0, 2.0), xytext=(4.2, 3.0), arrowprops=arrow)

    # SelfCheck for GPT-3
    ax.text(
        8.2,
        5.5,
        "SelfCheckGPT\n- NLI\n- BERTScore\n- N-gram",
        fontsize=10,
        ha="center",
        va="center",
        bbox=box_eval,
    )
    ax.annotate("", xy=(7.2, 5.5), xytext=(6.6, 5.5), arrowprops=arrow)

    # SelfCheck for Qwen
    ax.text(
        8.2,
        1.5,
        "SelfCheckGPT\n- NLI\n- BERTScore\n- N-gram",
        fontsize=10,
        ha="center",
        va="center",
        bbox=box_eval,
    )
    ax.annotate("", xy=(7.2, 1.5), xytext=(6.6, 1.5), arrowprops=arrow)

    # Results GPT-3
    ax.text(
        10.5,
        5.5,
        "AUC-PR\nROC-AUC\nSpearman rho",
        fontsize=10,
        ha="center",
        va="center",
        bbox=box_result,
    )
    ax.annotate("", xy=(9.6, 5.5), xytext=(9.1, 5.5), arrowprops=arrow)

    # Results Qwen
    ax.text(
        10.5,
        1.5,
        "Self-consistency\nscores\n(распределения)",
        fontsize=10,
        ha="center",
        va="center",
        bbox=box_result,
    )
    ax.annotate("", xy=(9.6, 1.5), xytext=(9.1, 1.5), arrowprops=arrow)

    # Comparison arrow
    ax.annotate(
        "",
        xy=(10.5, 4.5),
        xytext=(10.5, 2.5),
        arrowprops=dict(arrowstyle="<->", color="#8E44AD", linewidth=2.5),
    )
    ax.text(
        11.3,
        3.5,
        "Сравнение\nGPT-3\nvs\nQwen",
        fontsize=12,
        ha="center",
        va="center",
        fontweight="bold",
        color="#8E44AD",
    )

    # Human labels annotation
    ax.text(
        8.2,
        4.2,
        "+ Human Labels\n(238 passages)",
        fontsize=9,
        ha="center",
        va="center",
        fontstyle="italic",
        color="#27AE60",
        bbox=dict(
            boxstyle="round,pad=0.2",
            facecolor="#E8F8F5",
            edgecolor="#27AE60",
            linewidth=1,
            linestyle="--",
        ),
    )
    ax.annotate(
        "",
        xy=(8.2, 4.7),
        xytext=(8.2, 4.5),
        arrowprops=dict(arrowstyle="->", color="#27AE60", linewidth=1.5),
    )

    ax.text(
        8.2,
        0.3,
        "Нет human labels\n(только self-consistency)",
        fontsize=9,
        ha="center",
        va="center",
        fontstyle="italic",
        color="#E74C3C",
        bbox=dict(
            boxstyle="round,pad=0.2",
            facecolor="#FDEDEC",
            edgecolor="#E74C3C",
            linewidth=1,
            linestyle="--",
        ),
    )

    ax.set_title("Схема эксперимента", fontsize=16, fontweight="bold", pad=15)

    _save_or_show(fig, save_path)

