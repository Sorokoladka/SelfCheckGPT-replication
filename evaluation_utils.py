"""
Утилиты для оценки галлюцинаций: обёртки SelfCheckGPT,
подготовка human labels, вычисление метрик.
"""

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)
from tqdm import tqdm


# Маппинг аннотаций из датасета
LABEL_MAPPING = {
    "accurate": 0.0,
    "minor_inaccurate": 0.5,
    "major_inaccurate": 1.0,
}


def prepare_human_labels(dataset):
    """
    Подготовка бинарных меток из WikiBio GPT-3 dataset.

    Возвращает: dict {idx: {"sentences": [...], "labels_raw": [...],
                             "labels_binary": [...], "labels_major": [...]}}
    """
    all_labels = {}

    for i, entry in enumerate(dataset):
        sentences = entry["gpt3_sentences"]
        annotations = entry["annotation"]

        raw_labels = []
        for ann in annotations:
            raw_labels.append(LABEL_MAPPING.get(ann, 0.5))

        # NonFactual: minor_inaccurate и major_inaccurate → 1
        binary_labels = [1 if l > 0.49 else 0 for l in raw_labels]

        # MajorOnly: только major_inaccurate → 1
        major_labels = [1 if l > 0.99 else 0 for l in raw_labels]

        all_labels[i] = {
            "sentences": sentences,
            "labels_raw": raw_labels,
            "labels_binary": binary_labels,
            "labels_major": major_labels,
        }

    n_sentences = sum(len(v["labels_binary"]) for v in all_labels.values())
    n_nonfactual = sum(sum(v["labels_binary"]) for v in all_labels.values())
    print(f"Подготовлено {n_sentences} предложений, из них {n_nonfactual} non-factual")

    return all_labels


def run_selfcheck_nli(selfcheck_nli, sentences_dict, samples_dict):
    """
    Запуск SelfCheck-NLI на всех пассажах.

    Args:
        selfcheck_nli: инициализированный SelfCheckNLI
        sentences_dict: {idx: list[str]} — предложения для проверки
        samples_dict: {idx: list[str]} — sampled passages

    Возвращает: {idx: list[float]} — scores (выше = больше галлюцинаций)
    """
    scores = {}
    for idx in tqdm(sentences_dict, desc="SelfCheck-NLI"):
        sents = sentences_dict[idx]
        samples = samples_dict[idx]
        if len(sents) == 0 or len(samples) == 0:
            scores[idx] = []
            continue
        score = selfcheck_nli.predict(
            sentences=sents,
            sampled_passages=samples,
        )
        scores[idx] = score.tolist() if hasattr(score, 'tolist') else list(score)
    return scores


def run_selfcheck_bertscore(selfcheck_bs, sentences_dict, samples_dict):
    """
    Запуск SelfCheck-BERTScore на всех пассажах.

    Возвращает: {idx: list[float]}
    """
    scores = {}
    for idx in tqdm(sentences_dict, desc="SelfCheck-BERTScore"):
        sents = sentences_dict[idx]
        samples = samples_dict[idx]
        if len(sents) == 0 or len(samples) == 0:
            scores[idx] = []
            continue
        score = selfcheck_bs.predict(
            sentences=sents,
            sampled_passages=samples,
        )
        scores[idx] = score.tolist() if hasattr(score, 'tolist') else list(score)
    return scores


def run_selfcheck_ngram(selfcheck_ng, sentences_dict, passages_dict, samples_dict):
    """
    Запуск SelfCheck-Ngram на всех пассажах.
    Ngram требует полный текст passage помимо sentences.

    Возвращает: {idx: list[float]}
    """
    scores = {}
    for idx in tqdm(sentences_dict, desc="SelfCheck-Ngram"):
        sents = sentences_dict[idx]
        passage = passages_dict[idx]
        samples = samples_dict[idx]
        if len(sents) == 0 or len(samples) == 0:
            scores[idx] = []
            continue
        score = selfcheck_ng.predict(
            sentences=sents,
            passage=passage,
            sampled_passages=samples,
        )
        if isinstance(score, dict):
            sent_scores = score['sent_level']['avg_neg_logprob']
        else:
            sent_scores = score
        scores[idx] = sent_scores.tolist() if hasattr(sent_scores, 'tolist') else list(sent_scores)
    return scores


def flatten_scores_and_labels(scores_dict, labels_dict, label_key="labels_binary"):
    """
    Выравнивание scores и labels в плоские массивы для вычисления метрик.

    Возвращает: (all_scores, all_labels)
    """
    all_scores = []
    all_labels = []

    for idx in scores_dict:
        s = scores_dict[idx]
        l = labels_dict[idx][label_key]
        # Длины могут не совпадать — берём минимальную
        min_len = min(len(s), len(l))
        all_scores.extend(s[:min_len])
        all_labels.extend(l[:min_len])

    return np.array(all_scores), np.array(all_labels)


def compute_auc_pr(scores_dict, labels_dict, label_key="labels_binary"):
    """Вычисление AUC-PR (Area Under Precision-Recall Curve)."""
    all_scores, all_labels = flatten_scores_and_labels(
        scores_dict, labels_dict, label_key
    )
    if len(np.unique(all_labels)) < 2:
        return 0.0
    return average_precision_score(all_labels, all_scores)


def compute_roc_auc(scores_dict, labels_dict, label_key="labels_binary"):
    """Вычисление ROC-AUC и данных для построения кривой."""
    all_scores, all_labels = flatten_scores_and_labels(
        scores_dict, labels_dict, label_key
    )
    if len(np.unique(all_labels)) < 2:
        return 0.0, ([], [], [])
    auc = roc_auc_score(all_labels, all_scores)
    fpr, tpr, thresholds = roc_curve(all_labels, all_scores)
    return auc, (fpr, tpr, thresholds)


def compute_pr_curve(scores_dict, labels_dict, label_key="labels_binary"):
    """Вычисление Precision-Recall кривой."""
    all_scores, all_labels = flatten_scores_and_labels(
        scores_dict, labels_dict, label_key
    )
    if len(np.unique(all_labels)) < 2:
        return [], [], []
    precision, recall, thresholds = precision_recall_curve(all_labels, all_scores)
    return precision, recall, thresholds


def compute_passage_level_correlation(scores_dict, labels_dict,
                                      label_key="labels_binary"):
    """
    Spearman корреляция на уровне пассажей.
    Среднее score по предложениям пассажа vs среднее label.
    """
    passage_scores = []
    passage_labels = []

    for idx in scores_dict:
        s = scores_dict[idx]
        l = labels_dict[idx][label_key]
        min_len = min(len(s), len(l))
        if min_len == 0:
            continue
        passage_scores.append(np.mean(s[:min_len]))
        passage_labels.append(np.mean(l[:min_len]))

    passage_scores = np.array(passage_scores)
    passage_labels = np.array(passage_labels)

    if len(passage_scores) < 3:
        return 0.0, 1.0, passage_scores, passage_labels

    corr, pvalue = spearmanr(passage_scores, passage_labels)
    return corr, pvalue, passage_scores, passage_labels


def compute_confusion_matrix(scores_dict, labels_dict, threshold=0.5,
                             label_key="labels_binary"):
    """Confusion matrix при заданном пороге."""
    all_scores, all_labels = flatten_scores_and_labels(
        scores_dict, labels_dict, label_key
    )
    predicted = (all_scores >= threshold).astype(int)
    return confusion_matrix(all_labels, predicted)


def get_original_paper_results():
    """
    Результаты из оригинальной статьи (Table 8, Manakul et al., 2023).
    AUC-PR для sentence-level hallucination detection на WikiBio GPT-3, non-factual class.
    """
    return {
        "NonFactual": {
            "SelfCheck-BERTScore": 0.8196,
            "SelfCheck-Ngram (uni)": 0.8563,
            "SelfCheck-NLI": 0.9250,
        },
        "MajorOnly": {
            "SelfCheck-BERTScore": 0.749,
            "SelfCheck-Ngram (uni)": 0.689,
            "SelfCheck-NLI": 0.823,
        },
    }

