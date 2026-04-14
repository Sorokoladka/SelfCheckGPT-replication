"""
Утилиты для загрузки моделей: Qwen3.5-9B через Ollama и SelfCheckGPT.
"""

import torch


def load_ollama_model(model_name="qwen3.5:9b", base_url="http://localhost:11434"):
    """
    Проверяет доступность модели в Ollama и прогревает её.

    Возвращает: (model_name, None) — совместимо с generate_all_wikibio.
    """
    import requests

    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=5)
        resp.raise_for_status()
        models = [m["name"] for m in resp.json().get("models", [])]
        if model_name not in models:
            print(
                f"Внимание: модель '{model_name}' не найдена в Ollama.\n"
                f"Запустите: ollama pull {model_name}\n"
                f"Доступные модели: {models}"
            )
        else:
            print(f"Модель {model_name} доступна в Ollama ({base_url})")
    except requests.exceptions.ConnectionError:
        print(
            f"Ollama не запущена по адресу {base_url}.\n"
            "Запустите: ollama serve"
        )

    return model_name, None


def load_selfcheck_nli(device=None):
    """Загрузка SelfCheck-NLI (DeBERTa-v3-large на MNLI)."""
    from selfcheckgpt.modeling_selfcheck import SelfCheckNLI

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"SelfCheck-NLI загружается на {device}")
    return SelfCheckNLI(device=device)


def load_selfcheck_bertscore(fast=True):
    """
    Загрузка SelfCheck-BERTScore.

    :fast: если True — использует bert-base-uncased (в ~3-4x быстрее roberta-large,
           незначительная потеря качества). Если False — оригинальный roberta-large.
    """
    if fast:
        return _FastSelfCheckBERTScore(rescale_with_baseline=True)

    from selfcheckgpt.modeling_selfcheck import SelfCheckBERTScore
    return SelfCheckBERTScore(rescale_with_baseline=True)


class _FastSelfCheckBERTScore:
    """
    Ускоренная версия SelfCheckBERTScore:
    - bert-base-uncased вместо roberta-large (~3-4x быстрее)
    - явное указание device (MPS / CUDA / CPU)
    - увеличенный batch_size для bert_score
    - все samples батчируются в один вызов bert_score.score() на пасаж
    """

    def __init__(self, rescale_with_baseline=True, batch_size=64):
        import spacy
        import bert_score as bs_lib

        self.nlp = spacy.load("en_core_web_sm")
        self.rescale_with_baseline = rescale_with_baseline
        self.batch_size = batch_size
        self._bs = bs_lib

        if torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
        print(f"FastSelfCheck-BERTScore инициализирован (bert-base-uncased, device={self.device})")

    @torch.no_grad()
    def predict(self, sentences, sampled_passages):
        import numpy as np

        num_sentences = len(sentences)
        num_samples = len(sampled_passages)

        # Токенизируем все samples через spacy и собираем один большой батч
        # Порядок как в оригинале:
        #   refs  = expand_list1(sentences, n_sample) → каждое sentence повторяется n_sample раз
        #   cands = expand_list2(sents_sample, n_sent) → весь sents_sample повторяется n_sent раз
        all_cands, all_refs, sample_sizes = [], [], []
        for sample_passage in sampled_passages:
            sents_sample = [s.text.strip() for s in self.nlp(sample_passage).sents if len(s) > 3]
            n = len(sents_sample)
            sample_sizes.append(n)
            if n == 0:
                continue
            refs  = [sent for sent in sentences for _ in range(n)]   # expand_list1
            cands = sents_sample * num_sentences                       # expand_list2
            all_refs.extend(refs)
            all_cands.extend(cands)

        if not all_cands:
            return np.zeros(num_sentences)

        # Один вызов bert_score.score() для всех samples сразу
        # lang нужен при rescale_with_baseline=True (для поиска baseline файла)
        _, _, F1 = self._bs.score(
            all_cands, all_refs,
            model_type="bert-base-uncased",
            lang="en",
            rescale_with_baseline=self.rescale_with_baseline,
            verbose=False,
            batch_size=self.batch_size,
            device=self.device,
        )

        # Разбираем результат обратно по samples
        bertscore_array = np.zeros((num_sentences, num_samples))
        offset = 0
        for s, n in enumerate(sample_sizes):
            if n == 0:
                continue
            chunk = F1[offset: offset + num_sentences * n]
            F1_mat = chunk.reshape(num_sentences, n)
            bertscore_array[:, s] = F1_mat.max(dim=1).values.numpy()
            offset += num_sentences * n

        return 1.0 - bertscore_array.mean(axis=-1)


def load_selfcheck_ngram():
    """Загрузка SelfCheck-Ngram (unigram)."""
    from selfcheckgpt.modeling_selfcheck import SelfCheckNgram

    return SelfCheckNgram(n=1, lowercase=True)


def clear_gpu_memory():
    """Очистка GPU памяти (для SelfCheckGPT моделей)."""
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        print(
            f"GPU память очищена. Занято: {torch.cuda.memory_allocated() / 1024**2:.0f} MB"
        )
    else:
        print("GPU не используется (генерация через Ollama)")

        