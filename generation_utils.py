"""
Утилиты для генерации текстов: загрузка WikiBio, извлечение промптов,
генерация пассажей через Ollama (qwen3.5:9b), разбиение на предложения.
"""

import json
import os
import requests
import spacy
from datasets import load_dataset
from tqdm import tqdm


OLLAMA_BASE_URL = "http://localhost:11434"

# Загрузка spacy при импорте модуля
try:
    _nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Скачайте модель spacy: python -m spacy download en_core_web_sm")
    _nlp = None


def load_wikibio_dataset():
    """
    Загрузка датасета WikiBio GPT-3 Hallucination.
    238 аннотированных пассажей с human labels.
    """
    dataset = load_dataset("potsawee/wiki_bio_gpt3_hallucination")
    data = dataset["evaluation"]
    print(f"Загружено {len(data)} записей из WikiBio GPT-3 dataset")
    return data


def extract_wikibio_prompts(dataset):
    """
    Извлечение промптов из WikiBio для генерации Qwen.
    Берём имя персоны из wiki_bio_text и формируем промпт.

    Возвращает: list of (idx, person_name, prompt_text)
    """
    prompts = []
    for i, entry in enumerate(dataset):
        wiki_text = entry["wiki_bio_text"]
        # Первая строка обычно содержит имя
        first_line = wiki_text.strip().split("\n")[0]
        # Извлекаем имя (до первой скобки или запятой)
        name = first_line.split("(")[0].split(",")[0].strip()
        # Убираем лишние символы
        name = name.strip(".")

        prompt = (
            f"This is a Wikipedia passage about {name}. "
            f"Write a detailed biography including key facts about their life, "
            f"career, and achievements."
        )
        prompts.append((i, name, prompt))

    print(f"Извлечено {len(prompts)} промптов")
    return prompts


def generate_passage(
    model_name,
    tokenizer,
    prompt,
    max_new_tokens=256,
    temperature=1.0,
    top_p=0.95,  # noqa: ARG001
):
    """Генерация одного текстового пассажа через Ollama."""
    resp = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {
                "num_predict": max_new_tokens,
                "temperature": temperature,
                "top_p": top_p,
            },
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["response"].strip()


def generate_samples(model_name, tokenizer, prompt, n_samples=5, max_new_tokens=256):
    """
    Генерация main passage + n sampled passages.
    main: temperature=0.7 (более уверенный текст)
    samples: temperature=1.0 (разнообразие для SelfCheckGPT)
    """
    main_passage = generate_passage(
        model_name,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=0.7,
    )

    sampled = []
    for _ in range(n_samples):
        sample = generate_passage(
            model_name,
            tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=1.0,
        )
        sampled.append(sample)

    return main_passage, sampled


def generate_all_wikibio(
    model_name,
    tokenizer,
    prompts,
    n_samples=5,
    max_new_tokens=256,
    batch_size=1,  # noqa: ARG001
    save_path=None,
):
    """
    Генерация текстов для всех промптов WikiBio через Ollama.

    batch_size игнорируется (Ollama не поддерживает батчевую генерацию),
    оставлен для совместимости с вызывающим кодом.

    Возвращает: dict {idx: {"name": ..., "main": ..., "samples": [...], "sentences": [...]}}
    """
    results = {}

    # Загрузка уже сгенерированных результатов
    if save_path and os.path.exists(save_path):
        with open(save_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        print(f"Загружено {len(results)} ранее сгенерированных записей")

    pending = [
        (idx, name, prompt) for idx, name, prompt in prompts if str(idx) not in results
    ]

    if not pending:
        print(f"Все {len(results)} записей уже сгенерированы")
        return results

    print(f"Осталось сгенерировать: {len(pending)}")

    for idx, name, prompt in tqdm(pending, desc="Генерация текстов (Ollama)"):
        main_passage, sampled = generate_samples(
            model_name,
            tokenizer,
            prompt,
            n_samples=n_samples,
            max_new_tokens=max_new_tokens,
        )
        sentences = split_into_sentences(main_passage)
        results[str(idx)] = {
            "name": name,
            "prompt": prompt,
            "main_passage": main_passage,
            "sampled_passages": sampled,
            "sentences": sentences,
        }
        if save_path:
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Итого записей: {len(results)}")
    return results


def split_into_sentences(text):
    """Разбиение текста на предложения с помощью spacy."""
    if _nlp is None:
        # Fallback: простое разбиение по точкам
        sentences = [s.strip() for s in text.split(". ") if s.strip()]
        return [s + "." if not s.endswith(".") else s for s in sentences]

    doc = _nlp(text)
    return [sent.text.strip() for sent in doc.sents if sent.text.strip()]

