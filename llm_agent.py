import argparse
import json
import os
import re
from datetime import datetime

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from main import (
    PROJECT_DIR,
    resolve_path,
    default_output_path,
    check_paths
)
from parser import inspect_model, save_report
from quantizer import quantize_model
from validator import validate_and_compare


load_dotenv(PROJECT_DIR / ".env")

MODEL_NAME = os.getenv(
    "OPENROUTER_MODEL",
    "nvidia/nemotron-3-ultra-550b-a55b:free"
)


class AgentLog:

    def __init__(self, path):
        self.path = path
        self.path.parent.mkdir(
            parents=True, exist_ok=True
        )

        self.entries = []

        self.header = (
            "# ONNX — промпт-лог LLM-агента\n\n"
            f"Дата: {datetime.now():%Y-%m-%d %H:%M:%S}\n\n"
            f"LLM: `{MODEL_NAME}`\n\n"
            "Журнал реального выполнения.\n\n"
        )

    def add(self, title, content):
        self.entries.append(
            f"## {title}\n\n"
            f"~~~~text\n{content}\n~~~~\n"
        )

        self.save()

    def save(self):
        self.path.write_text(
            self.header + "\n".join(self.entries),
            encoding="utf-8"
        )


def response_text(response):
    content = response.content

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        result = []

        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text":
                    result.append(
                        part.get("text", "")
                    )
            else:
                result.append(str(part))

        return "\n".join(result).strip()

    return str(content).strip()


def ask_llm(llm, log, title, system, prompt):
    log.add(
        title + " — системная инструкция",
        system
    )

    log.add(
        title + " — запрос",
        prompt
    )

    response = llm.invoke([
        ("system", system),
        ("human", prompt)
    ])

    answer = response_text(response)

    log.add(
        title + " — ответ LLM",
        answer
    )

    if not answer:
        raise RuntimeError(
            "Языковая модель вернула пустой ответ"
        )

    return answer


def parse_decision(answer):
    matches = re.findall(
        r"^\s*DECISION\s*:\s*(PROCEED|STOP)\s*$",
        answer,
        flags=re.IGNORECASE | re.MULTILINE
    )

    if len(matches) != 1:
        raise RuntimeError(
            "LLM должна вернуть ровно одно решение: "
            "DECISION: PROCEED или DECISION: STOP"
        )

    return matches[0].upper()


def run_agent(model_path, output_path, samples):

    check_paths(model_path, output_path)

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise RuntimeError(
            "Не найден OPENROUTER_API_KEY в .env"
        )

    results_dir = PROJECT_DIR / "results"
    docs_dir = PROJECT_DIR / "docs"

    results_dir.mkdir(
        parents=True, exist_ok=True
    )

    docs_dir.mkdir(
        parents=True, exist_ok=True
    )

    name = model_path.stem

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    parser_report = (
        results_dir / f"{name}_parser_report.json"
    )

    metrics_report = (
        results_dir / f"{name}_metrics.json"
    )

    log_path = (
        docs_dir /
        f"ONNX_промпт-лог_{timestamp}.md"
    )

    analysis_path = (
        docs_dir /
        f"ONNX_анализ_агента_{timestamp}.md"
    )

    log = AgentLog(log_path)

    try:
        llm = ChatOpenAI(
            model=MODEL_NAME,
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=0.2,
            timeout=180,
            max_retries=2
        )

        print("-" * 60)
        print("LLM-АГЕНТ ДЛЯ КВАНТОВАНИЯ ONNX")
        print("-" * 60)

        print("Входная модель:", model_path)
        print("Выходная модель:", output_path)

        print("\n[1] Анализ модели")

        info = inspect_model(model_path)
        save_report(info, parser_report)

        summary = {
            "graph_name": info["graph_name"],
            "total_nodes": info["total_nodes"],
            "candidates": info["candidates"]
        }

        summary_json = json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        )

        log.add(
            "Результат инструмента inspect_model",
            summary_json
        )

        if not info["candidates"]:
            raise RuntimeError(
                "Подходящие веса для квантования не найдены"
            )

        print("\n[2] Решение LLM")

        system_prompt = (
            "Ты AI-агент, помогающий управлять "
            "квантованием весов ONNX-моделей. "
            "Получишь результат программного парсера. "
            "Проверь, что найдены постоянные "
            "FP32/FP16-веса операций MatMul, "
            "Gemm или Conv. "
            "Если найденные кандидаты соответствуют "
            "этим условиям, разреши квантование. "
            "В противном случае останови процесс. "
            "Первая строка ответа должна быть "
            "строго 'DECISION: PROCEED' или "
            "'DECISION: STOP'. "
            "После неё объясни решение по-русски. "
            "Не придумывай сведения о модели."
        )

        decision_answer = ask_llm(
            llm,
            log,
            "Анализ модели",
            system_prompt,
            "Результат парсера:\n\n" + summary_json
        )

        decision = parse_decision(
            decision_answer
        )

        print("Решение:", decision)

        if decision == "STOP":
            print("Агент остановил обработку.")
            return

        print("\n[3] INT8-квантование")

        quantize_model(
            input_path=model_path,
            output_path=output_path,
            candidates=info["candidates"]
        )

        log.add(
            "Результат инструмента quantize_model",
            "Успешно создан INT8 ONNX-файл.\n"
            f"Количество преобразованных узлов: "
            f"{len(info['candidates'])}"
        )

        print("\n[4] ONNX Checker и ONNX Runtime")

        metrics = validate_and_compare(
            original_path=model_path,
            quantized_path=output_path,
            num_samples=samples,
            report_path=metrics_report
        )

        metrics_for_llm = {
            key: value
            for key, value in metrics.items()
            if key not in (
                "original_model",
                "quantized_model"
            )
        }

        metrics_json = json.dumps(
            metrics_for_llm,
            ensure_ascii=False,
            indent=2
        )

        log.add(
            "Результат инструмента validate_and_compare",
            metrics_json
        )

        print("\n[5] Анализ результатов через LLM")

        reflection_system = (
            "Ты AI-агент для технической оценки "
            "INT8-квантования ONNX-моделей. "
            "Объясни полученные численные результаты: "
            "размеры, процент сжатия, MAE, RMSE, "
            "максимальное отклонение и argmax. "
            "Укажи ограничения метода. "
            "MAE не измеряет систематическое смещение. "
            "Не предполагай нормализацию выходов. "
            "Не выдавай argmax-согласованность "
            "за accuracy по размеченным данным. "
            "Не утверждай, что модель ускорилась, "
            "поскольку производительность не измерялась. "
            "Не придумывай дополнительные измерения."
        )

        analysis = ask_llm(
            llm,
            log,
            "Анализ после квантования",
            reflection_system,
            "Результаты проверяющего инструмента:\n\n"
            + metrics_json
        )

        analysis_path.write_text(
            "# Анализ квантования LLM-агентом\n\n"
            + analysis
            + "\n",
            encoding="utf-8"
        )

        print("\n" + "-" * 60)
        print("LLM-АГЕНТ ЗАВЕРШИЛ РАБОТУ")
        print("-" * 60)

        print("INT8-модель:", output_path)
        print("Промпт-лог:", log_path)
        print("Анализ LLM:", analysis_path)
        print("Метрики:", metrics_report)

    except Exception as error:
        log.add(
            "Ошибка выполнения",
            f"{type(error).__name__}: {error}"
        )
        raise

    finally:
        log.save()

def main():
    parser = argparse.ArgumentParser(
        description="LLM-агент для квантования ONNX"
    )

    parser.add_argument(
        "--model",
        required=True,
        help="Путь к исходной модели"
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Путь к новой INT8-модели"
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=50,
        help="Число тестовых запусков"
    )

    args = parser.parse_args()

    if args.samples <= 0:
        parser.error("--samples должен быть > 0")

    model_path = resolve_path(args.model)

    if args.output:
        output_path = resolve_path(args.output)
    else:
        output_path = default_output_path(
            model_path
        )

    run_agent(
        model_path,
        output_path,
        args.samples
    )


if __name__ == "__main__":
    main()