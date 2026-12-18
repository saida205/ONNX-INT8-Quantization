import argparse
from pathlib import Path

from parser import inspect_model, save_report
from quantizer import quantize_model
from validator import validate_and_compare


PROJECT_DIR = Path(__file__).resolve().parent


def resolve_path(value):
    path = Path(value).expanduser()

    if path.is_absolute():
        return path.resolve()

    return (PROJECT_DIR / path).resolve()


def default_output_path(model_path):
    return PROJECT_DIR / "models" / (
        model_path.stem + "_int8.onnx"
    )


def check_paths(model_path, output_path):
    if not model_path.is_file():
        raise FileNotFoundError(
            f"ONNX-модель не найдена: {model_path}"
        )

    if model_path.suffix.lower() != ".onnx":
        raise ValueError(
            "Исходный файл должен иметь расширение .onnx"
        )

    if model_path == output_path:
        raise ValueError(
            "Исходный и выходной файлы должны различаться"
        )


def run_pipeline(
    model_path,
    output_path,
    parser_report,
    metrics_report,
    samples=50
):

    print("-" * 60)
    print("ONNX INT8 QUANTIZATION TOOL")
    print("-" * 60)

    print("\nИсходная модель:", model_path)
    print("Выходная модель:", output_path)

    print("\n[КР1] Анализ ONNX-модели")

    info = inspect_model(model_path)

    save_report(info, parser_report)

    candidates = info["candidates"]

    print("Название графа:", info["graph_name"])
    print("Узлов:", info["total_nodes"])
    print("Квантируемых тензоров:", len(candidates))

    for candidate in candidates:
        print(
            f"  {candidate['weight_name']} | "
            f"{candidate['operation']} | "
            f"{candidate['shape']} | "
            f"{candidate['dtype']} | "
            f"axis={candidate['quantization_axis']}"
        )

    if not candidates:
        raise RuntimeError(
            "Не найдены поддерживаемые постоянные "
            "FP32/FP16-веса операций MatMul, Gemm или Conv"
        )

    print("\n[КР2] Per-channel INT8-квантование")

    quantize_model(
        input_path=model_path,
        output_path=output_path,
        candidates=candidates
    )

    print("\n[КР3] Проверка ONNX Runtime")

    metrics = validate_and_compare(
        original_path=model_path,
        quantized_path=output_path,
        num_samples=samples,
        report_path=metrics_report
    )

    print("\n" + "-" * 60)
    print("Конвертация успешно завершена")
    print("-" * 60)

    print("ONNX Checker:", metrics["onnx_checker"])
    print("ONNX Runtime:", metrics["onnxruntime"])

    print(
        "Уменьшение размера:",
        f"{metrics['size_reduction_percent']:.2f}%"
    )

    print(
        "MAE:",
        f"{metrics['output_metrics']['mae']:.8f}"
    )

    print("Готовая модель:", output_path)
    print("Отчёт парсера:", parser_report)
    print("Отчёт проверки:", metrics_report)

    return metrics


def main():
    argument_parser = argparse.ArgumentParser(
        description=(
            "Инструмент квантования весов "
            "готовой ONNX-модели в INT8"
        )
    )

    argument_parser.add_argument(
        "--model",
        required=True,
        help="Путь к исходной FP32/FP16 ONNX-модели"
    )

    argument_parser.add_argument(
        "--output",
        default=None,
        help="Путь для сохранения INT8-модели"
    )

    argument_parser.add_argument(
        "--samples",
        type=int,
        default=50,
        help="Число проверочных запусков"
    )

    args = argument_parser.parse_args()

    if args.samples <= 0:
        argument_parser.error(
            "--samples должен быть больше нуля"
        )

    model_path = resolve_path(args.model)

    if args.output:
        output_path = resolve_path(args.output)
    else:
        output_path = default_output_path(model_path)

    check_paths(model_path, output_path)

    results_dir = PROJECT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    model_name = model_path.stem

    parser_report = (
        results_dir / f"{model_name}_parser_report.json"
    )

    metrics_report = (
        results_dir / f"{model_name}_metrics.json"
    )

    run_pipeline(
        model_path=model_path,
        output_path=output_path,
        parser_report=parser_report,
        metrics_report=metrics_report,
        samples=args.samples
    )


if __name__ == "__main__":
    main()