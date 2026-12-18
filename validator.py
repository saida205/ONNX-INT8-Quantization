import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


TENSOR_TYPES = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int32)": np.int32,
    "tensor(int64)": np.int64,
    "tensor(bool)": np.bool_
}


def create_test_inputs(session, rng):
    data = {}

    for item in session.get_inputs():

        if item.type not in TENSOR_TYPES:
            raise TypeError(
                f"Неподдерживаемый тип входа "
                f"{item.name}: {item.type}"
            )

        dtype = TENSOR_TYPES[item.type]

        shape = [
            dim if isinstance(dim, int) and dim > 0 else 1
            for dim in item.shape
        ]

        if np.issubdtype(dtype, np.floating):
            value = rng.normal(
                0.0, 1.0, size=shape
            ).astype(dtype)

        elif np.issubdtype(dtype, np.integer):
            value = rng.integers(
                0, 5, size=shape
            ).astype(dtype)

        elif dtype == np.bool_:
            value = rng.integers(
                0, 2, size=shape
            ).astype(np.bool_)

        else:
            raise TypeError(
                f"Неизвестный тип: {item.type}"
            )

        data[item.name] = value

    return data


def validate_and_compare(
    original_path,
    quantized_path,
    num_samples=50,
    report_path="results/metrics.json",
    seed=42
):
    original_path = Path(original_path)
    quantized_path = Path(quantized_path)

    if not original_path.is_file():
        raise FileNotFoundError(original_path)

    if not quantized_path.is_file():
        raise FileNotFoundError(quantized_path)

    if num_samples <= 0:
        raise ValueError(
            "Количество примеров должно быть больше 0"
        )

    print("\n[1] Проверка ONNX-файлов")

    onnx.checker.check_model(str(original_path))
    onnx.checker.check_model(str(quantized_path))

    print("ONNX Checker: OK")

    print("\n[2] Создание сессий ONNX Runtime")

    original_session = ort.InferenceSession(
        str(original_path),
        providers=["CPUExecutionProvider"]
    )

    quantized_session = ort.InferenceSession(
        str(quantized_path),
        providers=["CPUExecutionProvider"]
    )

    original_inputs = [
        (item.name, item.type)
        for item in original_session.get_inputs()
    ]

    quantized_inputs = [
        (item.name, item.type)
        for item in quantized_session.get_inputs()
    ]

    if original_inputs != quantized_inputs:
        raise ValueError(
            "У моделей различаются входы"
        )

    original_outputs = [
        item.name
        for item in original_session.get_outputs()
    ]

    quantized_outputs = [
        item.name
        for item in quantized_session.get_outputs()
    ]

    if original_outputs != quantized_outputs:
        raise ValueError(
            "У моделей различаются выходы"
        )

    print("ONNX Runtime: OK")
    print("Входы:", original_inputs)
    print("Выходы:", original_outputs)

    print("\n[3] Сравнение результатов инференса")

    rng = np.random.default_rng(seed)

    sum_absolute_error = 0.0
    sum_squared_error = 0.0
    max_absolute_error = 0.0
    total_values = 0

    matched_argmax = 0
    total_argmax = 0

    for _ in range(num_samples):

        inputs = create_test_inputs(
            original_session, rng
        )

        reference_outputs = original_session.run(
            None, inputs
        )

        quantized_outputs_data = quantized_session.run(
            None, inputs
        )

        for reference, result in zip(
            reference_outputs,
            quantized_outputs_data
        ):

            reference = np.asarray(
                reference, dtype=np.float64
            )

            result = np.asarray(
                result, dtype=np.float64
            )

            if reference.shape != result.shape:
                raise ValueError(
                    "Формы выходов не совпадают"
                )

            if not (
                np.isfinite(reference).all()
                and np.isfinite(result).all()
            ):
                raise ValueError(
                    "В выходах обнаружены NaN или Infinity"
                )

            difference = reference - result

            absolute_error = np.abs(difference)

            sum_absolute_error += float(
                np.sum(absolute_error)
            )

            sum_squared_error += float(
                np.sum(difference ** 2)
            )

            max_absolute_error = max(
                max_absolute_error,
                float(np.max(absolute_error))
            )

            total_values += difference.size

        first_reference = np.asarray(
            reference_outputs[0]
        )

        first_quantized = np.asarray(
            quantized_outputs_data[0]
        )

        if (
            first_reference.ndim >= 2
            and first_reference.shape[-1] > 1
        ):
            reference_indices = np.argmax(
                first_reference, axis=-1
            )

            quantized_indices = np.argmax(
                first_quantized, axis=-1
            )

            matched_argmax += int(
                np.sum(
                    reference_indices == quantized_indices
                )
            )

            total_argmax += reference_indices.size

    mae = sum_absolute_error / total_values

    rmse = np.sqrt(
        sum_squared_error / total_values
    )

    print("Тестовых запусков:", num_samples)
    print(f"MAE: {mae:.8f}")
    print(f"RMSE: {rmse:.8f}")
    print(
        f"Максимальное отклонение: "
        f"{max_absolute_error:.8f}"
    )

    original_size = original_path.stat().st_size
    quantized_size = quantized_path.stat().st_size

    reduction_percent = (
        (original_size - quantized_size)
        / original_size * 100.0
    )

    print("\n[4] Сравнение размеров")

    print(
        f"Исходная модель: {original_size} байт"
    )

    print(
        f"INT8-модель: {quantized_size} байт"
    )

    print(
        f"Уменьшение размера: "
        f"{reduction_percent:.2f}%"
    )

    report = {
        "original_model": str(original_path),
        "quantized_model": str(quantized_path),
        "onnx_checker": "OK",
        "onnxruntime": "OK",
        "test_samples": num_samples,
        "original_size_bytes": original_size,
        "quantized_size_bytes": quantized_size,
        "size_reduction_percent": round(
            reduction_percent, 4
        ),
        "output_metrics": {
            "mae": float(mae),
            "rmse": float(rmse),
            "max_absolute_error": float(
                max_absolute_error
            )
        }
    }

    if total_argmax > 0:
        agreement = (
            matched_argmax / total_argmax * 100.0
        )

        report["argmax_agreement_percent"] = (
            float(agreement)
        )

        print(
            f"Совпадение индекса максимума: "
            f"{agreement:.2f}%"
        )

    report_path = Path(report_path)

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n[5] Результат сохранён")
    print(report_path.resolve())

    return report


def main():
    parser = argparse.ArgumentParser(
        description="КР3: проверка и сравнение ONNX"
    )

    parser.add_argument(
        "--original",
        default="models/model.onnx"
    )

    parser.add_argument(
        "--quantized",
        default="models/model_int8.onnx"
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=50
    )

    parser.add_argument(
        "--output",
        default="results/metrics.json"
    )

    args = parser.parse_args()

    print("=" * 55)
    print("КР3 — ЭКСПОРТ И ИНФЕРЕНС ONNX")
    print("=" * 55)

    validate_and_compare(
        original_path=args.original,
        quantized_path=args.quantized,
        num_samples=args.samples,
        report_path=args.output
    )

    print("\nКР3 успешно завершён")


if __name__ == "__main__":
    main()