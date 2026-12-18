import argparse
import json
from pathlib import Path

import onnx
from onnx import TensorProto


SUPPORTED_OPERATIONS = {
    "MatMul",
    "Gemm",
    "Conv"
}

SUPPORTED_TYPES = {
    TensorProto.FLOAT,
    TensorProto.FLOAT16
}


def get_quantization_axis(node):
    if node.op_type == "Conv":
        return 0

    if node.op_type == "MatMul":
        return 1

    if node.op_type == "Gemm":
        trans_b = 0

        for attribute in node.attribute:
            if attribute.name == "transB":
                trans_b = attribute.i

        return 0 if trans_b == 1 else 1

    return None


def inspect_model(model_path):
    model_path = Path(model_path)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Файл модели не найден: {model_path}"
        )

    model = onnx.load(str(model_path))
    onnx.checker.check_model(model)

    graph = model.graph

    initializers = {
        tensor.name: tensor
        for tensor in graph.initializer
    }

    candidates = []
    nodes_info = []

    for index, node in enumerate(graph.node):

        node_name = node.name or f"node_{index}"

        nodes_info.append({
            "name": node_name,
            "operation": node.op_type,
            "inputs": list(node.input),
            "outputs": list(node.output)
        })

        if node.op_type not in SUPPORTED_OPERATIONS:
            continue

        if len(node.input) < 2:
            continue

        weight_name = node.input[1]

        if weight_name not in initializers:
            continue

        weight = initializers[weight_name]

        if weight.data_type not in SUPPORTED_TYPES:
            continue

        shape = list(weight.dims)

        if node.op_type in {"MatMul", "Gemm"}:
            if len(shape) != 2:
                continue

        if node.op_type == "Conv":
            if len(shape) < 3:
                continue

        if any(dimension <= 0 for dimension in shape):
            continue

        axis = get_quantization_axis(node)

        candidates.append({
            "node_name": node_name,
            "operation": node.op_type,
            "weight_name": weight_name,
            "shape": shape,
            "dtype": TensorProto.DataType.Name(
                weight.data_type
            ),
            "quantization_axis": axis,
            "channels": shape[axis]
        })

    result = {
        "model_path": str(model_path.resolve()),
        "graph_name": graph.name,
        "total_nodes": len(graph.node),
        "total_initializers": len(initializers),
        "nodes": nodes_info,
        "candidates": candidates
    }

    return result


def save_report(info, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    output_path.write_text(
        json.dumps(
            info,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print(f"\nОтчёт сохранён: {output_path}")


def main():
    argument_parser = argparse.ArgumentParser(
        description="Поиск квантируемых весов ONNX"
    )

    argument_parser.add_argument(
        "--model",
        default="models/model.onnx",
        help="Путь к исходной ONNX-модели"
    )

    argument_parser.add_argument(
        "--output",
        default="results/parser_report.json",
        help="Путь к JSON-отчёту"
    )

    args = argument_parser.parse_args()

    info = inspect_model(args.model)

    print("=" * 55)
    print("КР1 — ПАРСЕР ONNX")
    print("=" * 55)

    print(f"Граф: {info['graph_name']}")
    print(f"Количество узлов: {info['total_nodes']}")
    print(
        "Количество постоянных тензоров:",
        info["total_initializers"]
    )

    print("\nОперации модели:")

    for node in info["nodes"]:
        print(
            f"  {node['name']}: "
            f"{node['operation']}"
        )

    print(
        "\nНайдено квантируемых тензоров:",
        len(info["candidates"])
    )

    for candidate in info["candidates"]:
        print("\nНайден подходящий вес:")
        print("  Узел:", candidate["node_name"])
        print("  Операция:", candidate["operation"])
        print("  Название:", candidate["weight_name"])
        print("  Форма:", candidate["shape"])
        print("  Тип:", candidate["dtype"])
        print(
            "  Ось квантования:",
            candidate["quantization_axis"]
        )
        print("  Каналов:", candidate["channels"])

    save_report(info, args.output)


if __name__ == "__main__":
    main()