import argparse
import copy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from parser import inspect_model


def quantize_per_channel(weights, axis):
    data = np.asarray(weights, dtype=np.float32)

    if data.ndim < 2 or not (0 <= axis < data.ndim):
        raise ValueError("Неверная форма весов или ось")

    if not np.isfinite(data).all():
        raise ValueError("Веса содержат NaN или Infinity")

    reduction_axes = tuple(
        i for i in range(data.ndim)
        if i != axis
    )

    max_abs = np.max(
        np.abs(data),
        axis=reduction_axes
    )

    scales = np.where(
        max_abs > 0,
        max_abs / 127.0,
        1.0
    ).astype(np.float32)

    broadcast_shape = [1] * data.ndim
    broadcast_shape[axis] = data.shape[axis]

    normalized = data / scales.reshape(
        broadcast_shape
    )

    quantized = np.clip(
        np.rint(normalized),
        -127,
        127
    ).astype(np.int8)

    return quantized, scales


def quantize_model(
    input_path,
    output_path,
    candidates=None
):
    input_path = Path(input_path)
    output_path = Path(output_path)

    model = onnx.load(str(input_path))
    onnx.checker.check_model(model)

    opset = next(
        (
            item.version
            for item in model.opset_import
            if item.domain in ("", "ai.onnx")
        ),
        None
    )

    if opset is None or opset < 13:
        raise ValueError(
            "Требуется ONNX opset 13 или новее"
        )

    if candidates is None:
        info = inspect_model(input_path)
        candidates = info["candidates"]

    selected = {
        (c["node_name"], c["weight_name"]): c
        for c in candidates
    }

    if not selected:
        raise ValueError(
            "Парсер не нашёл весов для квантования"
        )

    graph = model.graph

    initializers = {
        tensor.name: tensor
        for tensor in graph.initializer
    }

    used_names = set(initializers)

    for value in (
        list(graph.input)
        + list(graph.output)
        + list(graph.value_info)
    ):
        used_names.add(value.name)

    for node in graph.node:
        used_names.add(node.name)
        used_names.update(node.input)
        used_names.update(node.output)

    def unique_name(base):
        name = base
        index = 1

        while name in used_names:
            name = f"{base}_{index}"
            index += 1

        used_names.add(name)
        return name

    new_nodes = []
    new_initializers = []
    converted = []

    for index, source_node in enumerate(graph.node):
        node = copy.deepcopy(source_node)

        node_name = node.name or f"node_{index}"

        weight_name = (
            node.input[1]
            if len(node.input) > 1
            else None
        )

        candidate = selected.get(
            (node_name, weight_name)
        )

        if candidate is None:
            new_nodes.append(node)
            continue

        original = initializers[weight_name]
        weights = numpy_helper.to_array(original)

        axis = int(candidate["quantization_axis"])

        qweights, scales = quantize_per_channel(
            weights,
            axis
        )

        base = f"{node_name}_{weight_name}"

        q_name = unique_name(base + "_int8")
        scale_name = unique_name(base + "_scale")
        zero_name = unique_name(base + "_zero_point")
        dq_output = unique_name(base + "_dequantized")

        new_initializers.extend([
            numpy_helper.from_array(
                qweights,
                name=q_name
            ),
            numpy_helper.from_array(
                scales,
                name=scale_name
            ),
            numpy_helper.from_array(
                np.zeros(
                    scales.shape,
                    dtype=np.int8
                ),
                name=zero_name
            )
        ])

        dq_node = helper.make_node(
            "DequantizeLinear",
            inputs=[q_name, scale_name, zero_name],
            outputs=[dq_output],
            name=unique_name(
                base + "_DequantizeLinear"
            ),
            axis=axis
        )

        new_nodes.append(dq_node)

        replacement = dq_output

        if original.data_type == TensorProto.FLOAT16:
            replacement = unique_name(
                base + "_fp16"
            )

            cast_node = helper.make_node(
                "Cast",
                inputs=[dq_output],
                outputs=[replacement],
                name=unique_name(
                    base + "_Cast"
                ),
                to=TensorProto.FLOAT16
            )

            new_nodes.append(cast_node)

        node.input[1] = replacement

        new_nodes.append(node)
        converted.append(weight_name)

    if not converted:
        raise ValueError(
            "Ни один весовой тензор не преобразован"
        )

    graph.ClearField("node")
    graph.node.extend(new_nodes)

    referenced = {
        name
        for node in graph.node
        for name in node.input
    }

    referenced.update(
        value.name for value in graph.input
    )
    referenced.update(
        value.name for value in graph.output
    )

    keep_initializers = [
        copy.deepcopy(tensor)
        for tensor in graph.initializer
        if tensor.name in referenced
    ]

    graph.ClearField("initializer")
    graph.initializer.extend(keep_initializers)
    graph.initializer.extend(new_initializers)

    onnx.checker.check_model(model)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    onnx.save(model, str(output_path))

    print(
        "Квантировано весовых тензоров:",
        len(converted)
    )

    print(
        "INT8-модель сохранена:",
        output_path.resolve()
    )

    return output_path


def main():
    argument_parser = argparse.ArgumentParser(
        description="КР2: квантование ONNX в INT8"
    )

    argument_parser.add_argument(
        "--model",
        default="models/model.onnx"
    )

    argument_parser.add_argument(
        "--output",
        default="models/model_int8.onnx"
    )

    args = argument_parser.parse_args()

    print("=" * 50)
    print("КР2 — КВАНТОВАНИЕ ВЕСОВ INT8")
    print("=" * 50)

    quantize_model(
        args.model,
        args.output
    )


if __name__ == "__main__":
    main()