import numpy as np
import onnx
import onnxruntime as ort

from onnx import TensorProto, helper, numpy_helper

from create_demo_model import create_demo_model
from quantizer import (
    quantize_model,
    quantize_per_channel
)


def test_per_channel_quantization():

    weights = np.array([
        [1.0, -2.0, 0.0],
        [2.0, 4.0, 0.0]
    ], dtype=np.float32)

    qweights, scales = quantize_per_channel(
        weights,
        axis=1
    )

    assert qweights.dtype == np.int8
    assert qweights.shape == (2, 3)
    assert scales.shape == (3,)

    assert np.all(qweights >= -127)
    assert np.all(qweights <= 127)

    np.testing.assert_allclose(
        scales,
        [2 / 127, 4 / 127, 1.0],
        rtol=1e-5
    )

    assert np.all(qweights[:, 2] == 0)


def test_quantized_model_runs(tmp_path):

    original = tmp_path / "model.onnx"
    quantized = tmp_path / "model_int8.onnx"

    create_demo_model(original)
    quantize_model(original, quantized)

    model = onnx.load(str(quantized))
    onnx.checker.check_model(model)

    node_types = [
        node.op_type
        for node in model.graph.node
    ]

    assert "DequantizeLinear" in node_types
    assert "MatMul" in node_types

    int8_tensors = [
        tensor
        for tensor in model.graph.initializer
        if tensor.data_type == TensorProto.INT8
    ]

    assert len(int8_tensors) >= 1

    session_original = ort.InferenceSession(
        str(original),
        providers=["CPUExecutionProvider"]
    )

    session_quantized = ort.InferenceSession(
        str(quantized),
        providers=["CPUExecutionProvider"]
    )

    x = np.array(
        [[0.2, -0.1, 0.3, 0.5]],
        dtype=np.float32
    )

    output_original = session_original.run(
        None, {"X": x}
    )[0]

    output_quantized = session_quantized.run(
        None, {"X": x}
    )[0]

    assert output_original.shape == (
        output_quantized.shape
    )

    np.testing.assert_allclose(
        output_original,
        output_quantized,
        rtol=0.03,
        atol=0.02
    )


def test_fp16_weights_export(tmp_path):

    original = tmp_path / "fp16.onnx"
    quantized = tmp_path / "fp16_int8.onnx"

    weights = np.array([
        [0.25, -0.1],
        [0.5, 0.75]
    ], dtype=np.float16)

    x = helper.make_tensor_value_info(
        "X", TensorProto.FLOAT16, [1, 2]
    )

    y = helper.make_tensor_value_info(
        "Y", TensorProto.FLOAT16, [1, 2]
    )

    node = helper.make_node(
        "MatMul",
        ["X", "W"],
        ["Y"],
        name="fp16_matmul"
    )

    graph = helper.make_graph(
        [node],
        "FP16Graph",
        [x],
        [y],
        initializer=[
            numpy_helper.from_array(
                weights, name="W"
            )
        ]
    )

    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_operatorsetid("", 13)
        ],
        ir_version=9
    )

    onnx.save(model, str(original))

    quantize_model(original, quantized)

    result = onnx.load(str(quantized))
    onnx.checker.check_model(result)

    types = [
        node.op_type
        for node in result.graph.node
    ]

    assert "DequantizeLinear" in types
    assert "Cast" in types
    assert "MatMul" in types