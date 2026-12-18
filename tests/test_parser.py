import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

from create_demo_model import create_demo_model
from parser import inspect_model


def test_parser_finds_matmul_weights(tmp_path):
    model_path = tmp_path / "demo.onnx"
    create_demo_model(model_path)

    result = inspect_model(model_path)

    assert result["total_nodes"] == 2
    assert len(result["candidates"]) == 1

    weight = result["candidates"][0]

    assert weight["operation"] == "MatMul"
    assert weight["weight_name"] == "W"
    assert weight["shape"] == [4, 3]
    assert weight["dtype"] == "FLOAT"
    assert weight["quantization_axis"] == 1
    assert weight["channels"] == 3


def test_demo_model_runs_in_onnxruntime(tmp_path):
    model_path = tmp_path / "demo.onnx"
    create_demo_model(model_path)

    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"]
    )

    x = np.ones((1, 4), dtype=np.float32)
    output = session.run(None, {"X": x})[0]

    model = onnx.load(str(model_path))
    initializers = {
        item.name: numpy_helper.to_array(item)
        for item in model.graph.initializer
    }

    expected = (
        x @ initializers["W"]
        + initializers["B"]
    )

    assert output.shape == (1, 3)

    np.testing.assert_allclose(
        output,
        expected,
        rtol=1e-5,
        atol=1e-6
    )