from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def create_demo_model(output_path="models/model.onnx"):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    x = helper.make_tensor_value_info(
        "X", TensorProto.FLOAT, [1, 4]
    )

    y = helper.make_tensor_value_info(
        "Y", TensorProto.FLOAT, [1, 3]
    )

    rng = np.random.default_rng(42)
    weights = rng.normal(
        loc=0.0,
        scale=0.4,
        size=(4, 3)
    ).astype(np.float32)

    bias = np.array(
        [0.1, -0.2, 0.3],
        dtype=np.float32
    )

    weight_tensor = numpy_helper.from_array(
        weights, name="W"
    )
    bias_tensor = numpy_helper.from_array(
        bias, name="B"
    )

    matmul = helper.make_node(
        "MatMul",
        inputs=["X", "W"],
        outputs=["Z"],
        name="dense_matmul"
    )

    add = helper.make_node(
        "Add",
        inputs=["Z", "B"],
        outputs=["Y"],
        name="add_bias"
    )

    graph = helper.make_graph(
        nodes=[matmul, add],
        name="DemoQuantizationGraph",
        inputs=[x],
        outputs=[y],
        initializer=[weight_tensor, bias_tensor]
    )

    model = helper.make_model(
        graph,
        producer_name="ONNX_Quantization_Lab",
        opset_imports=[
            helper.make_operatorsetid("", 13)
        ],
        ir_version=9
    )

    onnx.checker.check_model(model)
    onnx.save_model(model, str(output_path))

    print("Тестовая модель успешно создана.")
    print(f"Путь: {output_path.resolve()}")
    print("Операции: MatMul -> Add")
    print(f"Форма весов W: {weights.shape}")
    print(f"Тип весов: {weights.dtype}")

    return output_path


if __name__ == "__main__":
    create_demo_model()