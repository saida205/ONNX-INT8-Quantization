import json

import pytest

from create_demo_model import create_demo_model
from quantizer import quantize_model
from validator import validate_and_compare


def test_export_and_inference(tmp_path):

    original = tmp_path / "model.onnx"
    quantized = tmp_path / "model_int8.onnx"
    report_file = tmp_path / "metrics.json"

    create_demo_model(original)

    quantize_model(
        original,
        quantized
    )

    report = validate_and_compare(
        original,
        quantized,
        num_samples=20,
        report_path=report_file
    )

    assert quantized.is_file()
    assert report["onnx_checker"] == "OK"
    assert report["onnxruntime"] == "OK"

    assert report["test_samples"] == 20
    assert report["output_metrics"]["mae"] < 0.02

    assert (
        report["output_metrics"]["max_absolute_error"]
        >= 0
    )

    assert report_file.is_file()


def test_report_is_valid_json(tmp_path):

    original = tmp_path / "model.onnx"
    quantized = tmp_path / "model_int8.onnx"
    report_file = tmp_path / "metrics.json"

    create_demo_model(original)
    quantize_model(original, quantized)

    validate_and_compare(
        original,
        quantized,
        num_samples=5,
        report_path=report_file
    )

    data = json.loads(
        report_file.read_text(encoding="utf-8")
    )

    assert "original_size_bytes" in data
    assert "quantized_size_bytes" in data
    assert "output_metrics" in data

    assert data["original_size_bytes"] > 0
    assert data["quantized_size_bytes"] > 0


def test_identical_models_have_zero_error(tmp_path):

    original = tmp_path / "model.onnx"
    create_demo_model(original)

    report = validate_and_compare(
        original,
        original,
        num_samples=5,
        report_path=tmp_path / "identical.json"
    )

    assert report["output_metrics"]["mae"] == 0.0
    assert report["output_metrics"]["rmse"] == 0.0
    assert report["size_reduction_percent"] == 0.0


def test_missing_model_raises_error(tmp_path):

    with pytest.raises(FileNotFoundError):
        validate_and_compare(
            tmp_path / "missing.onnx",
            tmp_path / "missing_int8.onnx"
        )