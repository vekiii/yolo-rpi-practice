"""Static INT8 YOLOv8n with selected layer groups left in FP32 (sensitivity analysis).

Reuses saved calibration statistics. The calibrator profiles the FP32 source model,
so the saved per-tensor min/max values do not depend on which ops are later quantized.
"""

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import re

import numpy as np

from prepare_calibration import ROOT, load_manifest, read_images, TRAIN, VAL, sha256
from quantize_int8 import SOURCE, VERSIONS, inspect_graph, io_details, preprocess, write_json

REFERENCE = Path("models/tflite_int8_global_minmax")
GROUPS = ("backbone", "neck", "head", "head_box", "head_cls", "head_decode")


def classify_ops(path):
    """Map each source op index to backbone/neck and head_box/head_cls/head_decode."""
    from ai_edge_litert import schema_py_generated as schema
    from ai_edge_quantizer.utils import tfl_flatbuffer_utils

    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(path.read_bytes(), 0))
    if len(model.subgraphs) != 1:
        raise ValueError("Expected one subgraph")
    codes = {value: name for name, value in vars(schema.BuiltinOperator).items() if isinstance(value, int)}
    graph = model.subgraphs[0]
    ops, head_concats = [], 0
    for index, op in enumerate(graph.operators):
        code = model.operatorCodes[op.opcodeIndex]
        name = codes.get(max(code.builtinCode, code.deprecatedBuiltinCode), "UNKNOWN")
        scope = tfl_flatbuffer_utils.get_op_scope(op, graph.tensors)
        # First Ultralytics module index in the scope: 0-9 backbone, 10-21 neck, 22 Detect.
        match = re.search(r"DetectionModel_model/[^/;]*?_(\d+)(?=[/;]|$)", scope)
        layer = int(match.group(1)) if match else None
        if layer is not None and layer <= 9:
            group = "backbone"
        elif layer is not None and layer <= 21:
            group = "neck"
        else:
            # Detect ops follow graph order: box branch (cv2) ending in a concat,
            # class branch (cv3) ending in a concat, then DFL and box/class decoding.
            group = ("head_box", "head_cls", "head_decode")[min(head_concats, 2)]
            if name == "CONCATENATION" and group != "head_decode":
                head_concats += 1
        ops.append(dict(index=index, operation=name, scope=scope, group=group))
    if head_concats != 2 or len({op["scope"] for op in ops}) != len(ops):
        raise ValueError("Unexpected Detect structure or non-unique op scopes")
    return ops


def selected(op, groups):
    return op["group"] in groups or ("head" in groups and op["group"].startswith("head_"))


def run(output, groups, qsv_path, threads):
    from ai_edge_litert.interpreter import Interpreter
    from ai_edge_quantizer import qtyping, quantizer, recipe
    from ai_edge_quantizer.utils import calibration_utils

    packages = {name: version(name) for name in VERSIONS}
    if packages != VERSIONS:
        raise ValueError(f"Unexpected installed versions: {packages}. Expected: {VERSIONS}")
    source_hash = sha256(SOURCE)
    contract = json.loads(SOURCE.with_suffix(".contract.json").read_text(encoding="utf-8"))
    if source_hash != contract["model_sha256"]:
        raise ValueError("FP32 model does not match the verified contract")

    reference = json.loads((REFERENCE / "inspection.json").read_text(encoding="utf-8"))
    qsvs, saved = calibration_utils.load_calibration_results(str(qsv_path))
    if (not qsvs or saved.get("provenance") != reference["provenance"]
            or saved.get("num_samples_calibrated") != reference["num_samples_calibrated"]
            or sha256(qsv_path) != reference["qsv_sha256"]):
        raise ValueError(f"{qsv_path} does not match {REFERENCE / 'inspection.json'}")

    ops = classify_ops(SOURCE)
    float_ops = [op for op in ops if selected(op, groups)]
    pattern = "^(?:" + "|".join(re.escape(op["scope"]) for op in float_ops) + ")$"

    qt = quantizer.Quantizer(str(SOURCE))
    qt.load_quantization_recipe(recipe.static_wi8_ai8())
    for op in (qtyping.TFLOperationName.INPUT, qtyping.TFLOperationName.OUTPUT):
        qt.update_quantization_recipe(regex=".*", operation_name=op,
                                      algorithm_key=recipe.AlgorithmName.NO_QUANTIZE)
    # Added last, so it overrides the INT8 config for the selected ops.
    qt.update_quantization_recipe(regex=pattern, operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
                                  algorithm_key=recipe.AlgorithmName.NO_QUANTIZE)

    provenance = dict(reference["provenance"])
    provenance.update(
        recipe=provenance["recipe"] + " + NO_QUANTIZE for the selected FP32 groups",
        fp32_groups=sorted(groups), reused_qsv=str(qsv_path), reused_qsv_sha256=sha256(qsv_path),
    )
    output.mkdir(parents=True, exist_ok=False)
    result = qt.quantize(calibration_result=qsvs)
    model = output / "yolov8n_int8_mixed.tflite"
    result.export_model(str(model), overwrite=False)
    write_json(output / "recipe.json", result.recipe)

    report = dict(
        provenance=provenance, num_samples_calibrated=saved["num_samples_calibrated"],
        model=str(model), model_bytes=model.stat().st_size, sha256=sha256(model),
        source_ops_by_group={g: dict(Counter(op["operation"] for op in ops if op["group"] == g))
                             for g in GROUPS[:2] + GROUPS[3:]},
        fp32_source_ops=[{k: op[k] for k in ("index", "operation", "group")} for op in float_ops],
        graph=inspect_graph(model),
    )
    try:
        interpreter = Interpreter(model_path=str(model), num_threads=threads)
        report["io"] = io_details(interpreter)
        manifest = load_manifest(read_images(TRAIN), read_images(VAL), sha256(TRAIN), ROOT, create=False)
        first = manifest["images"][0]
        interpreter.set_tensor(report["io"]["inputs"][0]["index"], preprocess(ROOT / first["local_path"]))
        interpreter.invoke()
        returned = interpreter.get_tensor(report["io"]["outputs"][0]["index"])
        if not np.isfinite(returned).all():
            raise ValueError("Model produced non-finite output")
        report["python_execution"] = {"status": "passed", "image_id": first["id"]}
    except Exception as error:
        report["python_execution"] = {"status": "failed", "error": str(error)}
        raise
    finally:
        write_json(output / "inspection.json", report)
    coverage = report["graph"]["convolution_coverage"]
    print(f"Created {model} ({model.stat().st_size} bytes); FP32 source ops: {len(float_ops)}; "
          f"INT8 convolutions: {coverage['int8_weights_and_activations']}/{coverage['total']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp32", nargs="+", choices=GROUPS, required=True,
                        help="Layer groups left in FP32; the rest stays static INT8")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory; must not exist")
    parser.add_argument("--qsv", type=Path, default=REFERENCE / "calibration_qsv.json")
    parser.add_argument("--threads", type=int, default=16, help="Python check threads")
    args = parser.parse_args()
    run(args.output_dir, set(args.fp32), args.qsv, args.threads)


if __name__ == "__main__":
    main()
