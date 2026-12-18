#!/usr/bin/env python3
"""Generate HPDC standalone Conv3D figures and reports from saved measurements."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.analyse_conv3d_sweep import analyse_csv
from artifact.hpdc2027.paths import commit_label, inference_inputs, standalone_results_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path,
                        help="Standalone CSV directory (default: results_<commit>_standalone beside this script)")
    parser.add_argument("--dtype", type=str.upper, choices=("FP32", "BF16"),
                        help="Analyze just one precision (default: both)")
    parser.add_argument("--get-data-from-inference-traces", action="store_true",
                        help="Use inference timings for ops-nn and Fconv and add _inference to output names")
    parser.add_argument("--inference-traces-dir", type=Path,
                        help="Override the sibling results_<commit>_inference directory")
    args = parser.parse_args()
    if args.inference_traces_dir and not args.get_data_from_inference_traces:
        parser.error("--inference-traces-dir requires --get-data-from-inference-traces")

    try:
        directory = (args.results_dir.expanduser().resolve() if args.results_dir
                     else standalone_results_dir(commit_label()))
        if directory.name.endswith("_inference"):
            parser.error("--results-dir must point to standalone measurements")
        dtypes = [args.dtype] if args.dtype else ["FP32", "BF16"]
        inputs = {dtype: directory / f"shapes_{dtype}.csv" for dtype in dtypes}
        for path in inputs.values():
            if not path.is_file() or not path.stat().st_size:
                parser.error(f"Missing standalone measurements: {path}. Run run_standalone.sh first "
                             "or use --dtype to select one precision.")

        traces_dir = args.inference_traces_dir
        if args.get_data_from_inference_traces and traces_dir is None:
            if directory.name.startswith("results_") and directory.name.endswith("_standalone"):
                sibling = directory.with_name(directory.name.removesuffix("_standalone") + "_inference")
                traces_dir = inference_inputs(sibling)

        suffix = "_inference" if args.get_data_from_inference_traces else ""
        for dtype, path in inputs.items():
            analyse_csv(
                path,
                directory / f"convolution_sweep_analysis_{dtype}{suffix}.png",
                directory / f"convolution_sweep_report_{dtype}{suffix}.txt",
                use_inference=args.get_data_from_inference_traces,
                traces_dir=traces_dir,
                expected_dtype=dtype,
            )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
