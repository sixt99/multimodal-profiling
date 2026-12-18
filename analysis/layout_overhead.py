"""Attribute profiler layout conversions to neighbouring convolutions."""

from functools import lru_cache
from math import prod

from analysis.trace_shapes import canonical_convolution_shape, convolution_has_bias


def _parts(value):
    return [part.strip().strip('"').replace(" ", "")
            for part in str(value or "").strip().strip('"').split(";")]


def _tensors(row, side):
    dtype = next((row[key] for key in
                  (f"{side} Data Types", f"{side} Dtypes", f"{side} DTypes")
                  if key in row), "")
    return _parse_tensors(row.get(f"{side} Shapes"), row.get(f"{side} Formats"), dtype)


@lru_cache(maxsize=8192)
def _parse_tensors(shape_text, format_text, dtype_text):
    shapes, formats, dtypes = map(_parts, (shape_text, format_text, dtype_text))
    if not len(shapes) == len(formats) == len(dtypes):
        return ()
    result = []
    for shape, fmt, dtype in zip(shapes, formats, dtypes):
        try:
            dims = tuple(int(n) for n in shape.strip("()").split(","))
        except ValueError:
            return ()
        if not dims or any(n <= 0 for n in dims) or fmt in ("", "N/A", "nan") or dtype in ("", "N/A", "nan"):
            return ()
        result.append((dims, fmt.upper(), dtype.upper()))
    return tuple(result)


def conv3d_ops_nn_layout_assignments(rows, conv3d_ops_nn_positions, name_col="Op Name", type_col="OP Type"):
    """Match same-lane conversion chains using physical tensor signatures."""
    def lane(row):
        return tuple(str(row.get(k, "")) for k in (
            "Device_id", "Device ID", "Device Id", "Stream ID", "Stream Id", "Stream_id",
        ))

    def transdata(position):
        return "transdata" in str(rows[position].get(name_col, "")).casefold()

    def convolution_cast(position):
        row = rows[position]
        name = str(row.get(name_col, "")).casefold()
        return name.startswith("aclnnconvolution_") and str(row.get(type_col, "")).casefold() == "cast"

    def memset(position):
        row = rows[position]
        return str(row.get(type_col, "")).casefold() in {"memset", "transdata_memset"}

    previous_on_lane = {}
    next_on_lane = {}
    last = {}
    for position, row in enumerate(rows):
        key = lane(row)
        if key in last:
            previous_on_lane[position] = last[key]
            next_on_lane[last[key]] = position
        last[key] = position

    owners = {}
    assignments = {int(i): set() for i in conv3d_ops_nn_positions}
    dense_formats = {"NCDHW", "ND"}
    for position in assignments:
        for before, neighbours in ((True, previous_on_lane), (False, next_on_lane)):
            tensors = set(_tensors(rows[position], "Input" if before else "Output"))
            neighbour = neighbours.get(position)
            while neighbour is not None and (transdata(neighbour) or convolution_cast(neighbour)):
                inputs, outputs = _tensors(rows[neighbour], "Input"), _tensors(rows[neighbour], "Output")
                if len(inputs) == len(outputs) == 1 and inputs[0] != outputs[0]:
                    matched, upstream = (outputs[0], inputs[0]) if before else (inputs[0], outputs[0])
                    if matched in tensors:
                        src, dst = inputs[0][1], outputs[0][1]
                        # At a boundary, unpacking belongs to the blocked
                        # producer and packing to the blocked consumer.
                        preferred = ((src in dense_formats and dst.startswith(("NDC1HWC0", "FRACTAL_Z_3D")))
                                     if before else
                                     (src.startswith("NDC1HWC0") and dst in dense_formats))
                        owners.setdefault(neighbour, []).append((preferred, position))
                        if convolution_cast(neighbour):
                            tensors.add(upstream)
                neighbour = neighbours.get(neighbour)

    ambiguous = set()
    for neighbour, candidates in owners.items():
        preferred = [position for matches_direction, position in candidates if matches_direction]
        candidates = preferred or [position for _, position in candidates]
        if len(candidates) != 1:
            ambiguous.update(candidates)
            continue
        owner = candidates[0]
        assignments[owner].add(neighbour)
        preceding = previous_on_lane.get(neighbour)
        if preceding is not None and transdata(preceding) and memset(preceding):
            prefix = str(rows[preceding][name_col]).casefold().removesuffix("_memset")
            if str(rows[neighbour][name_col]).casefold() in {prefix, prefix + "_transdata"}:
                assignments[owner].add(preceding)
    return assignments, ambiguous


def convolution_trace_shape(rows, position, conversions):
    """Recover logical dimensions from the matched dense sides of TransData."""
    row = rows[position]
    input_shapes, output_shapes = row["Input Shapes"], row["Output Shapes"]
    inputs, outputs = _tensors(row, "Input"), _tensors(row, "Output")
    if len(inputs) < 2 or len(outputs) != 1 or len(inputs[0][0]) != 6:
        return (canonical_convolution_shape(input_shapes, output_shapes),
                convolution_has_bias(input_shapes, output_shapes))

    n, depth, c1, height, width, c0 = inputs[0][0]
    out_n, out_depth, out_c1, out_height, out_width, out_c0 = outputs[0][0]
    logical_input = logical_output = logical_weight = None
    dense_formats = {"NCDHW", "ND"}
    bias = inputs[2][0] if len(inputs) == 3 else None

    for neighbour in sorted(conversions):
        src, dst = _tensors(rows[neighbour], "Input"), _tensors(rows[neighbour], "Output")
        if len(src) != 1 or len(dst) != 1:
            continue
        if neighbour < position and src[0][1] in dense_formats and len(src[0][0]) == 5:
            if dst[0] == inputs[0]:
                logical_input = src[0][0]
            elif dst[0] == inputs[1]:
                logical_weight = src[0][0]
        elif neighbour > position and src == outputs and dst[0][1] in dense_formats and len(dst[0][0]) == 5:
            logical_output = dst[0][0]

    if logical_input is None:
        input_channels = logical_weight[1] if logical_weight else c1 * c0
        logical_input = (n, input_channels, depth, height, width)
    if logical_output is None:
        output_channels = bias[0] if bias and len(bias) == 1 else out_c1 * out_c0
        if logical_weight is not None:
            output_channels = logical_weight[0]
        logical_output = (out_n, output_channels, out_depth, out_height, out_width)
    if logical_weight is None:
        kernel = tuple(logical_input[i] - logical_output[i] + 1 for i in (2, 3, 4))
        logical_weight = (logical_output[1], logical_input[1], *kernel)
    if (len(inputs[1][0]) != 4 or any(d <= 0 for shape in (logical_input, logical_weight, logical_output) for d in shape)
            or logical_input[0] != logical_output[0]
            or logical_weight[:2] != (logical_output[1], logical_input[1])
            or logical_input[1] > c1 * c0 or logical_output[1] > out_c1 * out_c0
            or prod(logical_weight[2:]) * c1 != inputs[1][0][0]
            or (bias is not None and bias != (logical_output[1],))):
        raise ValueError("inconsistent logical and blocked convolution shapes")
    return " -> ".join(f"({','.join(map(str, dims))})" for dims in (
        logical_input, logical_weight, logical_output,
    )), bias is not None


def convolution_layout_stage(row):
    """Classify a matched task by its physical layout transition."""
    if str(row.get("OP Type", "")).casefold() == "transdata":
        source, target = (_parts(row.get(f"{side} Formats"))[0].upper().split(":")[0]
                          for side in ("Input", "Output"))
        return {
            ("NCDHW", "NDC1HWC0"): "input_pack",
            ("NCDHW", "FRACTAL_Z_3D"): "weight_pack",
            ("NDC1HWC0", "NCDHW"): "output_unpack",
            ("ND", "NDC1HWC0"): "input_pack",
            ("ND", "FRACTAL_Z_3D"): "weight_pack",
            ("NDC1HWC0", "ND"): "output_unpack",
        }.get((source, target), "other")
    return "other"
