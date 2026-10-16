"""Shared parsing for direct and blocked Conv3D profiler shapes."""

from __future__ import annotations


def clean_shape_string(value: object) -> str:
    return str(value).strip().strip('()"')


def shape_integers(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",")]


def canonical_convolution_shape(input_shapes: object, output_shapes: object) -> str:
    """Return logical ``(NCDHW) (OIDHW) -> (NCDHW)`` profiler shapes."""
    parts = [
        clean_shape_string(part)
        for part in clean_shape_string(input_shapes).split(";")
    ]
    if len(parts) < 2:
        raise ValueError(f"missing convolution weight shape: {input_shapes}")

    inputs = shape_integers(parts[0])
    weights = shape_integers(parts[1])
    outputs = shape_integers(clean_shape_string(output_shapes))

    if len(inputs) == len(weights) == len(outputs) == 5:
        logical_shapes = inputs, weights, outputs
    elif len(inputs) == 6 and len(weights) == 4 and len(outputs) == 6:
        n, depth, c1, height, width, c0 = inputs
        out_n, out_depth, out_c1, out_height, out_width, out_c0 = outputs
        if c1 <= 0 or weights[0] % c1:
            raise ValueError(f"invalid blocked Conv3D weight shape: {weights}")
        kernel = tuple(
            inputs[index] - outputs[index] + 1 for index in (1, 3, 4)
        )
        if any(value <= 0 for value in kernel) or (
            kernel[0] * kernel[1] * kernel[2] != weights[0] // c1
        ):
            raise ValueError("convolution is not an unpadded stride-1 shape")
        channels = c1 * c0
        out_channels = out_c1 * out_c0
        logical_shapes = (
            [n, channels, depth, height, width],
            [out_channels, channels, *kernel],
            [out_n, out_channels, out_depth, out_height, out_width],
        )
    else:
        raise ValueError(
            "unsupported convolution profiler shapes: "
            f"inputs={inputs}, weights={weights}, outputs={outputs}"
        )

    return " -> ".join(
        f"({','.join(map(str, dimensions))})" for dimensions in logical_shapes
    )


def convolution_has_bias(input_shapes: object, output_shapes: object) -> bool:
    """Read an explicit optional channel-bias operand, never infer it from Adds.

    Two-input historical Fconv tasks compute the bias-free kernel even when a
    separate Add later applies a layer bias. Unknown third operands are rejected
    rather than accidentally pairing them with either bias category.
    """
    parts = clean_shape_string(input_shapes).split(";")
    if len(parts) < 2 or len(parts) > 3:
        raise ValueError("expected activation, weights and optional channel bias")
    if len(parts) == 2 or clean_shape_string(parts[2]).strip().casefold() in {"", "n/a", "none", "null", "nan"}:
        return False
    outputs = shape_integers(clean_shape_string(output_shapes))
    if len(outputs) == 5:
        channels = outputs[1]
    elif len(outputs) == 6:
        channels = outputs[2] * outputs[5]
    else:
        raise ValueError("unsupported output shape for bias detection")
    if shape_integers(clean_shape_string(parts[2])) != [channels]:
        raise ValueError("bias must be a vector with one value per output channel")
    return True
