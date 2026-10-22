"""Conservative ownership of nearby profiler layout conversions.

CSV rows have no tensor addresses or invocation IDs. Match physical tensor
shape, format and dtype, stay within a device/stream, and never cross another
convolution. Ambiguous or shapeless tasks are deliberately left unassigned.
"""


def _parts(value):
    return [part.strip().strip('"').replace(" ", "")
            for part in str(value or "").strip().strip('"').split(";")]


def _tensors(row, side):
    shapes = _parts(row.get(f"{side} Shapes"))
    formats = _parts(row.get(f"{side} Formats"))
    dtype = next((row[key] for key in
                  (f"{side} Data Types", f"{side} Dtypes", f"{side} DTypes")
                  if key in row), "")
    dtypes = _parts(dtype)
    if not len(shapes) == len(formats) == len(dtypes):
        return []
    result = []
    for shape, fmt, dtype in zip(shapes, formats, dtypes):
        try:
            dims = tuple(int(n) for n in shape.split(","))
        except ValueError:
            return []
        if not dims or any(n <= 0 for n in dims) or fmt in ("", "N/A", "nan") or dtype in ("", "N/A", "nan"):
            return []
        result.append((dims, fmt.upper(), dtype.upper()))
    return result


def conv3d_ops_nn_layout_assignments(rows, conv3d_ops_nn_positions, name_col="Op Name", type_col="OP Type"):
    """Return exclusive conversion assignments and ambiguous convolution positions.

    Examine only offsets -3,-2,-1,+1. Before a convolution, a conversion's
    output must exactly match an input tensor; after it, its input must match
    the convolution output. A convolution between the rows is an ownership
    barrier, including on the same stream. Multiple remaining owners means
    insufficient evidence: no owner is chosen and all candidate convolutions
    are flagged for exclusion from per-shape performance statistics. TransData MemSet rows lack
    tensor metadata and cannot safely be attributed from this CSV.
    """
    def lane(row):
        return tuple(str(row.get(k, "")) for k in ("Device_id", "Device ID", "Device Id", "Stream ID", "Stream Id", "Stream_id"))

    def convolution(row):
        return (str(row.get(type_col, "")).strip().casefold() in {"conv3dv2", "fconv"}
                or str(row.get(name_col, "")).strip().casefold() in {"conv3dv2", "fconv"})

    owners = {}
    assignments = {int(i): set() for i in conv3d_ops_nn_positions}
    for position in assignments:
        conv = rows[position]
        for neighbour in (position - 3, position - 2, position - 1, position + 1):
            if not 0 <= neighbour < len(rows):
                continue
            candidate = rows[neighbour]
            if "transdata" not in str(candidate.get(name_col, "")).casefold() or lane(conv) != lane(candidate):
                continue
            lo, hi = sorted((position, neighbour))
            if any(convolution(rows[i]) and lane(rows[i]) == lane(conv)
                   for i in range(lo + 1, hi)):
                continue
            inputs, outputs = _tensors(candidate, "Input"), _tensors(candidate, "Output")
            if len(inputs) != 1 or len(outputs) != 1 or inputs[0] == outputs[0]:
                continue
            matches = (outputs[0] in _tensors(conv, "Input") if neighbour < position
                       else inputs[0] in _tensors(conv, "Output"))
            if matches:
                owners.setdefault(neighbour, []).append(position)
    ambiguous = set()
    for neighbour, candidates in owners.items():
        if len(candidates) == 1:
            assignments[candidates[0]].add(neighbour)
        else:
            ambiguous.update(candidates)
    return assignments, ambiguous
