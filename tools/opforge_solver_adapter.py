#!/usr/bin/env python3
"""Bridge external solver fields into OpForge operator-evidence JSON.

The module intentionally uses only the Python standard library. NumPy, PETSc,
FEniCSx, and mpi4py objects are accepted through duck-typed helper functions,
so the audit executable itself never depends on those solver installations.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


ORDERING = "z-major-y-x-components"
BOUNDARY_POLICIES = {"one_sided", "periodic", "dirichlet", "neumann"}


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def flatten_values(values: Any) -> list[float]:
    """Flatten nested Python/NumPy-like values into cell-major scalar values."""

    if hasattr(values, "tolist"):
        values = values.tolist()
    if _is_sequence(values):
        flattened: list[float] = []
        for value in values:
            flattened.extend(flatten_values(value))
        return flattened
    try:
        number = float(values)
    except (TypeError, ValueError) as error:
        raise TypeError(f"solver output contains a non-numeric value: {values!r}") from error
    if not math.isfinite(number):
        raise ValueError("solver output contains NaN or Inf")
    return [number]


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _cases(document: Any) -> list[dict[str, Any]]:
    if isinstance(document, Mapping) and "cases" in document:
        document = document["cases"]
    if isinstance(document, Mapping):
        document = [document]
    if not isinstance(document, list) or not all(isinstance(case, Mapping) for case in document):
        raise ValueError("evidence document must be an object or a cases array")
    return [dict(case) for case in document]


def load_template(path: str | Path) -> list[dict[str, Any]]:
    """Load an OpForge template and validate its basic case contract."""

    cases = _cases(_load_json(Path(path)))
    if not cases:
        raise ValueError("evidence template has no cases")
    for case in cases:
        for key in ("operator_id", "grid", "input", "output"):
            if key not in case:
                raise ValueError(f"template case is missing {key}")
        grid = case["grid"]
        output = case["output"]
        if not isinstance(grid, Mapping) or not isinstance(output, Mapping):
            raise ValueError("template grid and output must be objects")
        nx = int(grid["nx"])
        ny = int(grid.get("ny", nx))
        nz = int(grid.get("nz", ny))
        components = int(output["components"])
        expected = nx * ny * nz * components
        if expected < 1:
            raise ValueError(f"template case {case['operator_id']} has an invalid shape")
        if len(flatten_values(output.get("values", []))) not in (0, expected):
            raise ValueError(f"template output length is inconsistent for {case['operator_id']}")
    return cases


def _output_payload(payload: Any) -> dict[str, Any]:
    if isinstance(payload, Mapping) and "output" in payload:
        payload = payload["output"]
    if isinstance(payload, Mapping) and "values" in payload:
        return dict(payload)
    return {"values": payload}


def load_solver_outputs(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load output values from JSON or CSV.

    JSON accepts either ``{"operator_id": ..., "values": [...]}``, a
    ``{"cases": [...]}`` document, or a mapping from operator ID to values.
    CSV is accepted for a single-case template and must contain one numeric
    value per row (a header row named ``value`` is allowed).
    """

    source = Path(path)
    if source.suffix.lower() == ".csv":
        with source.open("r", encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream))
        values: list[float] = []
        for row in rows:
            if not row:
                continue
            if len(row) != 1 or row[0].strip().lower() == "value":
                if len(row) == 1 and row[0].strip().lower() == "value":
                    continue
                raise ValueError("CSV solver output must contain one value per row")
            values.extend(flatten_values(float(row[0])))
        return {"__single_case__": {"values": values}}

    document = _load_json(source)
    if isinstance(document, Mapping) and "cases" in document:
        result: dict[str, dict[str, Any]] = {}
        for case in _cases(document):
            operator_id = str(case.get("operator_id", ""))
            if not operator_id:
                raise ValueError("solver output case is missing operator_id")
            result[operator_id] = _output_payload(case)
        return result
    if isinstance(document, Mapping) and "operator_id" in document:
        operator_id = str(document["operator_id"])
        return {operator_id: _output_payload(document)}
    if isinstance(document, Mapping):
        return {str(operator_id): _output_payload(payload) for operator_id, payload in document.items()}
    raise ValueError("solver output JSON must be an object or cases array")


def _expected_length(case: Mapping[str, Any]) -> int:
    grid = case["grid"]
    output = case["output"]
    nx = int(grid["nx"])
    ny = int(grid.get("ny", nx))
    nz = int(grid.get("nz", ny))
    return nx * ny * nz * int(output["components"])


def write_evidence(
    template: str | Path | Sequence[Mapping[str, Any]],
    solver_outputs: Mapping[str, Any],
    output: str | Path,
    *,
    source: str | None = None,
    boundary_policy: str | None = None,
    ordering: str = ORDERING,
) -> dict[str, Any]:
    """Replace template output placeholders and write an audit-ready document.

    ``solver_outputs`` maps each operator ID to a flat/nested numeric sequence,
    or to ``{"values": ..., "boundary_policy": ...}``. The input field and
    output shape from the template are preserved verbatim.
    """

    cases = load_template(template) if isinstance(template, (str, Path)) else [dict(case) for case in template]
    if ordering not in (ORDERING, "cell-major", "cell_major"):
        raise ValueError(f"unsupported ordering: {ordering}")
    canonical_ordering = ORDERING
    document_cases: list[dict[str, Any]] = []
    for case in cases:
        operator_id = str(case["operator_id"])
        if operator_id not in solver_outputs:
            if len(cases) == 1 and "__single_case__" in solver_outputs:
                payload = solver_outputs["__single_case__"]
            else:
                raise KeyError(f"solver output is missing {operator_id}")
        else:
            payload = solver_outputs[operator_id]
        payload = _output_payload(payload)
        values = flatten_values(payload.get("values", []))
        if len(values) != _expected_length(case):
            raise ValueError(
                f"solver output length for {operator_id} is {len(values)}, "
                f"expected {_expected_length(case)}"
            )
        policy = payload.get("boundary_policy", boundary_policy or case.get("boundary_policy", "one_sided"))
        if policy not in BOUNDARY_POLICIES:
            raise ValueError(f"unsupported boundary policy: {policy}")
        result = dict(case)
        result["source"] = source or case.get("source", "external-solver")
        result["boundary_policy"] = policy
        result["ordering"] = canonical_ordering
        result["output"] = dict(case["output"])
        result["output"]["values"] = values
        document_cases.append(result)

    document = {"cases": document_cases}
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(document, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    return document


def petsc_values(vector: Any, comm: Any | None = None) -> list[float] | None:
    """Extract a PETSc Vec, gathering ownership ranges on rank zero if needed.

    For distributed vectors, pass an mpi4py communicator or provide an object
    with ``gather``, ``Get_rank``, and ``Get_size``. Non-root ranks return None.
    """

    if not hasattr(vector, "getArray"):
        raise TypeError("petsc_values expects a PETSc Vec-like object")
    try:
        local = flatten_values(vector.getArray(readonly=True))
    except TypeError:
        local = flatten_values(vector.getArray())
    get_comm = getattr(vector, "getComm", None)
    if comm is None and get_comm is not None:
        comm = get_comm()
        if hasattr(comm, "tompi4py"):
            comm = comm.tompi4py()
    if comm is None or int(comm.Get_size()) == 1:
        return local
    if not all(hasattr(comm, name) for name in ("gather", "Get_rank", "Get_size")):
        raise TypeError("distributed PETSc extraction requires an mpi4py-compatible communicator")
    lo, hi = vector.getOwnershipRange()
    chunks = comm.gather((int(lo), int(hi), local), root=0)
    if int(comm.Get_rank()) != 0:
        return None
    values: list[float] = []
    for _, _, chunk in sorted(chunks, key=lambda item: item[0]):
        values.extend(chunk)
    return values


def fenicsx_owned_values(function: Any) -> list[float]:
    """Extract owned FEniCSx function values; reorder to grid order if needed.

    FEniCSx DOF order is mesh/function-space dependent. This helper deliberately
    does not claim that DOF order is OpForge cell-major order; callers must apply
    their mesh-to-grid permutation before ``write_evidence`` when necessary.
    """

    vector = getattr(function, "x", function)
    array = getattr(vector, "array", None)
    if array is None:
        raise TypeError("fenicsx_owned_values expects a Function or .x vector")
    index_map = getattr(vector, "index_map", None)
    block_size = int(getattr(vector, "index_map_bs", 1))
    if index_map is None or not hasattr(index_map, "size_local"):
        return flatten_values(array)
    owned = int(index_map.size_local) * block_size
    return flatten_values(array[:owned])


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True, help="OpForge evidence template JSON")
    parser.add_argument("--values", required=True, help="solver output JSON or single-case CSV")
    parser.add_argument("--output", required=True, help="audit-ready evidence JSON")
    parser.add_argument("--source", default="external-solver")
    parser.add_argument("--boundary-policy", choices=sorted(BOUNDARY_POLICIES), default=None)
    parser.add_argument("--ordering", default=ORDERING)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    write_evidence(
        args.template,
        load_solver_outputs(args.values),
        args.output,
        source=args.source,
        boundary_policy=args.boundary_policy,
        ordering=args.ordering,
    )
    print(f"OpForge evidence written: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
