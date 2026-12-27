# External solver adapter

`opforge_solver_adapter.py` converts solver fields into the JSON contract
consumed by `opforge audit --evidence`. It has no mandatory third-party
dependency. NumPy-like arrays, PETSc `Vec` objects, and FEniCSx `Function`
objects are supported through the helper functions in the module.

## CLI flow

Generate a template from the C++ CLI:

```powershell
build-mingw\opforge.exe audit --atlas atlas --operators discrete.gradient `
  --max-resolution 16 --emit-evidence-template reports\gradient-template.json
```

If a solver writes one scalar per line to `gradient-values.csv`, convert it:

```powershell
py -3 tools\opforge_solver_adapter.py `
  --template reports\gradient-template.json `
  --values gradient-values.csv `
  --output reports\gradient-evidence.json `
  --source fenicsx-gradient
```

For multiple operators, use a JSON payload:

```json
{
  "cases": [
    {"operator_id": "discrete.gradient", "values": [0.0]},
    {"operator_id": "discrete.divergence", "values": [0.0]}
  ]
}
```

The adapter validates the exact flattened length and rejects non-finite values.
It preserves the analytic input and output shape from the template; the solver
only supplies output values. Then run the normal audit:

```powershell
build-mingw\opforge.exe audit --atlas atlas `
  --evidence reports\gradient-evidence.json --strict
```

## Python API

```python
from tools.opforge_solver_adapter import fenicsx_owned_values, write_evidence

values = fenicsx_owned_values(fenics_function)
write_evidence(
    "reports/gradient-template.json",
    {"discrete.gradient": values},
    "reports/gradient-evidence.json",
    source="fenicsx-gradient",
)
```

FEniCSx degree-of-freedom order depends on the mesh and function space. The
helper extracts owned values but intentionally does not pretend that this order
is OpForge's `z-major-y-x-components` grid order. Apply the solver-specific
DOF-to-grid permutation before calling `write_evidence`.

For PETSc, use `petsc_values(vec, comm)`; distributed vectors are gathered in
ownership order on MPI rank zero. Write the evidence file on rank zero only.
