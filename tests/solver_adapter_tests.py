import json
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.opforge_solver_adapter import (  # noqa: E402
    fenicsx_owned_values,
    flatten_values,
    load_solver_outputs,
    petsc_values,
    write_evidence,
)


def main() -> None:
    assert flatten_values([[1, 2], [3, 4]]) == [1.0, 2.0, 3.0, 4.0]
    with tempfile.TemporaryDirectory(prefix="opforge-solver-adapter-") as directory:
        root = Path(directory)
        template_path = root / "template.json"
        output_path = root / "evidence.json"
        count = 3 * 3 * 3 * 3
        template_path.write_text(
            json.dumps(
                {
                    "cases": [
                        {
                            "operator_id": "discrete.gradient",
                            "grid": {"dimension": 3, "nx": 3, "ny": 3, "nz": 3, "step": 0.5},
                            "input": {"kind": "scalar", "components": 1, "values": [0.0] * 27},
                            "output": {"kind": "vector", "components": 3, "values": [0.0] * count},
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        document = write_evidence(
            template_path,
            {"discrete.gradient": {"values": [[float(index)] for index in range(count)], "boundary_policy": "periodic"}},
            output_path,
            source="adapter-test",
        )
        case = document["cases"][0]
        assert case["source"] == "adapter-test"
        assert case["boundary_policy"] == "periodic"
        assert len(case["output"]["values"]) == count
        assert case["output"]["values"][17] == 17.0
        assert json.loads(output_path.read_text(encoding="utf-8"))["cases"][0]["operator_id"] == "discrete.gradient"

        payload_path = root / "payload.json"
        payload_path.write_text(
            json.dumps({"cases": [{"operator_id": "discrete.gradient", "values": [0.0] * count}]}),
            encoding="utf-8",
        )
        loaded = load_solver_outputs(payload_path)
        assert len(loaded["discrete.gradient"]["values"]) == count

        class FakeVec:
            def getArray(self, readonly=True):
                return [1.0, 2.0, 3.0]

            def getComm(self):
                return FakeComm()

        class FakeComm:
            def Get_size(self):
                return 1

        assert petsc_values(FakeVec()) == [1.0, 2.0, 3.0]

        class FakeFunction:
            class X:
                array = [4.0, 5.0]

            x = X()

        assert fenicsx_owned_values(FakeFunction()) == [4.0, 5.0]

        try:
            write_evidence(template_path, {"discrete.gradient": [float("nan")] * count}, output_path)
        except ValueError:
            pass
        else:
            raise AssertionError("non-finite solver output was accepted")


if __name__ == "__main__":
    main()
