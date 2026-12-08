import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine  # noqa: F401
from engine.extre_module.tasks import DEIM_MG


@pytest.mark.parametrize(
    "yaml_path",
    [
        "configs/mutilmodality/yaml/dfine-n-obb-mm.yaml",
        "configs/mutilmodality/yaml/dfine-s-obb-mm.yaml",
        "configs/mutilmodality/yaml/dfine-m-obb-mm.yaml",
        "configs/mutilmodality/yaml/dfine-l-obb-mm.yaml",
        "configs/mutilmodality/yaml/dfine-x-obb-mm.yaml",
    ],
)
def test_multimodal_obb_yaml_builds_deim_mg(yaml_path):
    model = DEIM_MG(yaml_path=yaml_path, num_classes=5, eval_spatial_size=[640, 640])

    assert model.decoder.__class__.__name__ == "OBBDFINETransformer"
