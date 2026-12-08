import importlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_train():
    sys.modules.pop("train", None)
    return importlib.import_module("train")


def test_swanlab_args_do_not_override_yaml_when_omitted():
    train = _load_train()

    args = train.build_arg_parser().parse_args(["-c", "configs/a.yml"])

    assert args.use_swanlab is None
    assert args.swanlab_mode is None


def test_swanlab_args_enable_cloud_mode_when_requested():
    train = _load_train()

    args = train.build_arg_parser().parse_args(
        [
            "-c",
            "configs/a.yml",
            "--use-swanlab",
            "--swanlab-project",
            "DEIM-Test",
            "--swanlab-mode",
            "cloud",
        ]
    )

    assert args.use_swanlab is True
    assert args.swanlab_project == "DEIM-Test"
    assert args.swanlab_mode == "cloud"
