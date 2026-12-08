import torch
import torch.nn as nn
from types import SimpleNamespace

from export import ExportModel, build_export_input_spec, configure_export_eval_mask_ratio, normalize_deploy_outputs


class GetRGBModalityTensor(nn.Module):
    pass


class GetNPYModalityTensor(nn.Module):
    pass


class FakeSingleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Conv2d(3, 3, 1))


class FakeMultimodalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Identity(), GetRGBModalityTensor(), GetNPYModalityTensor())


def test_build_export_input_spec_single_rgb():
    spec = build_export_input_spec(FakeSingleModel(), batch=1, img_size=[640, 640])
    assert spec.input_names == ["images", "orig_target_sizes"]
    assert spec.example_inputs[0].shape == (1, 3, 640, 640)
    assert spec.example_inputs[1].shape == (1, 2)


def test_build_export_input_spec_multimodal():
    spec = build_export_input_spec(FakeMultimodalModel(), batch=1, img_size=[640, 640])
    assert spec.input_names == ["rgb", "npy", "orig_target_sizes"]
    assert spec.example_inputs[0].shape == (1, 3, 640, 640)
    assert spec.example_inputs[1].shape == (1, 1, 640, 640)
    assert spec.example_inputs[2].shape == (1, 2)


def test_build_export_input_spec_dynamic_axes_include_spatial_dims():
    spec = build_export_input_spec(FakeMultimodalModel(), batch=1, img_size=[640, 640], dynamic=True)
    assert spec.dynamic_axes == {
        "rgb": {0: "N", 2: "H", 3: "W"},
        "npy": {0: "N", 2: "H", 3: "W"},
        "orig_target_sizes": {0: "N"},
    }


def test_normalize_deploy_outputs_stacks_mask_list():
    labels = torch.zeros(1, 2, dtype=torch.long)
    boxes = torch.zeros(1, 2, 4)
    scores = torch.ones(1, 2)
    masks = [torch.zeros(2, 640, 640, dtype=torch.bool)]
    normalized = normalize_deploy_outputs((labels, boxes, scores, masks))
    assert normalized[3].shape == (1, 2, 640, 640)


def test_configure_export_eval_mask_ratio_matches_test_only_runtime():
    cfg = SimpleNamespace(yaml_cfg={"postprocessor": "SegPostProcessor", "eval_mask_ratio": 4})
    configure_export_eval_mask_ratio(cfg)
    assert cfg.yaml_cfg["eval_mask_ratio"] == 1


class FakePostprocessor(nn.Module):
    def __init__(self, with_masks=False):
        super().__init__()
        self.with_masks = with_masks
        self.seen_for_eval = None

    def deploy(self):
        return self

    def forward(self, outputs, orig_target_sizes, for_eval=False):
        self.seen_for_eval = for_eval
        labels = torch.zeros(1, 2, dtype=torch.long)
        boxes = torch.zeros(1, 2, 4)
        scores = torch.ones(1, 2)
        if self.with_masks:
            return labels, boxes, scores, [torch.zeros(2, 640, 640, dtype=torch.bool)]
        return labels, boxes, scores


class FakeDeployModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.received = None

    def deploy(self):
        return self

    def forward(self, x):
        self.received = x
        return {"pred_logits": torch.zeros(1, 2, 1), "pred_boxes": torch.zeros(1, 2, 4)}


def test_export_model_rebuilds_multimodal_dict():
    model = FakeDeployModel()
    wrapper = ExportModel(model, FakePostprocessor(), multimodal=True, segmentation=False)
    output = wrapper(torch.zeros(1, 3, 640, 640), torch.zeros(1, 1, 640, 640), torch.tensor([[640.0, 640.0]]))
    assert set(model.received.keys()) == {"rgb", "npy"}
    assert len(output) == 3


def test_export_model_stacks_segmentation_masks_and_uses_for_eval():
    post = FakePostprocessor(with_masks=True)
    wrapper = ExportModel(FakeDeployModel(), post, multimodal=False, segmentation=True)
    output = wrapper(torch.zeros(1, 3, 640, 640), torch.tensor([[640.0, 640.0]]))
    assert post.seen_for_eval is True
    assert output[3].shape == (1, 2, 640, 640)
