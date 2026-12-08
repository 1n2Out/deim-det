import torch
from torch import nn
import pytest

from engine.extre_module.ultralytics_nn.block import GetNPYModalityTensor, GetRGBModalityTensor
from engine.prune.checkpoint import load_model_checkpoint, load_pruned_model, save_pruned_checkpoint
from engine.prune.deim_pruner import (
    RepConvPruner,
    example_inputs_from_batch,
    ignored_layers_and_params,
    model_stats,
    run_pruning,
)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, padding=1)
        self.decoder = nn.Sequential(nn.Conv2d(32, 4, 1), BareParameter())

    def forward(self, x):
        return self.decoder[1](self.decoder[0](self.stem(x)))


class BareParameter(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return x * self.scale


class MultiModalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.ModuleList([GetRGBModalityTensor(), GetNPYModalityTensor()])

    def forward(self, samples):
        return samples["rgb"] + samples["npy"].repeat(1, 3, 1, 1)


class PrunableMultiModalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb = GetRGBModalityTensor()
        self.stem = nn.Conv2d(3, 16, 1)
        self.decoder = nn.Conv2d(16, 3, 1)

    def forward(self, samples):
        return self.decoder(self.stem(self.rgb(samples)))


class FixedWidthBlock(nn.Module):
    def __init__(self, error="shape"):
        super().__init__()
        self.proj = nn.Conv2d(16, 16, 1)
        self.error = error

    def forward(self, x):
        x = self.proj(x)
        if x.shape[1] != 16 and self.error != "shape":
            raise RuntimeError("unrelated runtime failure")
        return x.reshape(x.shape[0], 16, x.shape[2], x.shape[3])


class AutoIgnoreModel(nn.Module):
    def __init__(self, error="shape"):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 1)
        self.encoder = nn.Sequential(FixedWidthBlock(error))
        self.decoder = nn.Conv2d(16, 4, 1)
        self.aux = nn.Sequential(nn.Conv2d(3, 16, 1), nn.Conv2d(16, 4, 1))

    def forward(self, x):
        return {"main": self.decoder(self.encoder(self.stem(x))), "aux": self.aux(x)}


@pytest.mark.parametrize("method", ["random", "l1", "lamp", "group_norm"])
def test_supported_methods_prune_channels_and_keep_forward(method):
    model = TinyModel()
    result = run_pruning(model, (torch.rand(1, 3, 16, 16),), method, speed_up=1.01, round_to=None)
    assert result["after_flops"] < result["before_flops"]
    assert not model.training
    assert model.stem.out_channels < 32
    assert model(torch.rand(1, 3, 16, 16)).shape == (1, 4, 16, 16)


def test_real_multimodal_batch_is_one_positional_dict_argument():
    model = MultiModalModel()
    inputs = example_inputs_from_batch(
        ({"rgb": torch.ones(2, 3, 4, 4), "npy": torch.ones(2, 1, 4, 4)}, []), model, "cpu"
    )
    assert len(inputs) == 1 and set(inputs[0]) == {"rgb", "npy"}
    assert inputs[0]["rgb"].shape[0] == inputs[0]["npy"].shape[0] == 1
    assert torch.equal(model(*inputs), torch.full((1, 3, 4, 4), 2.0))


def test_multimodal_pruning_uses_unified_profile_stats():
    model = PrunableMultiModalModel()
    inputs = ({"rgb": torch.rand(1, 3, 8, 8), "npy": torch.rand(1, 1, 8, 8)},)
    before_flops, before_params = model_stats(model, inputs)
    result = run_pruning(model, inputs, "lamp", speed_up=1.01, round_to=None)

    assert before_flops > 0 and before_params > 0
    assert result["after_flops"] < before_flops
    assert result["after_params"] < before_params
    assert model(inputs[0]).shape == (1, 3, 8, 8)


def test_ignored_descendant_bare_parameter_and_checkpoint_roundtrip(tmp_path):
    model = TinyModel()
    ignored, _ = ignored_layers_and_params(model)
    assert any(item is model.decoder[1].scale for item in ignored)
    checkpoint = tmp_path / "prune.pth"
    save_pruned_checkpoint(checkpoint, {"model": model.state_dict(), "ema": {"module": model.state_dict()}}, model)
    loaded, state = load_pruned_model(checkpoint)
    assert state["prune_model"] is loaded
    assert isinstance(load_model_checkpoint(checkpoint)[0], TinyModel)


def test_fixed_width_block_is_auto_ignored_after_clean_retry():
    model = AutoIgnoreModel()
    result = run_pruning(model, (torch.rand(1, 3, 8, 8),), "lamp", speed_up=1.01, round_to=None)
    assert result["auto_ignored_classes"] == ["FixedWidthBlock"]
    assert result["auto_ignored_module_paths"] == ["encoder.0"]
    assert result["auto_ignore_attempts"] == 1
    assert "shape" in result["auto_ignore_reasons"]["FixedWidthBlock"]
    assert result["model"].encoder[0].proj.out_channels == 16
    assert result["model"](torch.rand(1, 3, 8, 8))["main"].shape == (1, 4, 8, 8)


def test_auto_ignore_is_not_capped_for_complex_combinations(monkeypatch):
    import engine.prune.deim_pruner as deim_pruner

    model = AutoIgnoreModel()
    model.encoder = nn.Sequential(*(FixedWidthBlock() for _ in range(7)))

    def fail_each_block_once(model, *args):
        ignored_paths = args[-1]
        if len(ignored_paths) < len(model.encoder):
            error = RuntimeError("shape mismatch")
            error.failed_module = model.encoder[len(ignored_paths)]
            raise error
        before_flops, before_params = args[3:5]
        return {
            "model": model,
            "pruner": None,
            "before_flops": before_flops,
            "after_flops": before_flops - 1,
            "before_params": before_params,
            "after_params": before_params - 1,
            "steps": 0,
            "speed_up": before_flops / (before_flops - 1),
        }

    monkeypatch.setattr(deim_pruner, "_run_pruning_once", fail_each_block_once)
    result = run_pruning(model, (torch.rand(1, 3, 8, 8),), "lamp", speed_up=1.01, round_to=None)
    assert result["auto_ignored_module_paths"] == [f"encoder.{index}" for index in range(7)]


def test_auto_ignore_escalates_root_to_parent_then_yaml_block(monkeypatch):
    import engine.prune.deim_pruner as deim_pruner

    class NestedBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.i, self.f = 0, -1
            self.branch = nn.Sequential(nn.Conv2d(16, 16, 1))

        def forward(self, x):
            return self.branch(x)

    model = AutoIgnoreModel()
    model.encoder = nn.Sequential(NestedBlock())

    def fail_same_root_three_times(model, *args):
        ignored_paths = args[-1]
        if len(ignored_paths) < 3:
            error = RuntimeError("shape mismatch")
            error.root_module = model.encoder[0].branch[0]
            raise error
        before_flops, before_params = args[3:5]
        return {
            "model": model,
            "pruner": None,
            "before_flops": before_flops,
            "after_flops": before_flops - 1,
            "before_params": before_params,
            "after_params": before_params - 1,
            "steps": 0,
            "speed_up": before_flops / (before_flops - 1),
        }

    monkeypatch.setattr(deim_pruner, "_run_pruning_once", fail_same_root_three_times)
    result = run_pruning(model, (torch.rand(1, 3, 8, 8),), "lamp", speed_up=1.01, round_to=None)
    assert result["auto_ignored_module_paths"] == ["encoder.0.branch.0", "encoder.0.branch", "encoder.0"]
    assert result["auto_ignore_levels"] == {
        "encoder.0.branch.0": "root",
        "encoder.0.branch": "parent",
        "encoder.0": "yaml",
    }


def test_exact_auto_ignore_does_not_hide_every_instance_of_the_class():
    model = AutoIgnoreModel()
    ignored, customized = ignored_layers_and_params(model, extra_module_paths=["encoder.0"])
    assert model.encoder[0] in ignored and model.encoder[0] in customized
    assert FixedWidthBlock not in customized


def test_non_structural_pruning_failure_is_not_auto_ignored():
    with pytest.raises(RuntimeError, match="unrelated runtime failure"):
        run_pruning(
            AutoIgnoreModel(error="unrelated"),
            (torch.rand(1, 3, 8, 8),),
            "lamp",
            speed_up=1.01,
            round_to=None,
        )


def test_repconv_pruner_updates_both_branches():
    from engine.deim.hybrid_encoder import VGGBlock

    block = VGGBlock(8, 8)
    RepConvPruner().prune_out_channels(block, [1, 3])
    RepConvPruner().prune_in_channels(block, [0, 2])
    assert block.ch_in == block.ch_out == 6
    assert block.conv1.conv.weight.shape[:2] == block.conv2.conv.weight.shape[:2] == (6, 6)


def test_pruned_depthwise_conv_can_deploy():
    from engine.deim.hybrid_encoder import SCDown

    model = nn.Sequential(SCDown(16, 16, 3, 2))
    inputs = (torch.rand(1, 16, 16, 16),)
    run_pruning(model, inputs, "lamp", speed_up=1.01, round_to=None)
    for module in model.modules():
        if hasattr(module, "convert_to_deploy"):
            module.convert_to_deploy()
    assert model(*inputs).shape[1] < 16


class _YamlBlockConv(nn.Module):
    def __init__(self, conv, index, source):
        super().__init__()
        self.conv = conv
        self.i = index
        self.f = source

    def forward(self, x):
        return self.conv(x)


class DeadExecutedYamlBlockModel(nn.Module):
    """Mirrors n-mm: a yaml block still runs even though later layers skip it."""

    def __init__(self):
        super().__init__()
        self.stem = _YamlBlockConv(nn.Conv2d(3, 16, 1), index=0, source=-1)
        self.dead = _YamlBlockConv(nn.Conv2d(16, 8, 1), index=1, source=0)
        self.head = _YamlBlockConv(nn.Conv2d(16, 4, 1), index=2, source=0)
        self.decoder = nn.Identity()

    def forward(self, x):
        x = self.stem(x)
        self.dead(x)
        return self.head(x)


def test_executed_but_unused_yaml_block_stays_channel_aligned():
    model = DeadExecutedYamlBlockModel()
    inputs = (torch.rand(1, 3, 8, 8),)
    run_pruning(model, inputs, "lamp", speed_up=1.01, round_to=None)
    assert model.dead.conv.in_channels == model.stem.conv.out_channels < 16
    output = model(torch.rand(1, 3, 8, 8))
    assert output.shape[0] == 1 and output.shape[2:] == (8, 8)


class GroupedProjBlock(nn.Module):
    """Mirrors nnWNet GlobalBlock.proj: groups=4, weight in-dim is in_channels/groups."""

    def __init__(self):
        super().__init__()
        self.i = 1
        self.f = 0
        self.proj = nn.Conv2d(16, 16, 3, padding=1, groups=4)

    def forward(self, x):
        return self.proj(x)


class GroupedConvPruneModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 1)
        self.encoder = nn.Sequential(GroupedProjBlock())
        self.decoder = nn.Conv2d(16, 4, 1)
        self.aux = nn.Sequential(nn.Conv2d(3, 16, 1), nn.Conv2d(16, 4, 1))

    def forward(self, x):
        return self.decoder(self.encoder(self.stem(x))) + self.aux(x)


def test_grouped_conv_in_prune_raises_index_out_of_bounds_before_cuda():
    from engine.prune.torch_pruning.pruner.function import ConvPruner

    layer = nn.Conv2d(16, 16, 3, padding=1, groups=4)
    with pytest.raises(RuntimeError, match="index out of bounds"):
        ConvPruner().prune_in_channels(layer, list(range(8)))


def test_prune_parameter_accepts_tensor_keep_idxs():
    from engine.prune.torch_pruning.pruner.function import ConvPruner

    layer = nn.Conv2d(8, 8, 1)
    pruned = ConvPruner()._prune_parameter_and_grad(layer.weight, torch.arange(6), 0)
    assert pruned.shape[0] == 6
    with pytest.raises(RuntimeError, match="index out of bounds"):
        ConvPruner()._prune_parameter_and_grad(layer.weight, torch.tensor([0, 10]), 0)


def test_grouped_conv_index_overflow_is_auto_ignored(monkeypatch):
    from engine.prune.torch_pruning.pruner.function import ConvPruner

    original = ConvPruner.prune_in_channels

    def prune_first_half(self, layer, idxs):
        if isinstance(layer, nn.Conv2d) and layer.groups > 1 and layer.groups != layer.in_channels:
            idxs = list(range(layer.in_channels // 2))
        return original(self, layer, idxs)

    monkeypatch.setattr(ConvPruner, "prune_in_channels", prune_first_half)
    model = GroupedConvPruneModel()
    result = run_pruning(model, (torch.rand(1, 3, 8, 8),), "lamp", speed_up=1.01, round_to=None)
    assert result["auto_ignored_classes"]
    assert result["after_flops"] < result["before_flops"]
    assert model(torch.rand(1, 3, 8, 8)).shape[1] == 4


def test_reused_split_consumers_keep_valid_dependency_indices():
    from engine.prune import torch_pruning as tp
    from engine.prune.torch_pruning import ops

    class ReusedSplitModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv2d(3, 8, 1)
            self.scale = nn.Parameter(torch.ones(8, 1, 1))
            self.project = nn.Conv2d(8, 8, 1)
            self.branches = nn.ModuleList([nn.Conv2d(4, 4, 1), nn.Conv2d(4, 4, 1)])
            self.merge = nn.Conv2d(8, 4, 1)

        def forward(self, x):
            parts = self.project(self.stem(x) * self.scale).split(4, dim=1)
            parts = [branch(part) + part for branch, part in zip(self.branches, parts)]
            return self.merge(torch.cat(parts, dim=1))

    graph = tp.DependencyGraph().build_dependency(
        ReusedSplitModel(), (torch.rand(1, 3, 8, 8),), ignored_params=[]
    )
    split = next(node for node in graph.module2node.values() if node.type == ops.OPTYPE.SPLIT)
    assert split.module.split_sizes == [4, 4] and len(split.outputs) == 4
    for group in graph.get_all_groups(root_module_types=[nn.Conv2d]):
        for dep, idxs in group:
            layer = dep.target.module
            if isinstance(layer, nn.Conv2d) and dep.handler.__name__ == "prune_in_channels":
                assert not idxs or max(idxs) < layer.in_channels


@pytest.mark.parametrize("method", ["group_hessian", "group_taylor"])
def test_calibration_methods_are_explicitly_rejected(method):
    with pytest.raises(ValueError, match="calibration"):
        run_pruning(TinyModel(), (torch.rand(1, 3, 8, 8),), method, speed_up=1.01)
