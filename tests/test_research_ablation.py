"""Configuration contracts and real tensor smoke tests for the eight ablations."""

import argparse
import ast
import copy
import importlib
import sys
import types
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / 'configs/brisc2025/deim_brisc2025.yml'
VARIANTS = {
    'baseline': (False, False, False),
    'ms_hg': (True, False, False),
    'ms_c2f': (False, True, False),
    'escub': (False, False, True),
    'ms_hg_ms_c2f': (True, True, False),
    'ms_hg_escub': (True, False, True),
    'ms_c2f_escub': (False, True, True),
    'all': (True, True, True),
}


@pytest.fixture(scope='module')
def yaml_utils():
    # Load the real configuration code without triggering engine/__init__.py,
    # whose training dependencies are unnecessary for configuration validation.
    package = types.ModuleType('_research_ablation_core')
    package.__path__ = [str(ROOT / 'engine/core')]
    sys.modules[package.__name__] = package
    module = importlib.import_module(package.__name__ + '.yaml_utils')
    yield module
    for name in list(sys.modules):
        if name == package.__name__ or name.startswith(package.__name__ + '.'):
            del sys.modules[name]


def test_ablation_config_contract(yaml_utils):
    cfg = yaml_utils.load_config(str(CONFIG_PATH))
    switches = (
        cfg['HGNetv2']['use_ms_hg'],
        cfg['HybridEncoder']['use_ms_c2f'],
        cfg['HybridEncoder']['use_escub'],
    )
    assert all(type(value) is bool for value in switches)
    assert switches == (True, True, True)
    assert isinstance(cfg['output_dir'], str) and cfg['output_dir']
    assert cfg['model'] == 'DEIM'
    assert cfg['HGNetv2']['name'] == 'B0'
    assert cfg['HGNetv2']['pretrained'] is False
    assert cfg['HGNetv2']['return_idx'] == [2, 3]
    assert cfg['HybridEncoder']['hidden_dim'] == 128
    assert cfg['DFINETransformer']['num_levels'] == 2
    assert cfg['DFINETransformer']['num_layers'] == 3
    assert cfg['DFINETransformer']['num_queries'] == 300
    assert cfg['DFINETransformer']['feat_strides'] == [16, 32]
    assert cfg['DEIMCriterion']['losses'] == ['mal', 'boxes', 'local']
    assert cfg['num_classes'] == 3
    assert cfg['epoches'] == 160
    assert cfg['train_dataloader']['total_batch_size'] == 32
    assert cfg['val_dataloader']['total_batch_size'] == 32
    assert cfg['train_dataloader']['dataset']['transforms']['policy']['epoch'] == [4, 78, 148]
    assert cfg['train_dataloader']['collate_fn']['mixup_epochs'] == [4, 78]
    assert cfg['train_dataloader']['collate_fn']['stop_epoch'] == 148
    for split, loader in [('train', 'train_dataloader'), ('val', 'val_dataloader')]:
        dataset = cfg[loader]['dataset']
        assert dataset['ann_file'].endswith('instances_' + split + '.json')
        assert not Path(dataset['ann_file']).is_absolute()
        assert (ROOT / dataset['ann_file']).is_file()
        assert (ROOT / dataset['img_folder']).is_dir()


def test_final_evaluation_inherits_training_settings(yaml_utils):
    training = yaml_utils.load_config(str(CONFIG_PATH))
    evaluation = yaml_utils.load_config(str(CONFIG_PATH.parent / 'deim_brisc2025_test.yml'))
    annotation = evaluation['val_dataloader']['dataset']['ann_file']
    assert annotation.endswith('instances_test.json')
    assert (ROOT / annotation).is_file()

    # Evaluation must preserve the chosen modules, output directory and training settings.
    for item in (training, evaluation):
        item.pop('__include__', None)
        item['val_dataloader']['dataset'].pop('ann_file')
    assert training == evaluation


@pytest.mark.parametrize('flag,field', [
    ('--use-amp', 'use_amp'),
    ('--use-amp-fallback-fp32', 'use_amp_fallback_fp32'),
])
def test_amp_cli_defaults_preserve_yaml(flag, field, yaml_utils):
    # Exercise the real parser without importing the GPU training framework.
    tree = ast.parse((ROOT / 'train.py').read_text(encoding='utf-8'))
    parser_function = next(node for node in tree.body
                           if isinstance(node, ast.FunctionDef) and node.name == 'build_arg_parser')
    namespace = {'argparse': argparse}
    exec(compile(ast.Module(body=[parser_function], type_ignores=[]), 'train.py', 'exec'), namespace)
    parser = namespace['build_arg_parser']()
    args = parser.parse_args(['-c', str(CONFIG_PATH)])
    assert getattr(args, field) is None
    cfg = {field: True}
    yaml_utils.merge_dict(cfg, {k: v for k, v in vars(args).items() if v is not None})
    assert cfg[field] is True
    assert getattr(parser.parse_args(['-c', str(CONFIG_PATH), flag]), field) is True


@pytest.mark.parametrize('name', VARIANTS)
def test_cli_can_independently_override_switches(name, yaml_utils):
    cfg = yaml_utils.load_config(str(CONFIG_PATH))
    before = copy.deepcopy(cfg)
    ms_hg, ms_c2f, escub = VARIANTS[name]
    update = yaml_utils.parse_cli([
        f'HGNetv2.use_ms_hg={str(ms_hg).lower()}',
        f'HybridEncoder.use_ms_c2f={str(ms_c2f).lower()}',
        f'HybridEncoder.use_escub={str(escub).lower()}',
    ])
    yaml_utils.merge_dict(cfg, update)
    assert cfg['HGNetv2']['use_ms_hg'] is ms_hg
    assert cfg['HybridEncoder']['use_ms_c2f'] is ms_c2f
    assert cfg['HybridEncoder']['use_escub'] is escub
    for item in [cfg, before]:
        item['HGNetv2'].pop('use_ms_hg')
        item['HybridEncoder'].pop('use_ms_c2f')
        item['HybridEncoder'].pop('use_escub')
    assert cfg == before


@pytest.mark.parametrize('relative', [
    'engine/backbone/hgnetv2.py',
    'engine/deim/hybrid_encoder.py',
    'engine/deim/research_modules.py',
])
def test_modified_sources_compile(relative):
    source = (ROOT / relative).read_text(encoding='utf-8')
    compile(source, relative, 'exec')
    ast.parse(source)


@pytest.mark.parametrize('name', VARIANTS)
def test_model_forward_backward_and_module_selection(name, yaml_utils):
    torch = pytest.importorskip('torch', reason='Real model validation requires PyTorch')
    from engine.core import YAMLConfig
    from engine.backbone.hgnetv2 import MS_HGBlock
    from engine.extre_module.custom_nn.conv_module.pconv import Partial_Conv
    from engine.extre_module.custom_nn.attention.simam import SimAM
    from engine.deim.research_modules import MSC2f, ESCUB

    torch.manual_seed(0)
    cfg = copy.deepcopy(yaml_utils.load_config(str(CONFIG_PATH)))
    ms_hg, ms_c2f, escub = VARIANTS[name]
    cfg['HGNetv2']['use_ms_hg'] = ms_hg
    cfg['HybridEncoder']['use_ms_c2f'] = ms_c2f
    cfg['HybridEncoder']['use_escub'] = escub
    # Small images with fewer queries keep the full decoder test CPU-friendly.
    # This does not change the saved experiment configuration.
    cfg['eval_spatial_size'] = [128, 128]
    cfg['DFINETransformer']['num_queries'] = 20
    model = YAMLConfig(str(CONFIG_PATH), **cfg).model.eval()
    assert sum(isinstance(m, MS_HGBlock) for m in model.backbone.modules()) == (5 if ms_hg else 0)
    assert sum(isinstance(m, Partial_Conv) for m in model.backbone.modules()) == (9 if ms_hg else 0)
    assert sum(isinstance(m, SimAM) for m in model.backbone.modules()) == (5 if ms_hg else 0)
    assert sum(isinstance(m, MSC2f) for m in model.encoder.modules()) == (2 if ms_c2f else 0)
    assert sum(isinstance(m, ESCUB) for m in model.encoder.modules()) == (1 if escub else 0)

    outputs = model(torch.randn(1, 3, 128, 128))
    assert outputs['pred_logits'].shape == (1, 20, 3)
    assert outputs['pred_boxes'].shape == (1, 20, 4)
    assert torch.isfinite(outputs['pred_logits']).all()
    assert torch.isfinite(outputs['pred_boxes']).all()
    loss = outputs['pred_logits'].square().mean() + outputs['pred_boxes'].square().mean()
    loss.backward()
    for module in model.modules():
        if isinstance(module, (Partial_Conv, MSC2f, ESCUB)):
            gradients = [p.grad for p in module.parameters() if p.requires_grad]
            assert gradients and all(g is not None and torch.isfinite(g).all() for g in gradients)


