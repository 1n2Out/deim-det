import pytest
import torch

import engine.misc.deformable_detr_msda as msda_adapter
from engine.misc.deformable_detr_msda import (
    _load_msda_extension,
    build_default_sampling_locations,
    deformable_detr_msda_core_default,
    pack_flattened_points_by_level,
)
from engine.deim.dfine_decoder import MSDeformableAttention
from engine.deim.utils import deformable_attention_core_func_v2


requires_cuda_msda_extension = pytest.mark.skipif(
    not torch.cuda.is_available() or _load_msda_extension() is None,
    reason="CUDA Deformable-DETR extension is required",
)


def _make_shapes(device="cpu"):
    return torch.tensor([[4, 4], [2, 2], [1, 1]], dtype=torch.long, device=device)


def _make_value_tuple(batch=2, heads=4, head_dim=8, device="cpu", dtype=torch.float32):
    shapes = _make_shapes(device)
    total = int((shapes[:, 0] * shapes[:, 1]).sum())
    value_flat = torch.randn(batch, total, heads, head_dim, device=device, dtype=dtype)
    split = (shapes[:, 0] * shapes[:, 1]).tolist()
    value_tuple = value_flat.permute(0, 2, 3, 1).split(split, dim=-1)
    return value_flat, value_tuple, shapes


def test_existing_default_core_accepts_flattened_sampling_locations():
    torch.manual_seed(0)
    batch, queries, heads, head_dim = 2, 5, 4, 8
    num_points_list = [4, 4, 4]
    _, value_tuple, shapes = _make_value_tuple(batch, heads, head_dim)
    total_points = sum(num_points_list)
    sampling_locations = torch.rand(batch, queries, heads, total_points, 2)
    attention_weights = torch.randn(batch, queries, heads, total_points).softmax(-1)

    output = deformable_attention_core_func_v2(
        value_tuple,
        shapes.tolist(),
        sampling_locations,
        attention_weights,
        num_points_list,
        method="default",
    )

    assert output.shape == (batch, queries, heads * head_dim)


def test_deformable_detr_core_falls_back_to_existing_core_on_cpu():
    torch.manual_seed(1)
    batch, queries, heads, head_dim = 1, 4, 2, 8
    num_points_list = [2, 3, 1]
    _, value_tuple, shapes = _make_value_tuple(batch, heads, head_dim)
    total_points = sum(num_points_list)
    sampling_locations = torch.rand(batch, queries, heads, total_points, 2)
    attention_weights = torch.randn(batch, queries, heads, total_points).softmax(-1)

    expected = deformable_attention_core_func_v2(
        value_tuple,
        shapes.tolist(),
        sampling_locations,
        attention_weights,
        num_points_list,
        method="default",
    )
    actual = deformable_detr_msda_core_default(
        value_tuple,
        shapes,
        sampling_locations,
        attention_weights,
        num_points_list,
    )

    assert torch.allclose(actual, expected, atol=0, rtol=0)


def test_deformable_detr_core_fallback_does_not_pack_unused_msda_value(monkeypatch):
    torch.manual_seed(11)
    batch, queries, heads, head_dim = 1, 4, 2, 8
    num_points_list = [2, 3, 1]
    _, value_tuple, shapes = _make_value_tuple(batch, heads, head_dim)
    total_points = sum(num_points_list)
    sampling_locations = torch.rand(batch, queries, heads, total_points, 2)
    attention_weights = torch.randn(batch, queries, heads, total_points).softmax(-1)

    def fail_pack(_value):
        raise AssertionError("fallback path must not pack the Deformable-DETR value layout")

    monkeypatch.setattr(msda_adapter, "_load_msda_extension", lambda: None)
    monkeypatch.setattr(msda_adapter, "_value_tuple_to_msda_value", fail_pack)

    expected = deformable_attention_core_func_v2(
        value_tuple,
        shapes.tolist(),
        sampling_locations,
        attention_weights,
        num_points_list,
        method="default",
    )
    actual = deformable_detr_msda_core_default(
        value_tuple,
        shapes,
        sampling_locations,
        attention_weights,
        num_points_list,
    )

    assert torch.allclose(actual, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA dtype fallback test")
def test_deformable_detr_core_casts_unsupported_cuda_dtype_for_extension(monkeypatch):
    torch.manual_seed(2)
    batch, queries, heads, head_dim = 1, 4, 2, 8
    num_points_list = [2, 3, 1]
    _, value_tuple, shapes = _make_value_tuple(batch, heads, head_dim, device="cuda", dtype=torch.float16)
    total_points = sum(num_points_list)
    sampling_locations = torch.rand(batch, queries, heads, total_points, 2, device="cuda", dtype=torch.float16)
    attention_weights = torch.randn(
        batch,
        queries,
        heads,
        total_points,
        device="cuda",
        dtype=torch.float16,
    ).softmax(-1)

    calls = []

    class _CapturingMSDAFunction:
        @staticmethod
        def apply(value, _spatial_shapes, _level_start_index, locations, weights, _im2col_step):
            calls.append((value.dtype, locations.dtype, weights.dtype))
            return value.new_zeros(batch, queries, heads * head_dim)

    monkeypatch.setattr(msda_adapter, "_load_msda_extension", lambda: object())
    monkeypatch.setattr(msda_adapter, "_MSDeformAttnFunction", _CapturingMSDAFunction)

    actual = deformable_detr_msda_core_default(
        value_tuple,
        shapes,
        sampling_locations,
        attention_weights,
        num_points_list,
    )

    assert calls == [(torch.float32, torch.float32, torch.float32)]
    assert actual.dtype == torch.float16


@pytest.mark.parametrize("last_dim", [2, 4, 5])
@pytest.mark.parametrize("reference_levels", [1, 3])
def test_build_default_sampling_locations_supports_reference_shapes(last_dim, reference_levels):
    torch.manual_seed(3 + last_dim + reference_levels)
    batch, queries, heads, levels = 2, 5, 4, 3
    num_points_list = [2, 4, 3]
    total_points = sum(num_points_list)
    query = torch.randn(batch, queries, heads * 8)
    sampling_offsets = torch.randn(batch, queries, heads, total_points, 2)
    spatial_shapes = torch.tensor([[4, 4], [2, 2], [1, 1]], dtype=torch.long)

    reference_points = torch.rand(batch, queries, reference_levels, last_dim)
    if last_dim in (4, 5):
        reference_points[..., 2:4] = reference_points[..., 2:4].clamp_min(0.05)

    sampling_locations = build_default_sampling_locations(
        query=query,
        reference_points=reference_points,
        sampling_offsets=sampling_offsets,
        value_spatial_shapes=spatial_shapes,
        num_points_list=num_points_list,
        num_levels=levels,
        offset_scale=0.5,
    )

    assert sampling_locations.shape == (batch, queries, heads, total_points, 2)


def test_build_default_sampling_locations_rejects_wrong_reference_level_count():
    batch, queries, heads, levels = 1, 2, 2, 3
    num_points_list = [2, 2, 2]
    query = torch.randn(batch, queries, heads * 8)
    sampling_offsets = torch.randn(batch, queries, heads, sum(num_points_list), 2)
    spatial_shapes = torch.tensor([[4, 4], [2, 2], [1, 1]], dtype=torch.long)
    reference_points = torch.rand(batch, queries, 2, 4)

    with pytest.raises(ValueError, match="Expected reference point levels"):
        build_default_sampling_locations(
            query=query,
            reference_points=reference_points,
            sampling_offsets=sampling_offsets,
            value_spatial_shapes=spatial_shapes,
            num_points_list=num_points_list,
            num_levels=levels,
            offset_scale=0.5,
        )


@pytest.mark.parametrize("last_dim", [2, 4, 5])
def test_build_default_sampling_locations_matches_legacy_default_math(last_dim):
    torch.manual_seed(33 + last_dim)
    batch, queries, heads, levels = 2, 5, 4, 3
    num_points_list = [2, 4, 3]
    total_points = sum(num_points_list)
    query = torch.randn(batch, queries, heads * 8)
    sampling_offsets = torch.randn(batch, queries, heads, total_points, 2)
    spatial_shapes = torch.tensor([[4, 4], [2, 2], [1, 1]], dtype=torch.long)
    reference_points = torch.rand(batch, queries, 1, last_dim)
    if last_dim in (4, 5):
        reference_points[..., 2:4] = reference_points[..., 2:4].clamp_min(0.05)

    actual = build_default_sampling_locations(
        query,
        reference_points,
        sampling_offsets,
        spatial_shapes,
        num_points_list,
        levels,
        offset_scale=0.5,
    )

    expanded_reference_points = reference_points.repeat(1, 1, levels, 1)
    if last_dim == 2:
        offset_normalizer = torch.tensor(spatial_shapes)
        offset_normalizer = offset_normalizer.flip([1]).reshape(1, 1, 1, levels, 1, 2)
        expected = (
            expanded_reference_points.reshape(batch, queries, 1, levels, 1, 2)
            + sampling_offsets.reshape(batch, queries, heads, levels, -1, 2) / offset_normalizer
        )
        expected = expected.reshape(batch, queries, heads, total_points, 2)
    elif last_dim == 4:
        num_points_scale = torch.tensor([1 / n for n in num_points_list for _ in range(n)]).unsqueeze(-1)
        if reference_points.shape[2] == 1:
            offset = sampling_offsets * num_points_scale * reference_points[:, :, None, :, 2:] * 0.5
            expected = reference_points[:, :, None, :, :2] + offset
        else:
            ref_wh = torch.cat(
                [
                    expanded_reference_points[:, :, level : level + 1, 2:].repeat(1, 1, n, 1)
                    for level, n in enumerate(num_points_list)
                ],
                dim=2,
            )
            reference_xy = torch.cat(
                [
                    expanded_reference_points[:, :, level : level + 1, :2].repeat(1, 1, n, 1)
                    for level, n in enumerate(num_points_list)
                ],
                dim=2,
            )
            offset = sampling_offsets * num_points_scale * ref_wh[:, :, None] * 0.5
            expected = reference_xy[:, :, None] + offset
    else:
        num_points_scale = torch.tensor([1 / n for n in num_points_list for _ in range(n)]).unsqueeze(-1)
        cos_angle = torch.cos(expanded_reference_points[..., 4:])
        sin_angle = torch.sin(expanded_reference_points[..., 4:])
        rot = torch.cat([cos_angle, -sin_angle, sin_angle, cos_angle], dim=-1)
        rot = rot.reshape(batch, queries, levels, 2, 2)
        wh = expanded_reference_points[..., 2:4] * 0.5
        rotated_wh = torch.einsum("bqlij,bqlj->bqli", rot, wh)
        rotated_wh = torch.cat(
            [
                rotated_wh[:, :, level : level + 1].repeat(1, 1, n, 1)
                for level, n in enumerate(num_points_list)
            ],
            dim=2,
        )
        reference_xy = torch.cat(
            [
                expanded_reference_points[:, :, level : level + 1, :2].repeat(1, 1, n, 1)
                for level, n in enumerate(num_points_list)
            ],
            dim=2,
        )
        offset = sampling_offsets * num_points_scale * rotated_wh[:, :, None]
        expected = reference_xy[:, :, None] + offset

    assert torch.equal(actual, expected)


@pytest.mark.parametrize("num_points_list", [[4, 4, 4], [2, 4, 3]])
def test_pack_flattened_points_by_level_supports_uniform_and_variable_points(num_points_list):
    batch, queries, heads = 2, 5, 4
    total_points = sum(num_points_list)
    sampling_locations = torch.randn(batch, queries, heads, total_points, 2)
    attention_weights = torch.randn(batch, queries, heads, total_points)

    packed_locations, packed_weights = pack_flattened_points_by_level(
        sampling_locations,
        attention_weights,
        num_points_list,
    )

    assert packed_locations.shape[:4] == (batch, queries, heads, len(num_points_list))
    assert packed_weights.shape[:4] == (batch, queries, heads, len(num_points_list))
    assert packed_locations.shape[-2] == max(num_points_list)
    assert packed_weights.shape[-1] == max(num_points_list)


@requires_cuda_msda_extension
def test_deformable_detr_core_matches_existing_default_core_uniform_points_cuda():
    torch.manual_seed(4)
    batch, queries, heads, head_dim = 2, 7, 4, 8
    num_points_list = [4, 4, 4]
    _, value_tuple, shapes = _make_value_tuple(batch, heads, head_dim, device="cuda")
    total_points = sum(num_points_list)
    sampling_locations = torch.rand(batch, queries, heads, total_points, 2, device="cuda")
    attention_weights = torch.randn(batch, queries, heads, total_points, device="cuda").softmax(-1)

    expected = deformable_attention_core_func_v2(
        value_tuple,
        shapes.tolist(),
        sampling_locations,
        attention_weights,
        num_points_list,
        method="default",
    )
    actual = deformable_detr_msda_core_default(
        value_tuple,
        shapes,
        sampling_locations,
        attention_weights,
        num_points_list,
    )

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


@requires_cuda_msda_extension
def test_deformable_detr_core_matches_existing_default_core_variable_points_cuda():
    torch.manual_seed(5)
    batch, queries, heads, head_dim = 2, 6, 4, 8
    num_points_list = [2, 4, 3]
    _, value_tuple, shapes = _make_value_tuple(batch, heads, head_dim, device="cuda")
    total_points = sum(num_points_list)
    sampling_locations = torch.rand(batch, queries, heads, total_points, 2, device="cuda")
    attention_weights = torch.randn(batch, queries, heads, total_points, device="cuda").softmax(-1)

    expected = deformable_attention_core_func_v2(
        value_tuple,
        shapes.tolist(),
        sampling_locations,
        attention_weights,
        num_points_list,
        method="default",
    )
    actual = deformable_detr_msda_core_default(
        value_tuple,
        shapes,
        sampling_locations,
        attention_weights,
        num_points_list,
    )

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_dfine_attention_default_backend_falls_back_on_cpu_without_flag():
    torch.manual_seed(6)
    batch, queries, embed_dim, heads, levels, points = 1, 4, 32, 4, 3, 4
    _, value_tuple, shapes = _make_value_tuple(batch, heads, embed_dim // heads)
    query = torch.randn(batch, queries, embed_dim)
    reference_points = torch.rand(batch, queries, 1, 4)

    module = MSDeformableAttention(embed_dim, heads, levels, points, method="default")
    output = module(query, reference_points, value_tuple, shapes)

    sampling_offsets = module.sampling_offsets(query).reshape(batch, queries, heads, levels * points, 2)
    attention_weights = module.attention_weights(query).reshape(batch, queries, heads, levels * points).softmax(-1)
    sampling_locations = build_default_sampling_locations(
        query,
        reference_points,
        sampling_offsets,
        shapes,
        module.num_points_list,
        module.num_levels,
        module.offset_scale,
    )
    expected = deformable_attention_core_func_v2(
        value_tuple,
        shapes.tolist(),
        sampling_locations,
        attention_weights,
        module.num_points_list,
        method="default",
    )

    assert torch.allclose(output, expected, atol=0, rtol=0)


def test_dfine_attention_default_method_calls_auto_adapter(monkeypatch):
    import engine.deim.dfine_decoder as dfine_decoder

    torch.manual_seed(6)
    batch, queries, embed_dim, heads, levels, points = 1, 4, 32, 4, 3, 4
    _, value_tuple, shapes = _make_value_tuple(batch, heads, embed_dim // heads)
    query = torch.randn(batch, queries, embed_dim)
    reference_points = torch.rand(batch, queries, 1, 4)
    sentinel = torch.full((batch, queries, embed_dim), 123.0)
    calls = []

    def fake_adapter(value, value_spatial_shapes, sampling_locations, attention_weights, num_points_list):
        calls.append((value, value_spatial_shapes, sampling_locations.shape, attention_weights.shape, num_points_list))
        return sentinel

    monkeypatch.setattr(dfine_decoder, "deformable_detr_msda_core_default", fake_adapter, raising=False)
    monkeypatch.setattr(dfine_decoder, "should_use_deformable_detr_msda", lambda *_args: True, raising=False)

    module = MSDeformableAttention(embed_dim, heads, levels, points, method="default")
    output = module(query, reference_points, value_tuple, shapes)

    assert calls
    assert output is sentinel


def test_dfine_attention_discrete_method_still_uses_existing_core(monkeypatch):
    torch.manual_seed(7)
    batch, queries, embed_dim, heads, levels, points = 1, 4, 32, 4, 3, 4
    _, value_tuple, shapes = _make_value_tuple(batch, heads, embed_dim // heads)
    query = torch.randn(batch, queries, embed_dim)
    reference_points = torch.rand(batch, queries, 1, 4)
    module = MSDeformableAttention(embed_dim, heads, levels, points, method="discrete")

    def fail_adapter(*_args, **_kwargs):
        raise AssertionError("non-default methods must not call the Deformable-DETR adapter")

    monkeypatch.setattr(msda_adapter, "deformable_detr_msda_core_default", fail_adapter)

    output = module(query, reference_points, value_tuple, shapes.tolist())

    assert output.shape == (batch, queries, embed_dim)


def test_obb_dfine_attention_default_backend_falls_back_for_reference_dim_5_on_cpu():
    from engine.obbdeim.decoder import OBBDFINEMSDeformableAttention

    torch.manual_seed(8)
    batch, queries, embed_dim, heads, levels, points = 1, 4, 32, 4, 3, 4
    _, value_tuple, shapes = _make_value_tuple(batch, heads, embed_dim // heads)
    query = torch.randn(batch, queries, embed_dim)
    reference_points = torch.rand(batch, queries, 1, 5)
    reference_points[..., 2:4] = reference_points[..., 2:4].clamp_min(0.05)

    module = OBBDFINEMSDeformableAttention(embed_dim, heads, levels, points, method="default")
    output = module(query, reference_points, value_tuple, shapes)

    sampling_offsets = module.sampling_offsets(query).reshape(batch, queries, heads, levels * points, 2)
    attention_weights = module.attention_weights(query).reshape(batch, queries, heads, levels * points).softmax(-1)
    sampling_locations = build_default_sampling_locations(
        query,
        reference_points,
        sampling_offsets,
        shapes,
        module.num_points_list,
        module.num_levels,
        module.offset_scale,
    )
    expected = deformable_attention_core_func_v2(
        value_tuple,
        shapes.tolist(),
        sampling_locations,
        attention_weights,
        module.num_points_list,
        method="default",
    )

    assert torch.allclose(output, expected, atol=0, rtol=0)


def test_obb_dfine_attention_default_method_calls_auto_adapter(monkeypatch):
    import engine.obbdeim.decoder as obb_decoder
    from engine.obbdeim.decoder import OBBDFINEMSDeformableAttention

    torch.manual_seed(8)
    batch, queries, embed_dim, heads, levels, points = 1, 4, 32, 4, 3, 4
    _, value_tuple, shapes = _make_value_tuple(batch, heads, embed_dim // heads)
    query = torch.randn(batch, queries, embed_dim)
    reference_points = torch.rand(batch, queries, 1, 5)
    reference_points[..., 2:4] = reference_points[..., 2:4].clamp_min(0.05)
    sentinel = torch.full((batch, queries, embed_dim), 321.0)
    calls = []

    def fake_adapter(value, value_spatial_shapes, sampling_locations, attention_weights, num_points_list):
        calls.append((value, value_spatial_shapes, sampling_locations.shape, attention_weights.shape, num_points_list))
        return sentinel

    monkeypatch.setattr(obb_decoder, "deformable_detr_msda_core_default", fake_adapter, raising=False)

    module = OBBDFINEMSDeformableAttention(embed_dim, heads, levels, points, method="default")
    output = module(query, reference_points, value_tuple, shapes)

    assert calls
    assert output is sentinel


@requires_cuda_msda_extension
def test_dfine_attention_default_backend_backward_cuda():
    torch.manual_seed(9)
    batch, queries, embed_dim, heads, levels, points = 2, 5, 32, 4, 3, 4
    _, value_tuple, shapes = _make_value_tuple(batch, heads, embed_dim // heads, device="cuda")
    value_tuple = tuple(v.detach().requires_grad_(True) for v in value_tuple)
    query = torch.randn(batch, queries, embed_dim, device="cuda", requires_grad=True)
    reference_points = torch.rand(batch, queries, 1, 4, device="cuda")

    module = MSDeformableAttention(embed_dim, heads, levels, points, method="default").cuda()
    output = module(query, reference_points, value_tuple, shapes)
    loss = output.square().mean()
    loss.backward()

    assert query.grad is not None
    assert all(v.grad is not None for v in value_tuple)
