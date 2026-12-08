from engine.extre_module.export import get_dynamic_profile_shapes


def test_dynamic_profile_shapes_for_multimodal_inputs():
    shapes = get_dynamic_profile_shapes(["rgb", "npy", "orig_target_sizes"], (1, 3, 640, 640), workspace=2)
    assert shapes["rgb"][1] == (1, 3, 640, 640)
    assert shapes["npy"][1] == (1, 1, 640, 640)
    assert shapes["orig_target_sizes"] == ((1, 2), (1, 2), (1, 2))


def test_dynamic_profile_shapes_for_single_rgb_inputs():
    shapes = get_dynamic_profile_shapes(["images", "orig_target_sizes"], (1, 3, 640, 640), workspace=2)
    assert shapes["images"][1] == (1, 3, 640, 640)
    assert shapes["orig_target_sizes"] == ((1, 2), (1, 2), (1, 2))
