def test_deformable_detr_msda_is_importable_from_misc():
    import engine.misc.deformable_detr_msda as msda_adapter

    assert callable(msda_adapter.deformable_detr_msda_core_default)
    assert callable(msda_adapter.should_use_deformable_detr_msda)
