from engine.solver.afss import AFSSController


def test_segmentation_joint_score_uses_lowest_metric():
    controller = AFSSController(random_seed=0)
    controller.initialize_states(total_samples=1)
    controller.update_image_metrics(
        0,
        box_precision=0.9,
        box_recall=0.8,
        mask_precision=0.7,
        mask_recall=0.6,
    )

    assert controller.states[0]["score"] == 0.6
