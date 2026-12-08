import sys
import types


def _install_tensorboard_stub():
    if "torch.utils.tensorboard" in sys.modules:
        return

    tensorboard_stub = types.ModuleType("torch.utils.tensorboard")

    class _DummySummaryWriter:
        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            pass

    tensorboard_stub.SummaryWriter = _DummySummaryWriter
    sys.modules["torch.utils.tensorboard"] = tensorboard_stub


def _install_cv2_stub():
    if "cv2" in sys.modules:
        return

    cv2_stub = types.ModuleType("cv2")
    cv2_stub.INTER_LINEAR = 1
    cv2_stub.INTER_NEAREST = 0
    cv2_stub.FONT_HERSHEY_SIMPLEX = 0
    cv2_stub.COLOR_BGR2RGB = 1
    cv2_stub.COLOR_RGB2BGR = 2
    cv2_stub.COLOR_BGR2HSV = 3
    cv2_stub.COLOR_HSV2BGR = 4
    cv2_stub.COLOR_BGR2HLS = 5
    cv2_stub.COLOR_HLS2BGR = 6
    cv2_stub.COLOR_BGR2GRAY = 7
    cv2_stub.COLOR_RGB2GRAY = 8
    cv2_stub.COLOR_GRAY2BGR = 9
    cv2_stub.COLOR_GRAY2RGB = 10

    def _cvt_color(image, _code):
        return image

    def _min_area_rect(points):
        xs = [float(point[0]) for point in points]
        ys = [float(point[1]) for point in points]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        return ((x_min + x_max) / 2.0, (y_min + y_max) / 2.0), (x_max - x_min, y_max - y_min), 0.0

    cv2_stub.cvtColor = _cvt_color
    cv2_stub.minAreaRect = _min_area_rect
    sys.modules["cv2"] = cv2_stub


_install_tensorboard_stub()
_install_cv2_stub()
