"""Thorlabs backend against a fake ``pylablib`` injected via sys.modules (no hardware)."""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from chipmap.stage import LimitError, StageStopped

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "thorlabs_example.json"


class FakeMotor:
    instances = {}

    def __init__(self, conn, scale="step"):
        self.serial, self.scale = conn, scale
        self.pos = 0.0
        self.calls = []
        self.velocity = None
        self.closed = False
        FakeMotor.instances[conn] = self

    def move_to(self, position, channel=None, scale=True):
        self.calls.append(("move_to", position))
        self.pos = position

    def wait_move(self, channel=None, timeout=None):
        self.calls.append(("wait_move", timeout))

    def get_position(self, channel=None, scale=True):
        return self.pos

    def home(self, sync=True, force=False, channel=None, timeout=None):
        self.calls.append(("home", force))
        self.pos = 0.0

    def stop(self, immediate=False, sync=True, channel=None):
        self.calls.append(("stop", immediate))

    def setup_velocity(self, min_velocity=None, acceleration=None, max_velocity=None, channel=None,
                       scale=True):
        self.velocity = max_velocity

    def close(self):
        self.closed = True


@pytest.fixture
def fake_pylablib(monkeypatch):
    FakeMotor.instances = {}
    thorlabs = types.SimpleNamespace(
        KinesisMotor=FakeMotor,
        list_kinesis_devices=lambda: [("27000001", "Fake KDC101")])
    devices = types.ModuleType("pylablib.devices")
    devices.Thorlabs = thorlabs
    root = types.ModuleType("pylablib")
    root.devices = devices
    monkeypatch.setitem(sys.modules, "pylablib", root)
    monkeypatch.setitem(sys.modules, "pylablib.devices", devices)
    return thorlabs


def make_stage(**overrides):
    from chipmap.stage.thorlabs import ThorlabsKinesisStage
    cfg = json.loads(CONFIG.read_text())
    cfg["axes"]["x"].update(sign=1, offset_mm=2.0, limits_mm=[0.0, 20.0])
    cfg["axes"]["y"].update(sign=-1, offset_mm=10.0, limits_mm=[-5.0, 15.0], scale=34555.0)
    cfg["axes"]["z"].update(sign=1, offset_mm=0.0, limits_mm=[-1.0, 1.0])
    cfg.update(overrides)
    return ThorlabsKinesisStage.from_config(cfg)


def test_example_config_is_valid(fake_pylablib):
    from chipmap.stage import create_stage
    s = create_stage(str(CONFIG))
    assert s.name == "thorlabs-kinesis" and not s.simulated
    assert s.limits.z == (-12.0, 0.0)
    s.connect()
    assert set(FakeMotor.instances) == {"27000001", "27000002", "27000003"}
    assert all(m.velocity == 2.0 for m in FakeMotor.instances.values())


def test_unit_sign_offset_conversion(fake_pylablib):
    s = make_stage()
    s.connect()
    mx, my, mz = (FakeMotor.instances[k] for k in ("27000001", "27000002", "27000003"))
    assert my.scale == 34555.0 and mx.scale == "stage"
    s.home()
    assert s.is_homed
    s.move_to(5.0, 4.0, 0.5)
    assert mx.pos == pytest.approx(3.0)          # (5 - 2) / +1
    assert my.pos == pytest.approx(6.0)          # (4 - 10) / -1
    assert mz.pos == pytest.approx(0.5)
    assert np.allclose(s.position(), [5.0, 4.0, 0.5])
    assert ("wait_move", s.poll_s) in mx.calls


def test_limits_applied_before_any_motor_call(fake_pylablib):
    s = make_stage()
    s.connect()
    for bad in [(25.0, 0, 0), (5.0, 16.0, 0), (5.0, 0, -2.0)]:
        with pytest.raises(LimitError):
            s.move_to(*bad)
    assert not any(c[0] == "move_to" for m in FakeMotor.instances.values() for c in m.calls)


def test_stop_and_close(fake_pylablib):
    s = make_stage()
    s.connect()
    s.stop()
    assert all(("stop", True) in m.calls for m in FakeMotor.instances.values())
    with pytest.raises(StageStopped):
        s.move_to(5, 5, 0)
    s.close()
    assert all(m.closed for m in FakeMotor.instances.values())


def test_list_devices(fake_pylablib):
    from chipmap.stage.thorlabs import list_devices
    assert list_devices() == [("27000001", "Fake KDC101")]


def test_bad_sign_rejected():
    from chipmap.stage.thorlabs import AxisConfig
    with pytest.raises(ValueError):
        AxisConfig(serial="1", sign=2)
