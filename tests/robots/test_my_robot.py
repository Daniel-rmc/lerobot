import numpy as np

from lerobot.robots.my_robot import MyRobot, ConfigMyRobot


def test_my_robot_features():
    cfg = ConfigMyRobot()
    r = MyRobot(cfg)
    assert "proprio.q" in r.observation_features
    assert "action" in r.action_features
    dim = r.action_features["action"][0]
    assert dim == cfg.dof + (1 if cfg.has_gripper else 0)


def test_my_robot_connect_cycle():
    cfg = ConfigMyRobot()
    r = MyRobot(cfg)
    assert not r.is_connected
    r.connect(calibrate=False)
    assert r.is_connected
    obs = r.get_observation()
    assert "proprio.q" in obs
    act_dim = r.action_features["action"][0]
    dummy_action = {"action": np.zeros((act_dim,), dtype=np.float32)}
    sent = r.send_action(dummy_action)
    assert sent["action"].shape[0] == act_dim
    r.disconnect()