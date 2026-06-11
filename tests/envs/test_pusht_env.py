import numpy as np
import pytest

from stable_worldmodel.envs.pusht.env import PushT


def test_pusht_eval_state_uses_block_pose_not_agent_pose():
    env = PushT()
    env.goal_pose = np.array([256.0, 256.0, 0.0])
    env.variation_space.set_value({'block.shape': 2})

    cur_state = np.array([32.0, 64.0, 256.0, 256.0, 0.0, 0.0, 0.0])
    legacy_goal_state = np.array([400.0, 400.0, 256.0, 256.0, 0.0, 0.0, 0.0])

    success, distance = env.eval_state(legacy_goal_state, cur_state)

    assert success is True
    assert distance == pytest.approx(0.0)


@pytest.mark.parametrize(
    'shape_id,angle,expected_success,expected_angle_diff',
    [
        (4, np.pi / 2, True, 0.0),
        (7, np.pi / 2, True, 0.0),
        (5, np.pi, True, 0.0),
        (3, np.pi, True, 0.0),
        (2, np.pi / 2, False, np.pi / 2),
    ],
)
def test_pusht_eval_state_respects_block_shape_rotational_symmetry(
    shape_id,
    angle,
    expected_success,
    expected_angle_diff,
):
    env = PushT()
    env.goal_pose = np.array([256.0, 256.0, 0.0])
    env.variation_space.set_value({'block.shape': shape_id})

    cur_state = np.array([0.0, 0.0, 256.0, 256.0, angle, 0.0, 0.0])

    success, distance = env.eval_state(env.goal_pose, cur_state)

    assert success is expected_success
    assert distance == pytest.approx(expected_angle_diff)


def test_pusht_reset_keeps_goal_pose_variation():
    env = PushT()
    goal_pose = np.array([123.0, 234.0, 0.25])

    try:
        _, info = env.reset(
            seed=0,
            options={
                'variation_values': {
                    'goal.position': goal_pose[:2],
                    'goal.angle': goal_pose[2],
                }
            },
        )

        np.testing.assert_allclose(info['goal_pose'], goal_pose)
    finally:
        env.close()


def test_pusht_set_goal_state_syncs_goal_pose_for_dataset_eval():
    env = PushT()
    goal_state = np.array([10.0, 20.0, 30.0, 40.0, 1.2, 0.0, 0.0])

    env._set_goal_state(goal_state)

    np.testing.assert_allclose(env.goal_state, goal_state)
    np.testing.assert_allclose(env.goal_pose, goal_state[2:5])
