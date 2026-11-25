"""Avoid rendering images that the queued-action policy does not consume."""
import os


def state_observation(env):
    return {'endpose': {
        'left_endpose': env.get_arm_pose('left'),
        'left_gripper': env.robot.get_left_gripper_val(),
        'right_endpose': env.get_arm_pose('right'),
        'right_gripper': env.robot.get_right_gripper_val(),
    }}


def policy_observation(env, model):
    if os.environ.get('LILAWAM_LAZY_OBS') != '1' or env.eval_video_path is not None:
        return env.get_obs()
    if not model.action_queue:
        name = model.processor.camera_name
        cameras = dict(zip(env.cameras.static_camera_name, env.cameras.static_camera_list))
        if name not in cameras:
            return env.get_obs()
        env._update_render()
        camera = cameras[name]
        camera.take_picture()
        # Same conversion as RoboTwin Camera.get_rgba; only this camera is consumed.
        rgb = (camera.get_picture('Color') * 255).clip(0, 255).astype('uint8')[:, :, :3]
        observation = state_observation(env)
        observation['observation'] = {name: {'rgb': rgb}}
        return observation
    # _update_render also advances randomized lighting and its RNG: keep every call.
    env._update_render()
    return state_observation(env)
