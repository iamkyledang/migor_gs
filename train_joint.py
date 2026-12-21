"""
MIGOR-GS Step 4b joint stage (2026-11-23): after Phase II, the interface (G_I, D_I) and the reflection (G_R, D_R and the
blend modules) train together on the original images; Phase I is no longer frozen.

    I_hat = (1 - alpha) B_g + alpha R,     B_g = B.detach() + s (B - B.detach()),     s = 1 - w (1 - s_glass)

w is the soft-gating weight of the glass (1 in a support, the glass map in its band, 0 elsewhere): off the glass B
trains freely, on the glass its gradient starts at joint_gate and ramps linearly to 1 over the stage, so R explains
the glass residual first. Losses: those of Phase II (image, D-SSIM, motion, optical) on the composite.
No densification. The glass planes, the first-hit geometry and the occlusion test stay those of the cached Phase II
direct pass (they are fixed by the framework). Nothing else constrains B: it may keep the reflection, and G_R explains
only what B cannot.

Memory: the previous frame of the motion loss is rendered without gradients, so only one frame keeps activations.

    python train_joint.py -m <model> [--joint_fraction 0.3] [--joint_gate 0.1]

Needs <model>/interface/, glass_geometry.json and reflection/ (Phase II).
Writes <model>/joint/{interface.pth, reflection.pth} (the same format as the phase checkpoints; render.py prefers
them) and training.jsonl.
"""

import json
import os
import sys
from argparse import ArgumentParser, Namespace

import torch
from tqdm import tqdm

from arguments import ModelParams, ReflectionOptimizationParams, load_model_args, save_config
from gaussian_renderer.composition import render_composite
from gaussian_renderer.interface import render_interface
from gaussian_renderer.composition import blend_parameter_groups
from scene import Scene
from scene.deformation import Deformation
from scene.gaussian_model import interface_field
from train_reflection import build_reflection, previous_frames, reflection_losses
from utils.checkpoint_utils import load_checkpoint, restore_phase, save_checkpoint
from utils.glass_geometry import first_hit
from utils.model_io import direct_pass_for, load_glass, occlusion_settings
from utils.run_utils import TrainingLog, ViewSampler, seed_everything

PHASE = 'joint'


def gate(direct, weight, s_glass):
    """B with its gradient scaled by s = 1 - w (1 - s_glass) per pixel (the value is unchanged)."""
    scale = 1 - weight * (1 - s_glass)
    return direct.detach() + scale * (direct - direct.detach())


def joint_iterations(reflection_iterations, fraction):
    return max(1, int(round(reflection_iterations * fraction)))


def training(model_args, opt, resume=True, quiet=False):
    seed_everything(model_args.seed)
    root = model_args.model_path
    folder = os.path.join(root, PHASE)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(root, 'interface', 'config.json')) as f:
        interface_opt = Namespace(**json.load(f))
    with open(os.path.join(root, 'reflection', 'config.json')) as f:
        reflection_config = Namespace(**json.load(f))
    params = pipe = reflection_config  # Phase II model and pipeline settings (renderer, ray epsilon) as trained
    total = joint_iterations(reflection_config.iterations, opt.joint_fraction)
    save_config(os.path.join(folder, 'config.json'), opt, Namespace(joint_iterations=total))

    scene = Scene(model_args)
    patches, glass_record = load_glass(model_args)
    settings = glass_record.get('settings', {'ablate_occlusion': True})
    field = interface_field(model_args)
    deformation = Deformation(3, model_args, scene.center, scene.extent, static=model_args.static_interface)
    reflection, reflection_deformation, optical, constant, reflectance = build_reflection(model_args, params, scene, len(patches))
    blend = {'optical': optical, 'constant': constant, 'reflectance': reflectance}
    joint_interface, joint_reflection = os.path.join(folder, 'interface.pth'), os.path.join(folder, 'reflection.pth')
    resuming = resume and os.path.exists(joint_reflection)
    interface_state = load_checkpoint(joint_interface if resuming else os.path.join(root, 'interface', 'latest.pth'))
    reflection_state = load_checkpoint(joint_reflection if resuming else os.path.join(root, 'reflection', 'latest.pth'))
    # The cached direct pass of the field as Phase II saw it: first-hit geometry, occluders and the glass map.
    frozen, frozen_deformation = interface_field(model_args), Deformation(3, model_args, scene.center, scene.extent, static=model_args.static_interface)
    restore_phase(load_checkpoint(os.path.join(root, 'interface', 'latest.pth')), frozen, frozen_deformation)
    direct_pass = direct_pass_for(frozen, frozen_deformation, patches, settings, opt.cache_views)

    restore_phase(interface_state, field, deformation, interface_opt, interface_opt.deform_lr * 0.01)
    restore_phase(reflection_state, reflection, reflection_deformation, opt, opt.deform_lr * 0.01)
    for group in field.optimizer.param_groups:  # the schedules ended: final position rates
        if group['name'] == 'xyz':
            group['lr'] = interface_opt.position_lr_final * field.spatial_lr_scale
    for group in reflection.optimizer.param_groups:
        if group['name'] == 'xyz':
            group['lr'] = opt.position_lr_final * reflection.spatial_lr_scale
    for name, module in blend.items():
        if module is not None:
            module.load_state_dict(reflection_state['modules'][name])
    blend_groups = blend_parameter_groups(blend, opt.optical_lr, opt.gate_lr)
    blend_optimizer = torch.optim.Adam(blend_groups) if blend_groups else None
    start = reflection_state.get('joint_iteration', 0) if resuming else 0

    def render(cam, s_glass, grad=True):
        direct = direct_pass(cam)
        with torch.set_grad_enabled(grad):
            deformed = deformation(field, cam.time)
            live = render_interface(cam, field, deformation, deformed=deformed)['direct']
            geometry = first_hit(cam, patches, pipe.ray_epsilon, occlusion_settings(settings, direct), direct.get('glass_map'))
            direct = {**direct, 'direct': gate(live, geometry['weight'][None], s_glass)}
            out = render_composite(cam, direct, reflection, reflection_deformation, patches, settings, params, pipe, optical, constant,
                                   reflectance=reflectance)
            return out

    log = TrainingLog(folder)
    cameras = scene.getTrainCameras()
    sampler = ViewSampler(cameras)
    previous_of = previous_frames(cameras)
    progress = tqdm(range(start + 1, total + 1), desc='Joint', initial=start, total=total, disable=quiet)
    for step in progress:
        s_glass = opt.joint_gate + (1 - opt.joint_gate) * step / total
        cam = sampler.next()
        out = render(cam, s_glass)
        previous_cam = previous_of.get(cam.uid) if opt.lambda_motion > 0 else None
        previous = None
        if previous_cam is not None:
            with torch.no_grad():
                previous = render(previous_cam, s_glass, grad=False)
        losses = reflection_losses(out, cam, opt, previous, previous_cam, learned_correction=optical is not None)
        loss = sum(losses.values())
        if not torch.isfinite(loss):
            raise RuntimeError(f'joint loss is not finite at step {step}; the last checkpoint is intact')
        loss.backward()
        with torch.no_grad():
            for optimizer in (field.optimizer, deformation.optimizer, reflection.optimizer, reflection_deformation.optimizer, blend_optimizer):
                if optimizer is not None:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            if step % 10 == 0:
                progress.set_postfix(loss=f'{loss.item():.4f}', gate=f'{s_glass:.2f}')
            if step % 100 == 0 or step == total:
                log.write(step, loss=loss, gate=s_glass, **losses)
            if step % max(250, total // 8) == 0 or step == total:
                save_checkpoint(joint_interface, field, deformation, interface_state['iteration'])
                save_checkpoint(joint_reflection, reflection, reflection_deformation, reflection_state['iteration'], modules=blend,
                                optimizers={'blend': blend_optimizer})
                state = torch.load(joint_reflection, map_location='cpu', weights_only=False)
                state['joint_iteration'] = step
                torch.save(state, joint_reflection)
    return total


def joint_done(model_path):
    """The joint step reached, or (None) has not started."""
    path = os.path.join(model_path, PHASE, 'reflection.pth')
    return torch.load(path, map_location='cpu', weights_only=False).get('joint_iteration') if os.path.exists(path) else None


def parse(argv, known=False):
    parser = ArgumentParser(description='MIGOR-GS Step 4b joint stage')
    model, optimization = ModelParams(parser, sentinel=True), ReflectionOptimizationParams(parser)
    parser.add_argument('--quiet', action='store_true')
    args, unknown = parser.parse_known_args(argv) if known else (parser.parse_args(argv), [])
    if not args.model_path:
        parser.error('-m is required')
    model_args = model.extract(args)
    model_args.model_path = os.path.abspath(model_args.model_path)
    return load_model_args(model_args), optimization.extract(args), args


def main(argv=None, known=False):
    model_args, opt, args = parse(sys.argv[1:] if argv is None else argv, known)
    total = training(model_args, opt, quiet=args.quiet)
    print('Joint stage done:', os.path.join(model_args.model_path, PHASE), f'({total} steps)')


if __name__ == '__main__':
    main()
