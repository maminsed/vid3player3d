"""Display-free replay of recorded physics poses, with no policy/physics updates."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch
from PIL import Image, ImageDraw


def validate_render_device(device):
    """Exercise the compiled rasterizer before creating evaluation outputs."""
    device = torch.device(device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError(f'--rl_device {device} requires CUDA, but CUDA is unavailable.')
        index = torch.cuda.current_device() if device.index is None else device.index
        if not 0 <= index < torch.cuda.device_count():
            raise ValueError(f'--rl_device {device} selects an unavailable CUDA device '
                             f'({torch.cuda.device_count()} devices visible).')
    elif device.type != 'cpu':
        raise ValueError('Evaluation rendering supports --rl_device cpu or cuda[:index].')
    try:
        from pytorch3d.renderer import rasterize_meshes
        from pytorch3d.structures import Meshes
        vertices = torch.tensor([[-.5, -.5, 1.], [.5, -.5, 1.], [0., .5, 1.]], device=device)
        faces = torch.tensor([[0, 1, 2]], device=device)
        rasterize_meshes(Meshes(verts=[vertices], faces=[faces]), image_size=8,
                         faces_per_pixel=1, bin_size=0)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    except Exception as error:
        raise RuntimeError(f'Close-up renderer cannot run on --rl_device {device}: {error}') from error
    return device


def select_shot_frames(samples, contact_step, control_dt, racket_center):
    """Unique interval boundaries, preserving original rollout numbering and time."""
    if not samples:
        return [], None, 'no_physics_samples'
    frames = []
    for i, sample in enumerate(samples):
        prefixes = ('pre_', 'post_') if i == 0 else ('post_',)
        for prefix in prefixes:
            # Initial pre-state is frame zero; subsequent frames are 1-based
            # post-simulate poses. Interval IDs match rollout.npz (zero-based).
            frames.append(dict(
                physics_frame=0 if prefix == 'pre_' else i + 1,
                control_step=int(sample['control_step']),
                physics_interval=int(sample['interval_in_control_step']),
                boundary='pre' if prefix == 'pre_' else 'post',
                time_s=float(sample['time_start_s' if prefix == 'pre_' else 'time_end_s']),
                body_state=sample[prefix + 'body_state'],
                ball_state=sample[prefix + 'ball_state']))
    accepted = next((s for s in samples if bool(s.get('accepted_contact', False))), None)
    def finite_pose(frame):
        return (np.isfinite(frame['body_state'][:, :7]).all()
                and (np.linalg.norm(frame['body_state'][:, 3:7], axis=-1) > 1e-8).all()
                and np.isfinite(frame['ball_state'][:3]).all())

    if accepted is not None:
        center, reason = float(accepted['time_end_s']), 'first_accepted_contact'
    elif contact_step is not None:
        center, reason = contact_step * control_dt, 'first_contact_control_step'
    else:
        from scipy.spatial.transform import Rotation
        distances = []
        for frame in frames:
            if not finite_pose(frame):
                distances.append(np.inf)
                continue
            body = frame['body_state'][racket_center['wrist_id']]
            head = body[:3] + Rotation.from_quat(body[3:7]).apply(racket_center['offset'])
            distances.append(np.linalg.norm(frame['ball_state'][:3] - head))
        finite = np.isfinite(distances)
        if not finite.any():
            return [], None, 'no_finite_poses'
        center = frames[int(np.where(finite, distances, np.inf).argmin())]['time_s']
        reason = 'closest_approach_no_contact'
    # IsaacGym exposes dt with float32 precision: thirty 60 Hz intervals can
    # exceed 0.5 s by a few nanoseconds. Keep the intended boundary poses.
    selected = [f for f in frames if center - .5 - 1e-6 <= f['time_s'] <= center + .5 + 1e-6
                and finite_pose(f)]
    return selected, center, reason


def fixed_camera(points, right, ball, pelvis, righthand):
    """Fit only the shot's core, allowing follow-through to leave the frame."""
    right = np.array(right, dtype=float, copy=True)
    right[2] = 0
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1., 0., 0.])
    right /= np.linalg.norm(right)
    forehand = (np.dot(ball - pelvis, right) >= 0) == bool(righthand)
    # Court sidelines run along Y. Always look horizontally along world X,
    # independently of the player's shoulder turn: no yaw offset or tilt.
    side = 1 if ball[0] >= pelvis[0] else -1
    forward = np.array([-float(side), 0., 0.])
    screen_right = np.cross(forward, [0., 0., 1.])
    screen_right /= np.linalg.norm(screen_right)
    up = np.cross(screen_right, forward)
    basis = np.stack((screen_right, up, forward))
    projected = np.asarray(points).reshape(-1, 3) @ basis.T
    low, high = projected.min(0), projected.max(0)
    center = ((low + high) / 2) @ basis
    half_height = max((high[1] - low[1]) / 2, (high[0] - low[0]) / (2 * 640 / 408), .4) * 1.18
    return dict(target=center.tolist(), basis=basis.tolist(), half_height_m=float(half_height),
                side='right' if side == 1 else 'left', stroke='forehand' if forehand else 'backhand',
                fitting_window_s=.15, fixed_in_world=True, view='court_sideline',
                framing='full_body_and_racket')


class ShotCloseupRenderer:
    size = (640, 480)

    def __init__(self, asset_file, body_names, device, ball_radius):
        import trimesh
        from scipy.spatial.transform import Rotation
        self.device = torch.device(device)
        self.names = {name: i for i, name in enumerate(body_names)}
        root = ET.parse(asset_file).getroot()
        asset_file = Path(asset_file)
        compiler = root.find('compiler')
        meshdir = compiler.get('meshdir', '') if compiler is not None else ''
        mesh_assets = {m.get('name'): m for m in root.findall('./asset/mesh')}
        vertices, faces, ids, colors, face_sides = [], [], [], [], []
        self.fit_parts = []

        def add(mesh, body_id, color, fit=True, racket_face_sides=None):
            offset = sum(len(v) for v in vertices)
            vertices.append(np.asarray(mesh.vertices))
            faces.append(np.asarray(mesh.faces) + offset)
            ids.extend([body_id] * len(mesh.vertices))
            colors.extend([color] * len(mesh.faces))
            face_sides.extend([0] * len(mesh.faces) if racket_face_sides is None else racket_face_sides)
            self.fit_parts.extend([fit] * len(mesh.vertices))

        for body in root.findall('.//body'):
            name = body.get('name')
            if name not in self.names or name == 'Racket':
                continue
            for geom in body.findall('geom'):
                if geom.get('type') != 'mesh':
                    raise ValueError(f'Close-up body geometry must be a mesh: {name}')
                asset = mesh_assets[geom.get('mesh')]
                mesh = trimesh.load(str(asset_file.parent / meshdir / asset.get('file')), force='mesh', process=False)
                mesh.vertices *= np.fromstring(asset.get('scale', '1 1 1'), sep=' ')
                q = np.fromstring(geom.get('quat', '1 0 0 0'), sep=' ')
                mesh.vertices = Rotation.from_quat(q[[1, 2, 3, 0]]).apply(mesh.vertices)
                mesh.vertices += np.fromstring(geom.get('pos', '0 0 0'), sep=' ')
                add(mesh, self.names[name], [.38, .78, .12])

        racket = root.find(".//body[@name='Racket']")
        if racket is None:
            raise ValueError('Close-up rendering requires a Racket body in the asset.')
        wrist = next(b for b in root.findall('.//body') if racket in list(b))
        wrist_id = self.names[wrist.get('name')]
        attachment = np.fromstring(racket.get('pos', '0 0 0'), sep=' ')
        q = np.fromstring(racket.get('quat', '1 0 0 0'), sep=' ')
        rotation = Rotation.from_quat(q[[1, 2, 3, 0]])
        head = None
        # Build XML-local geometry in its parent wrist frame. The simulator can
        # rebase the fixed racket body during import, so its raw pose is unsafe.
        for geom in racket.findall('geom'):
            if geom.get('type') != 'cylinder' or 'fromto' not in geom.attrib:
                raise ValueError('Close-up racket requires cylinder fromto geometry.')
            ends = np.fromstring(geom.get('fromto'), sep=' ').reshape(2, 3)
            radius = float(geom.get('size').split()[0])
            mesh = trimesh.creation.cylinder(radius=radius, segment=ends, sections=24)
            is_head = np.linalg.norm(ends[1] - ends[0]) <= 2 * radius
            sides = None
            if is_head:
                # The reward's +normal runs from the first XML endpoint to the
                # second. Classify caps before moving into the wrist frame.
                axis = ends[1] - ends[0]
                axis /= np.linalg.norm(axis)
                alignment = mesh.face_normals @ axis
                sides = np.where(np.abs(alignment) > .99, np.sign(alignment), 0).astype(int)
            mesh.vertices = rotation.apply(mesh.vertices) + attachment
            add(mesh, wrist_id, [.95, .72, .16] if is_head else [.85, .85, .85],
                racket_face_sides=sides)
            if is_head:
                head = rotation.apply(ends.mean(0)) + attachment
        if head is None:
            raise ValueError('No racket head cylinder found.')
        self.racket_center = dict(wrist_id=wrist_id, offset=head)
        # Ball has its own pose slot, appended after the humanoid states.
        add(trimesh.creation.icosphere(subdivisions=1, radius=ball_radius), len(body_names), [.95, .12, .6], False)
        self.vertices = torch.tensor(np.concatenate(vertices), dtype=torch.float32, device=self.device)
        self.faces = torch.tensor(np.concatenate(faces), dtype=torch.int64, device=self.device)
        self.body_ids = torch.tensor(ids, dtype=torch.long, device=self.device)
        self.colors = torch.tensor(colors, dtype=torch.float32, device=self.device)
        self.racket_face_sides = torch.tensor(face_sides, dtype=torch.int8, device=self.device)
        self.fit_parts = torch.tensor(self.fit_parts, dtype=torch.bool, device=self.device)

    def world_vertices(self, frames):
        from vid2player.utils.racket_diagnostics import rotate_vector_xyzw
        bodies = np.stack([f['body_state'][:len(self.names), :7] for f in frames])
        balls = np.stack([f['ball_state'][:7] for f in frames])
        # Sphere orientation is irrelevant; avoid relying on ball quaternion data.
        balls[:, 3:7] = [0., 0., 0., 1.]
        poses = torch.as_tensor(np.concatenate((bodies, balls[:, None]), axis=1),
                                dtype=torch.float32, device=self.device)[:, self.body_ids]
        return poses[..., :3] + rotate_vector_xyzw(poses[..., 3:7], self.vertices)

    def render_batch(self, frames, camera, orientation_face_sign=0):
        from pytorch3d.renderer import rasterize_meshes
        from pytorch3d.structures import Meshes
        vertices = self.world_vertices(frames)
        basis = torch.tensor(camera['basis'], dtype=torch.float32, device=self.device)
        center = torch.tensor(camera['target'], dtype=torch.float32, device=self.device)
        view = (vertices - center) @ basis.T
        ndc = view / camera['half_height_m']
        # PyTorch3D's +X points left; depth increases away from the camera.
        ndc[..., 0] *= -1
        ndc[..., 2] = view[..., 2] + 100.
        meshes = Meshes(verts=list(ndc), faces=[self.faces] * len(frames))
        pix, _, _, _ = rasterize_meshes(meshes, image_size=(408, self.size[0]),
                                       faces_per_pixel=1, perspective_correct=False)
        triangles = vertices[:, self.faces]
        normals = torch.cross(triangles[:, :, 1] - triangles[:, :, 0],
                              triangles[:, :, 2] - triangles[:, :, 0], dim=-1)
        normals /= normals.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        light = torch.tensor([.3, -.5, .8], device=self.device)
        light /= light.norm()
        shades = .5 + .5 * (normals @ light).abs()
        colors = self.colors
        if orientation_face_sign in (-1, 1):
            colors = torch.where((self.racket_face_sides == orientation_face_sign)[:, None],
                                 colors.new_tensor([.10, .85, 1.]), colors)
        face_colors = (colors[None] * shades[..., None]).reshape(-1, 3)
        indices = pix[..., 0]
        image = face_colors[indices.clamp_min(0)]
        image[indices < 0] = image.new_tensor([.09, .11, .13])
        return (image.clamp(0, 1) * 255).byte().cpu().numpy()

    def export(self, path, samples, contact_step, control_dt, physics_dt, righthand, decoded_swing=None,
               orientation_face_sign=0):
        import imageio.v2 as imageio
        from vid2player.utils.controller_evaluation import _font
        frames, center, reason = select_shot_frames(samples, contact_step, control_dt, self.racket_center)
        metadata = dict(file=Path(path).name, backend='pytorch3d', device=str(self.device),
                        resolution=list(self.size), slowdown=4, fps=1 / (4 * physics_dt),
                        source_physics_dt_s=physics_dt, frame_count=len(frames),
                        orientation_face_sign=orientation_face_sign,
                        racket_face_colors={'rewarded': 'cyan', 'other': 'gold'},
                        center_time_s=center, selection=reason, decoded_swing_type=decoded_swing,
                        frame_numbering='physics_frame 0 is initial pre-state; control_step is 1-based; physics_interval is 0-based')
        if not frames:
            return dict(metadata, file=None)
        anchor = min(frames, key=lambda f: abs(f['time_s'] - center))
        core = [f for f in frames if abs(f['time_s'] - center) <= .15 + 1e-6]
        with torch.no_grad():
            points = self.world_vertices(core)[:, self.fit_parts].cpu().numpy()
            bodies = anchor['body_state']
            right = bodies[self.names['R_Shoulder'], :3] - bodies[self.names['L_Shoulder'], :3]
            camera = fixed_camera(points, right, anchor['ball_state'][:3],
                                  bodies[self.names['Pelvis'], :3], righthand)
            metadata['camera'] = camera
            font = _font(16)
            with imageio.get_writer(str(path), fps=metadata['fps'], codec='libx264', quality=5,
                                    macro_block_size=16, ffmpeg_params=['-preset', 'fast']) as writer:
                for begin in range(0, len(frames), 4):
                    batch = frames[begin:begin + 4]
                    for pixels, frame in zip(self.render_batch(batch, camera, orientation_face_sign), batch):
                        image = Image.new('RGB', self.size, (16, 20, 24))
                        image.paste(Image.fromarray(pixels), (0, 72))
                        draw = ImageDraw.Draw(image)
                        lines = [f"Physics frame {frame['physics_frame']} | control step {frame['control_step']} | interval {frame['physics_interval']} ({frame['boundary']})",
                                 f"t={frame['time_s']:.4f}s | 4x slow | {camera['side']} view | {camera['stroke']}",
                                 'Closest approach - no contact' if 'no_contact' in reason else f'Shot at t={center:.4f}s']
                        lines[2] += (' | Cyan: rewarded face' if orientation_face_sign in (-1, 1)
                                     else ' | Rewarded face: unselected')
                        for i, line in enumerate(lines):
                            draw.text((8, 3 + i * 22), line, font=font, fill='white')
                        writer.append_data(np.asarray(image))
        metadata['frames'] = [{key: f[key] for key in ('physics_frame', 'control_step', 'physics_interval', 'boundary', 'time_s')}
                              for f in frames]
        return metadata
