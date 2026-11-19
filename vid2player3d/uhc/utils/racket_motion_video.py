"""Optional low-resolution mesh/racket diagnostics; imported only for --verbose."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from uhc.utils.retarget_motion_video import ComparisonVideo


class RacketComparisonVideo(ComparisonVideo):
    size = (960, 600)
    fps = 30.

    def _model(self, gender):
        from uhc.smpllib.smpl_parser import SMPL_Parser
        from uhc.utils.correct_racket_motion import PROJECT
        if gender not in self.models:
            self.models[gender] = SMPL_Parser(str(PROJECT/'data/smpl'), gender=gender).to(self.device)
        return self.models[gender]

    @staticmethod
    def camera(points, eye, width, height):
        """One fixed camera per clip; fitting includes both poses and rackets."""
        forward = -np.asarray(eye, dtype=float)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0., 0., 1.])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        basis = np.stack((right, up))
        xy = np.asarray(points).reshape(-1, 3) @ basis.T
        low, high = xy.min(0)-.12, xy.max(0)+.12
        center = (low+high)/2
        scale = min((width-24)/(high[0]-low[0]), (height-48)/(high[1]-low[1]))

        def project(vertices):
            xy = (np.asarray(vertices) @ basis.T-center)*scale
            return xy*[1., -1.]+[width/2, (height+24)/2]
        return forward, project

    def panel(self, src, dst, faces, joints, rackets, camera, size, title, arm_ids):
        import cv2
        width, height = size
        self.forward, project = camera
        image = np.full((height, width, 3), (32, 29, 25), dtype=np.uint8)
        ghost = image.copy()
        self._mesh(ghost, src, faces, project, self.original_color)
        image = cv2.addWeighted(ghost, .42, image, .58, 0)
        orange = image.copy()
        self._mesh(orange, dst, faces, project, self.result_color)
        image = cv2.addWeighted(orange, .80, image, .20, 0)
        # Draw the original arm as a faint line even when hidden by the new mesh.
        for j, color in ((0, (135, 95, 55)), (1, (35, 140, 245))):
            if arm_ids:
                points = np.rint(project(joints[j][arm_ids])).astype(np.int32)
                cv2.polylines(image, [points], False, color, 1, cv2.LINE_AA)
            if rackets is not None:
                rim, handle = rackets[j]
                color = (180, 115, 55) if j == 0 else (35, 160, 255)
                cv2.polylines(image, [np.rint(project(rim)).astype(np.int32)], True, color, 2, cv2.LINE_AA)
                line = np.rint(project(handle)).astype(np.int32)
                cv2.line(image, tuple(line[0]), tuple(line[1]), color, 2, cv2.LINE_AA)
        cv2.rectangle(image, (0, 0), (width, 26), (20, 18, 16), -1)
        cv2.putText(image, title, (9, 18), cv2.FONT_HERSHEY_SIMPLEX, .47, (235, 235, 235), 1, cv2.LINE_AA)
        return image


def write_comparison_video(path, motion, sequence, corrected, profile, device='cpu', batch_size=32):
    """Render every source frame at native FPS in root-anchored comparisons.

    Fresh SMPL meshes use source shape/scale; no render-cache coordinate guesses.
    Root translation is removed from BOTH poses only for visualization. Original
    root orientation is retained so turns and stroke mechanics remain visible.
    """
    import cv2
    from uhc.smpllib.smpl_parser import SMPL_BONE_ORDER_NAMES
    n = len(corrected)
    fps = float(sequence.fps)
    # Preserve every source frame so fast racket motion remains inspectable.
    indices = np.arange(n)
    joints, rotations = [], []
    for pose in (sequence.local_xyzw, corrected):
        p, r = sequence.geometry(pose)
        joints.append(p[indices]-sequence.root[indices, None])
        rotations.append(r[indices])
    arm_ids, rackets = [], None
    if profile is not None:
        arm_ids = [sequence.joint_names.index(name) for name in profile.joints]
        w = arm_ids[-1]
        theta = np.linspace(0, 2*np.pi, 33)
        across = np.cross(profile.normal, profile.shaft)
        local_rim = profile.head_offset+profile.radius*(np.cos(theta)[:, None]*profile.shaft+
                                                       np.sin(theta)[:, None]*across)
        local_handle = np.stack((np.zeros(3), profile.head_offset-profile.shaft*profile.radius))
        rackets = []
        for p, r in zip(joints, rotations):
            rim = p[:, w, None]+np.einsum('tij,pj->tpi', r[:, w], local_rim)
            handle = p[:, w, None]+np.einsum('tij,pj->tpi', r[:, w], local_handle)
            rackets.append((rim, handle))
    # Cameras are named relative to the player's initial anatomical shoulders.
    right = joints[0][0, sequence.joint_names.index('R_Shoulder')]-joints[0][0, sequence.joint_names.index('L_Shoulder')]
    right[2] = 0
    right /= max(np.linalg.norm(right), 1e-8)
    if np.linalg.norm(right) < .5:
        right = np.array([1., 0., 0.])
    front = np.cross(right, [0., 0., 1.])
    all_points = np.concatenate(joints, axis=1).reshape(-1, 3)
    if rackets is not None:
        rims = np.concatenate([r[0].reshape(-1, 3) for r in rackets])
        all_points = np.concatenate((all_points, rims))
    # Fit the player and full racket sweep once. Every view is fixed in the
    # root-anchored scene: no wrist tracking, vertical following, or auto-zoom.
    overview = RacketComparisonVideo.camera(all_points, front+.6*right+[0., 0., .35], 640, 568)
    player_cameras = [RacketComparisonVideo.camera(all_points, eye, 320, 200)
                      for eye in (front, right, -right)]
    camera_height = float((all_points[:, 2].min()+all_points[:, 2].max())/2)
    order = [sequence.joint_names.index(name) for name in SMPL_BONE_ORDER_NAMES]
    body = motion._motion_bodies[0].cpu().numpy()
    scale = float(motion._motion_body_scales[0])
    gender = {0: 'neutral', 1: 'male', 2: 'female'}[int(body[0])]
    video = RacketComparisonVideo(Path(path), device, batch_size)
    video.fps = fps
    with video:
        model = video._model(gender)
        for begin in range(0, len(indices), batch_size):
            selected = indices[begin:begin+batch_size]
            meshes = []
            for quaternions in (sequence.local_xyzw, corrected):
                pose = Rotation.from_quat(quaternions[selected][:, order].reshape(-1, 4)).as_rotvec().reshape(-1, 72)
                meshes.append(video._vertices(model, pose, body[1:11], np.zeros((len(selected), 3)), scale))
            for k, source_frame in enumerate(selected):
                frame = begin+k
                jr = [j[frame] for j in joints]
                rr = None if rackets is None else [(rim[frame], handle[frame]) for rim, handle in rackets]
                image = np.full((600, 960, 3), (20, 18, 16), dtype=np.uint8)
                common = (meshes[0][k], meshes[1][k], model.faces, jr, rr)
                title = f'Root anchored | source frame {source_frame}/{n-1} | {source_frame/sequence.fps:.2f}s'
                image[32:, :640] = video.panel(*common, overview, (640, 568), title, arm_ids)
                for j, (camera, label) in enumerate(zip(player_cameras, ('Front', 'Right', 'Left'))):
                    image[j*200:(j+1)*200, 640:] = video.panel(
                        *common, camera, (320, 200), 'Player '+label.lower(), arm_ids)
                cv2.putText(image, 'Before (blue ghost)', (10, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (235, 145, 65), 1, cv2.LINE_AA)
                cv2.putText(image, 'Corrected (orange)', (210, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (35, 140, 245), 1, cv2.LINE_AA)
                if profile is None:
                    cv2.putText(image, 'Unknown hand: unchanged, racket omitted', (12, 588), cv2.FONT_HERSHEY_SIMPLEX, .45, (230, 230, 230), 1)
                video.writer.append_data(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return dict(file=Path(path).name, fps=fps, frames=len(indices), resolution=[960, 600],
                source_frame_indices=indices.tolist(), root_translation='removed independently from both poses',
                cameras='fixed root overview and player front/right/left views relative to initial shoulders; no camera tracking',
                inset_camera_height_root_m=camera_height, inset_camera_height_fixed=True,
                playback='kinematic reference poses; original root orientation retained',
                source_color='blue ghost', corrected_color='orange')
