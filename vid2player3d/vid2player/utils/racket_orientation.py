"""Opt-in, bounded preparation/impact feedback from the simulated string bed.

The desired impulse is v_out - v_in. v_out is an approximate ballistic return
to the broad landing target, not a prediction of aerodynamic/spin dynamics.
No actor observations or commanded poses are used or changed here.
"""
from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Optional
import torch

from vid2player.utils.racket_diagnostics import rotate_vector_xyzw


@dataclass(frozen=True)
class OrientationSettings:
    gate_mode: str = 'racket_distance'
    score_mode: str = 'positive'
    face_mode: str = 'unsigned'
    wrong_face_scale: float = 1.
    contact_gate_enabled: bool = False
    edge_exclusion_deg: float = 5.
    edge_transition_deg: float = 5.
    angle_tolerance_deg: float = 30.
    angle_falloff_deg: float = 60.
    angle_zero_deg: float = 60.
    angle_penalty_full_deg: float = 90.
    preparation_s: float = .20
    late_tolerance_s: float = .10
    full_credit_before_s: float = 0.
    full_credit_after_s: float = 0.
    max_distance_m: float = .60
    flight_time_s: float = 1.40
    lateral_reach_m: float = 1.50
    forward_min_m: float = -.60
    forward_max_m: float = 1.50
    min_height_m: float = .45
    max_height_m: float = 2.50
    reach_falloff_m: float = .50
    movement_speed_mps: float = 4.
    max_preview_error_m: float = 1.
    reward_mode: str = 'preparation_and_impact'
    impact_score_mode: Optional[str] = None
    impact_clean_contact_blend: float = 0.


def resolve_orientation(config=None):
    if isinstance(config, OrientationSettings):
        result = config
    else:
        if config is not None and not isinstance(config, Mapping):
            raise ValueError('return_curriculum.orientation must be a mapping')
        try:
            result = OrientationSettings(**({} if config is None else config))
        except TypeError as error:
            raise ValueError('Invalid orientation options: ' + str(error)) from error
    if result.gate_mode not in ('racket_distance', 'player_reach'):
        raise ValueError('orientation.gate_mode must be racket_distance or player_reach')
    score_modes = {'score_mode': result.score_mode}
    if result.impact_score_mode is not None:
        score_modes['impact_score_mode'] = result.impact_score_mode
    for name, mode in score_modes.items():
        if mode not in ('positive', 'signed', 'signed_alignment'):
            raise ValueError('orientation.' + name + ' must be positive, signed or signed_alignment')
    score_modes = score_modes.values()
    if not isinstance(result.contact_gate_enabled, bool):
        raise ValueError('orientation.contact_gate_enabled must be boolean')
    if (result.contact_gate_enabled or 'signed_alignment' in score_modes) and result.face_mode != 'lateral':
        raise ValueError('Signed alignment and contact gating require lateral face selection')
    if result.reward_mode not in ('preparation_and_impact', 'impact_only'):
        raise ValueError('orientation.reward_mode must be preparation_and_impact or impact_only')
    if result.face_mode not in ('unsigned', 'lateral'):
        raise ValueError('orientation.face_mode must be unsigned or lateral')
    if result.face_mode == 'lateral' and result.gate_mode != 'player_reach':
        raise ValueError('Lateral face selection requires player_reach')
    for name, value in vars(result).items():
        if name in ('gate_mode', 'score_mode', 'face_mode', 'reward_mode', 'contact_gate_enabled',
                    'impact_score_mode'):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('orientation.' + name + ' must be finite and numeric')
        if name == 'wrong_face_scale':
            if not -1 <= value <= 1:
                raise ValueError('orientation.wrong_face_scale must be in [-1,1]')
            continue
        if name == 'impact_clean_contact_blend':
            if not 0 <= value <= 1:
                raise ValueError('orientation.impact_clean_contact_blend must be in [0,1]')
            continue
        if value < 0 and name in ('angle_tolerance_deg', 'full_credit_before_s', 'full_credit_after_s'):
            raise ValueError('orientation.' + name + ' must be nonnegative')
        if value <= 0 and name not in ('angle_tolerance_deg', 'full_credit_before_s',
                                      'full_credit_after_s', 'forward_min_m'):
            raise ValueError('orientation.' + name + ' must be positive')
    if not 0 <= result.angle_tolerance_deg < 90:
        raise ValueError('orientation angle tolerance must be in [0,90)')
    if 'positive' in score_modes and result.angle_tolerance_deg + result.angle_falloff_deg > 90:
        raise ValueError('orientation tolerance + falloff must be <= 90 degrees')
    if 'signed' in score_modes and not result.angle_tolerance_deg < result.angle_zero_deg < result.angle_penalty_full_deg <= 90:
        raise ValueError('orientation requires tolerance < zero angle < full penalty angle <= 90')
    if not (result.full_credit_before_s < result.preparation_s and
            result.full_credit_after_s < result.late_tolerance_s):
        raise ValueError('orientation full-credit margins must be smaller than preparation/late margins')
    if result.forward_min_m >= result.forward_max_m or result.min_height_m >= result.max_height_m:
        raise ValueError('orientation reachability bounds must be increasing')
    if result.edge_exclusion_deg + result.edge_transition_deg >= 90:
        raise ValueError('Orientation edge exclusion plus transition must be less than 90 degrees')
    return result


def smoothstep(value):
    value = value.clamp(0, 1)
    return value.square() * (3 - 2 * value)


class RacketOrientationReward:
    """One weight, half its absolute budget for preparation and half for impact.

    player_reach selects and locks a reachable interval of the incoming preview;
    smooth time ramps surround a plateau spanning that interval. Reachability
    uses the player, never the racket head. The original triangular time/racket
    distance gate and positive score remain defaults for archived YAMLs.
    Integrate against the time window's area, with a .5 absolute preparation cap.
    First accepted impact contributes in [-.5,.5] in signed mode. Misses receive
    preparation feedback too, independently of clean contact, by default.
    reward_mode=impact_only disables preparation payments and their reward totals;
    impact keeps its original half-budget, with no rescaling. Preparation geometry
    and face diagnostics remain available in either mode.

    Opt-in lateral face selection freezes the court-relative stroke at the
    opportunity lock. On the wrong face, wrong_face_scale multiplies the
    nonnegative plane score: -1 penalizes, 0 withholds credit, +1 restores
    positive credit. Unknown/centerline strokes keep the unsigned score.
    """
    def __init__(self, count, device, settings, geometry, ball_radius, dt):
        self.settings = resolve_orientation(settings)
        self.center = torch.tensor(geometry.center, device=device, dtype=torch.float32)
        self.normal = torch.tensor(geometry.normal, device=device, dtype=torch.float32)
        self.ball_radius, self.dt = ball_radius, dt
        self.preparation_paid = torch.zeros(count, device=device)
        self.contact_seen = torch.zeros(count, device=device, dtype=torch.bool)
        self.contact_score = torch.zeros(count, device=device)
        self.contact_eligibility = torch.zeros(count, device=device)
        self.contact_now = torch.zeros(count, device=device, dtype=torch.bool)
        self.eta = torch.zeros(count, device=device)
        self.valid = self.contact_seen.clone()
        self.position = torch.zeros(count, 3, device=device)
        self.target = torch.zeros_like(self.position)
        self.root = torch.zeros_like(self.position)
        self.opportunity_valid = self.valid.clone()
        self.locked = self.valid.clone()
        self.start = torch.zeros(count, device=device)
        self.end = torch.zeros(count, device=device)
        self.now = torch.zeros(count, device=device)
        self.times = torch.arange(100, device=device) * dt
        self.preparation_total = torch.zeros(count, device=device)
        self.impact_total = torch.zeros(count, device=device)
        # Expose each step's terms for independently weighted curriculum components.
        self.preparation_reward = torch.zeros(count, device=device)
        self.impact_reward = torch.zeros(count, device=device)
        self.impact_angle = torch.zeros(count, device=device)
        self.active_steps = torch.zeros(count, device=device)
        self.last_time_gate = torch.zeros(count, device=device)
        self.last_reach_gate = torch.zeros(count, device=device)
        # Current asset convention: +normal is the right-handed backhand face.
        # Court +X is right when facing the opponent (+Y). Centerline +/-10 cm
        # remains unresolved and receives the archived unsigned-plane score.
        self.stroke = torch.zeros(count, device=device, dtype=torch.long)  # 0 unknown, 1 FH, 2 BH
        self.face_sign = torch.zeros(count, device=device)
        self.contact_alignment = torch.zeros(count, device=device)
        self.contact_plane_score = torch.zeros(count, device=device)
        self.preparation_face_steps = torch.zeros(count, device=device)
        self.preparation_wrong_steps = torch.zeros(count, device=device)
        self.contact_lateral_crossed = torch.zeros(count, device=device, dtype=torch.bool)

    def reset(self, ids):
        self.preparation_paid[ids] = self.contact_score[ids] = 0
        self.contact_eligibility[ids] = 0
        self.contact_seen[ids] = self.contact_now[ids] = self.valid[ids] = False
        self.eta[ids] = 0
        self.position[ids] = self.target[ids] = 0
        self.root[ids] = 0
        self.opportunity_valid[ids] = self.locked[ids] = False
        for buffer in (self.start, self.end, self.now, self.preparation_total,
                       self.impact_total, self.preparation_reward, self.impact_reward,
                       self.impact_angle, self.active_steps,
                       self.last_time_gate, self.last_reach_gate, self.stroke, self.face_sign,
                       self.contact_alignment, self.contact_plane_score,
                       self.preparation_face_steps, self.preparation_wrong_steps,
                       self.contact_lateral_crossed):
            buffer[ids] = 0

    def prepare(self, eta, valid, position, target, attempting, contact, *, root=None,
                root_velocity=None, trajectory=None, clock=None, ball_position=None, loaded=None, righthand=True):
        """Cache pre-action prediction; keep the actual post-step pose for scoring."""
        self.eta.copy_(eta)
        self.valid.copy_(valid & attempting & ~contact & ~self.contact_seen)
        if self.settings.gate_mode == 'racket_distance':
            self.position.copy_(position)
            self.opportunity_valid |= self.valid
        self.target.copy_(target)
        if self.settings.gate_mode == 'player_reach':
            if any(value is None for value in (root, root_velocity, trajectory, clock, ball_position, loaded)):
                raise ValueError('Player-reach orientation requires root state and the paired incoming preview')
            self.root.copy_(root)
            was_locked = self.locked.clone()
            self._prepare_opportunity(trajectory, clock, root_velocity, ball_position,
                                      loaded & attempting & ~contact & ~self.contact_seen)
            if self.settings.face_mode == 'lateral':
                select = self.locked & ~was_locked
                lateral = self.position[:, 0] - self.root[:, 0]
                hand = torch.as_tensor(righthand, device=self.root.device, dtype=torch.bool)
                forehand = (lateral > 0) == hand
                stroke = torch.where(forehand, 1, 2)
                stroke = torch.where(lateral.abs() > .10, stroke, 0)
                self.stroke.copy_(torch.where(select, stroke, self.stroke))
                # Mirror the selected physical face for left-handed players.
                sign = torch.where(forehand == hand, -1., 1.)
                sign = torch.where(stroke != 0, sign, 0.)
                self.face_sign.copy_(torch.where(select, sign, self.face_sign))

    def _prepare_opportunity(self, trajectory, clock, root_velocity, ball_position, live):
        """Select the first contiguous reachable interval, then lock before its entry."""
        if trajectory.shape[1:] != (100, 3):
            raise ValueError('Orientation requires a paired 100-frame XYZ preview')
        s = self.settings
        self.now.copy_(clock * self.dt)
        index = clock.clamp(0, 99).long()
        preview_now = trajectory.gather(1, index[:, None, None].expand(-1, 1, 3))[:, 0]
        live = (live & (clock < 100) & torch.isfinite(self.root).all(-1)
                & torch.isfinite(root_velocity).all(-1) & torch.isfinite(ball_position).all(-1)
                & ((preview_now - ball_position).norm(dim=-1) <= s.max_preview_error_m))
        remaining = self.times[None] - self.now[:, None]
        future_root = self.root[:, None, :2] + root_velocity[:, None, :2] * remaining.clamp(0, .25)[..., None]
        offset = trajectory[..., :2] - future_root
        candidates = ((remaining >= 0) & torch.isfinite(trajectory).all(-1)
                      & (trajectory[..., 2] >= s.min_height_m) & (trajectory[..., 2] <= s.max_height_m)
                      & (offset[..., 1] >= s.forward_min_m) & (offset[..., 1] <= s.forward_max_m)
                      & (offset[..., 0].abs() <= s.lateral_reach_m + s.movement_speed_mps * remaining.clamp_min(0)))
        indices = torch.arange(100, device=trajectory.device)[None]
        first = torch.where(candidates, indices, 100).min(dim=1).values
        stop = torch.where((indices > first[:, None]) & ~candidates, indices, 100).min(dim=1).values
        last = (stop - 1).clamp(0, 99)
        first_safe = first.clamp(0, 99)
        update = ~self.locked & live
        self.opportunity_valid.copy_(torch.where(update, first < 100, self.opportunity_valid))
        self.start.copy_(torch.where(update, self.times[first_safe], self.start))
        self.end.copy_(torch.where(update, self.times[last], self.end))
        middle = ((first_safe + last) // 2)[:, None, None].expand(-1, 1, 3)
        selected = trajectory.gather(1, middle)[:, 0]
        # Keep the locked reference point as well as its time window stable.
        self.position.copy_(torch.where((update & (first < 100))[:, None], selected, self.position))
        self.locked |= live & self.opportunity_valid & (self.now >= self.start - s.preparation_s)
        self.valid.copy_(live & self.opportunity_valid)

    def reachability_gate(self):
        s = self.settings
        offset = self.position[:, :2] - self.root[:, :2]
        excess = torch.stack(((offset[:, 0].abs() - s.lateral_reach_m).clamp_min(0),
            (s.forward_min_m - offset[:, 1]).clamp_min(0) + (offset[:, 1] - s.forward_max_m).clamp_min(0),
            (s.min_height_m - self.position[:, 2]).clamp_min(0)
            + (self.position[:, 2] - s.max_height_m).clamp_min(0)), dim=-1).norm(dim=-1)
        return 1 - smoothstep(excess / s.reach_falloff_m)

    def begin_step(self):
        self.contact_score.zero_()
        self.contact_now.zero_()

    def _alignment(self, racket, ball, intercept):
        s = self.settings
        target = self.target.clone()
        target[:, 2] += self.ball_radius
        outgoing = (target - intercept) / s.flight_time_s
        outgoing[:, 2] += .5 * 9.81 * s.flight_time_s
        impulse = outgoing - ball[:, 7:10]
        speed = impulse.norm(dim=-1)
        normal = rotate_vector_xyzw(racket[:, 3:7], self.normal)
        cosine = ((normal * impulse).sum(-1) / speed.clamp_min(1e-8)).clamp(-1, 1)
        finite = (torch.isfinite(racket).all(-1) & torch.isfinite(ball).all(-1)
                  & torch.isfinite(intercept).all(-1) & torch.isfinite(target).all(-1)
                  & (speed > 1e-6) & (outgoing[:, 1] > 0))
        return cosine, finite

    def angle_error(self, racket, ball, intercept):
        # Keep the archived plane-angle diagnostic for comparison across runs.
        cosine, finite = self._alignment(racket, ball, intercept)
        return torch.acos(cosine.abs()) * (180 / math.pi), finite

    def _plane_score(self, angle, mode):
        s = self.settings
        if mode == 'signed':
            positive = 1 - smoothstep((angle - s.angle_tolerance_deg) / (s.angle_zero_deg - s.angle_tolerance_deg))
            negative = smoothstep((angle - s.angle_zero_deg) / (s.angle_penalty_full_deg - s.angle_zero_deg))
            result = positive - negative
        else:
            result = (1 - (angle - s.angle_tolerance_deg).clamp_min(0) / s.angle_falloff_deg).clamp(0, 1)
        return result

    def score(self, racket, ball, intercept, *, mode=None):
        mode = self.settings.score_mode if mode is None else mode
        cosine, finite = self._alignment(racket, ball, intercept)
        if mode == 'signed_alignment':
            # Unclassified strokes receive no signed-face supervision.
            return torch.where(finite, self.face_sign * cosine, torch.zeros_like(cosine))
        result = self._plane_score(torch.acos(cosine.abs()) * (180 / math.pi), mode)
        if self.settings.face_mode == 'lateral':
            wrong = (self.face_sign != 0) & (self.face_sign * cosine < 0)
            # Scale the nonnegative plane score on the wrong face. This keeps
            # score_mode=signed from turning a wrong-face penalty into a bonus.
            result = torch.where(wrong, result.clamp_min(0) * self.settings.wrong_face_scale, result)
        if self.settings.score_mode == 'signed_alignment':
            # Preserve the lack of supervision for unclassified strokes with an impact override.
            finite = finite & (self.face_sign != 0)
        return torch.where(finite, torch.nan_to_num(result), torch.zeros_like(result))

    def record_contact(self, accepted, ball_pre, racket_pre, *, clean_contact=None):
        first = accepted & ~self.contact_seen
        if self.settings.contact_gate_enabled:
            cosine, finite = self._alignment(racket_pre, ball_pre, ball_pre[:, :3])
            # Zero for wrong/unknown faces and within 5 degrees of edge-on by
            # default; smoothly reach full credit another 5 degrees inward.
            angle = torch.acos((self.face_sign * cosine).clamp(-1, 1)) * (180 / math.pi)
            gate = smoothstep((90 - self.settings.edge_exclusion_deg - angle)
                              / self.settings.edge_transition_deg)
            gate = torch.where(finite & (self.face_sign != 0), gate, torch.zeros_like(gate))
            self.contact_eligibility.copy_(torch.where(first, gate, self.contact_eligibility))
        score = self.score(racket_pre, ball_pre, ball_pre[:, :3], mode=self.settings.impact_score_mode)
        blend = self.settings.impact_clean_contact_blend
        if blend:
            if clean_contact is None:
                raise ValueError('Impact orientation blending requires first-hit clean contact scores')
            clean = torch.nan_to_num(clean_contact, nan=0., posinf=0., neginf=0.).clamp(0, 1)
            score = torch.where(score > 0, score * (1 - blend * (1 - clean)), score)
        self.contact_score.copy_(torch.where(first, score, self.contact_score))
        self.contact_now |= first
        self.contact_seen |= first
        angle, finite = self.angle_error(racket_pre, ball_pre, ball_pre[:, :3])
        self.impact_angle.copy_(torch.where(first & finite, angle, self.impact_angle))
        if self.settings.face_mode == 'lateral':
            cosine, _ = self._alignment(racket_pre, ball_pre, ball_pre[:, :3])
            self.contact_alignment.copy_(torch.where(first & finite, self.face_sign * cosine, self.contact_alignment))
            plane_score = self._plane_score(angle, self.settings.score_mode)
            self.contact_plane_score.copy_(torch.where(first & finite, plane_score, self.contact_plane_score))
            crossed = (self.position[:, 0] - self.root[:, 0]) * self.face_sign > .10
            self.contact_lateral_crossed |= first & (self.face_sign != 0) & crossed

    def step(self, racket, ball):
        s = self.settings
        # Use end-of-control-step states for preparation. A contacted step uses
        # the captured incoming/physical pre-impact pose for its impact bonus;
        # never score a rebounding ball as an incoming trajectory.
        if s.gate_mode == 'player_reach':
            now = self.now + self.dt
            time_gate = (smoothstep((now - self.start + s.preparation_s)
                                   / (s.preparation_s - s.full_credit_before_s))
                         * (1 - smoothstep((now - self.end - s.full_credit_after_s)
                                           / (s.late_tolerance_s - s.full_credit_after_s))))
            distance_gate = self.reachability_gate()
            area = ((self.end - self.start).clamp_min(0)
                    + .5 * (s.preparation_s + s.late_tolerance_s
                            + s.full_credit_before_s + s.full_credit_after_s))
        else:
            eta = self.eta - self.dt
            time_gate = torch.where(eta >= 0, 1 - eta / s.preparation_s,
                                    1 + eta / s.late_tolerance_s).clamp(0, 1)
            center = racket[:, :3] + rotate_vector_xyzw(racket[:, 3:7], self.center)
            distance_gate = (1 - (center - self.position).norm(dim=-1) / s.max_distance_m).clamp(0, 1)
            area = .5 * (s.preparation_s + s.late_tolerance_s)
        self.last_time_gate.copy_(torch.nan_to_num(time_gate))
        self.last_reach_gate.copy_(torch.nan_to_num(distance_gate))
        preparation = (.5 * self.score(racket, ball, self.position) * time_gate * distance_gate
                       * (self.dt / area))
        preparation = torch.where(self.valid & ~self.contact_seen, preparation, 0.)
        preparation = torch.nan_to_num(preparation, nan=0., posinf=0., neginf=0.)
        preparation = preparation.sign() * torch.minimum(preparation.abs(), (.5 - self.preparation_paid).clamp_min(0))
        if s.reward_mode == 'impact_only':
            preparation = torch.zeros_like(preparation)
        # Spend an absolute budget: alternating signs cannot replenish it.
        self.preparation_paid += preparation.abs()
        self.preparation_total += preparation
        if s.face_mode == 'lateral':
            cosine, finite = self._alignment(racket, ball, self.position)
            active = (self.valid & ~self.contact_seen & finite & (self.face_sign != 0)
                      & (time_gate > 0) & (distance_gate > 0))
            self.preparation_face_steps += active.float()
            self.preparation_wrong_steps += (active & (self.face_sign * cosine < 0)).float()
        self.active_steps += (self.valid & ~self.contact_seen & (time_gate > 0) & (distance_gate > 0)).float()
        impact = .5 * self.contact_score * self.contact_now
        self.impact_total += impact
        self.preparation_reward.copy_(preparation)
        self.impact_reward.copy_(impact)
        # Consuming the event here also makes repeated reward reads harmless.
        self.contact_now.zero_()
        return preparation + impact

    def stats(self, completed):
        contacts = completed & self.contact_seen
        result = {'return_orientation_preparation_sum': self.preparation_total[completed].sum(),
                'return_orientation_impact_sum': self.impact_total[completed].sum(),
                'return_orientation_contact_score_sum': (2 * self.impact_total[contacts]).sum(),
                'return_orientation_contact_angle_sum': self.impact_angle[contacts].sum(),
                'return_orientation_contacts': contacts.sum(),
                'return_orientation_active_steps': self.active_steps[completed].sum(),
                'return_orientation_opportunities': (completed & self.opportunity_valid).sum()}
        if self.settings.face_mode == 'lateral':
            classified = contacts & (self.face_sign != 0)
            result.update({
                'orientation_face_shots': completed.sum(),
                'orientation_face_classified_shots': (completed & (self.stroke != 0)).sum(),
                'orientation_face_contacts': classified.sum(),
                'orientation_face_wrong_contacts': (classified & (self.contact_alignment < 0)).sum(),
                'orientation_face_alignment_sum': self.contact_alignment[classified].sum(),
                'orientation_face_plane_score_sum': self.contact_plane_score[classified].sum(),
                'orientation_face_score_sum': (2 * self.impact_total[classified]).sum(),
                'orientation_face_crossed_contacts': (classified & self.contact_lateral_crossed).sum(),
                'orientation_face_active_steps': self.preparation_face_steps[completed].sum(),
                'orientation_face_wrong_steps': self.preparation_wrong_steps[completed].sum(),
            })
            for name, stroke in (('forehand', 1), ('backhand', 2)):
                mask = classified & (self.stroke == stroke)
                result['orientation_face_' + name + '_contacts'] = mask.sum()
                result['orientation_face_' + name + '_wrong_contacts'] = (mask & (self.contact_alignment < 0)).sum()
        return result
