"""Jump preservation, sparse support, mesh feasibility, and anatomical regions."""

import unittest

import numpy as np

from uhc.utils.ground_drift import fit_vertical_drift, foot_vertex_indices
from uhc.utils.convert_amass_isaac_correct_ground import limit_ik_mesh_penetration


class GroundDriftTests(unittest.TestCase):
    def fixture(self, n=120, fps=30.):
        t = np.arange(n)/fps
        bias = .15 + .08*t
        h = np.repeat(bias[:, None], 2, axis=1)
        p = np.full((n, 4), .99)
        j = np.zeros((n, 4, 3))
        j[:, :, 2] = bias[:, None] + .06
        return t, bias, h, p, j

    def fit(self, h, p, j, fps=30., minimum=None, pelvis_height=None):
        return fit_vertical_drift(h, p, j, h.min(axis=1) if minimum is None else minimum, fps,
                                  pelvis_height=pelvis_height)

    def test_jump_and_crouch_survive_increasing_drift(self):
        t, bias, h, p, j = self.fixture()
        jump = (t >= 1.) & (t <= 2.)
        clearance = np.zeros(len(t))
        clearance[jump] = .4*np.sin(np.pi*(t[jump]-1.))
        h += clearance[:, None]
        p[jump] = .05
        drift, d = self.fit(h, p, j)
        np.testing.assert_allclose(drift, bias-.002, atol=2e-4)
        np.testing.assert_allclose(h[:, 0]-drift, clearance+.002, atol=2e-4)
        crouch = -.25*np.exp(-((t-3.)/.2)**2)
        root = 1. + bias + clearance + crouch
        np.testing.assert_allclose(root-drift, 1.+clearance+crouch+.002, atol=2e-4)
        self.assertFalse(d['support_mask'][jump].any())
        np.testing.assert_allclose(np.diff(drift[jump], n=2), 0, atol=1e-12)

    def test_bent_drift_follows_contacts_at_multiple_frame_rates(self):
        for fps in (30., 60.):
            t, _, h, p, j = self.fixture(n=int(4*fps), fps=fps)
            bias = .1+.04*t+.012*t*t
            h[:] = bias[:, None]
            drift, _ = self.fit(h, p, j, fps=fps)
            self.assertLess(np.max(np.abs((h[:, 0]-drift)-.002)), .004)

    def test_single_support_does_not_pull_swing_foot_down(self):
        _, bias, h, p, j = self.fixture()
        h[:, 1] += .25
        p[:, 2:] = .05
        drift, d = self.fit(h, p, j)
        np.testing.assert_allclose(h[:, 1]-drift, .252, atol=2e-4)
        self.assertFalse(d['support_mask'][:, 1].any())

    def test_airborne_clip_boundaries_hold_nearest_supported_offset(self):
        t, _, h, p, j = self.fixture()
        p[:20] = .05
        p[90:] = .05
        h[:20] += .3
        h[90:] += .4
        drift, d = self.fit(h, p, j)
        np.testing.assert_allclose(drift[:20], drift[20])
        np.testing.assert_allclose(drift[90:], drift[89])
        self.assertEqual(d['summary']['unsupported_prefix_frames'], 20)
        self.assertEqual(d['summary']['unsupported_suffix_frames'], 30)
        self.assertGreater((h[:20, 0]-drift[:20]).min(), .24)

    def test_no_support_evidence_does_not_invent_ground(self):
        t, _, h, p, j = self.fixture()
        p[:] = .1
        j[:, :, 0] = (2*t)[:, None]
        with self.assertRaisesRegex(ValueError, 'No credible foot-support'):
            self.fit(h, p, j)

    def test_low_stationarity_recovers_ground_without_locking_the_feet(self):
        t, bias, h, p, j = self.fixture()
        p[:] = .01
        # Slow sliding/pivoting support need not be a stationary joint.
        j[:, :, 0] = (.5*t)[:, None]
        drift, d = self.fit(h, p, j, pelvis_height=1+bias)
        np.testing.assert_allclose(h[:, 0]-drift, .002, atol=2e-4)
        self.assertTrue(d['support_mask'].all())
        self.assertFalse(d['stationary_support_mask'].any())
        self.assertEqual(d['summary']['geometry_recovered_support_frames'], len(t))

    def test_ballistic_jump_survives_low_scores_and_slow_horizontal_feet(self):
        for fps in (30., 60.):
            t, bias, h, p, j = self.fixture(n=int(4*fps), fps=fps)
            # No confident GVHMR contacts anywhere, including takeoff/landing.
            p[:] = .01
            flight = (t > 1) & (t < 1.6)
            lift = np.zeros(len(t))
            lift[flight] = 4.9*(t[flight]-1)*(1.6-t[flight])
            h += lift[:, None]
            j[:, :, 2] += lift[:, None]
            drift, d = self.fit(h, p, j, fps=fps, pelvis_height=1+bias+lift)
            peak = lift.argmax()
            self.assertTrue(d['flight_mask'][peak])
            self.assertGreater(h[peak, 0]-drift[peak], .40)
            # Most physical flight clearance, including its apex, is retained.
            self.assertLess(np.max(np.abs(drift-bias+.002)), .04)
            self.assertLess((h[~flight, 0]-drift[~flight]).max(), .015)

    def test_swing_foot_and_pelvis_bob_do_not_create_bilateral_flight(self):
        t, bias, h, p, j = self.fixture()
        p[:] = .01
        lift = .2*np.exp(-((t-2)/.2)**2)
        h[:, 1] += lift
        drift, d = self.fit(h, p, j, pelvis_height=1+bias+lift)
        self.assertFalse(d['flight_mask'].any())
        np.testing.assert_allclose(h[:, 0]-drift, .002, atol=2e-4)

    def test_jump_survives_when_previously_raised_swing_foot_descends(self):
        t, bias, h, p, j = self.fixture()
        p[:] = .01
        flight = (t > 1) & (t < 1.3)
        lift = np.zeros(len(t))
        lift[flight] = 4.9*(t[flight]-1)*(1.3-t[flight])
        h += lift[:, None]
        # The right foot is raised at both endpoints but descends relative to
        # those endpoints while the whole body is airborne.
        swing = np.full(len(t), .25)
        swing[flight] -= .23*np.sin(np.pi*(t[flight]-1)/.3)
        h[:, 1] += swing
        drift, d = self.fit(h, p, j, pelvis_height=1+bias+lift)
        peak = lift.argmax()
        self.assertTrue(d['flight_mask'][peak])
        self.assertGreater(h[peak].min()-drift[peak], .07)

    def test_pelvis_bob_without_sole_lift_is_not_flight(self):
        t, bias, h, p, j = self.fixture()
        p[:] = .01
        root = 1+bias+.2*np.sin(2*np.pi*t)
        drift, d = self.fit(h, p, j, pelvis_height=root)
        self.assertFalse(d['flight_mask'].any())
        np.testing.assert_allclose(h[:, 0]-drift, .002, atol=2e-4)

    def test_steadily_growing_drift_does_not_make_airborne_clip_ends(self):
        for drift_speed in (.08, .5):
            t, _, h, p, j = self.fixture()
            bias = .15+drift_speed*t
            h[:] = bias[:, None]
            p[:20] = .01
            p[90:] = .01
            drift, d = self.fit(h, p, j, pelvis_height=1+bias)
            self.assertFalse(d['flight_mask'].any())
            np.testing.assert_allclose(h[:, 0]-drift, .002, atol=2e-4)

    def test_support_clearance_bound_prevents_hovering_on_changing_bias(self):
        t, _, h, p, j = self.fixture()
        p[:] = .01
        bias = .3+.10*np.sin(2*np.pi*t)+.1*t
        h[:] = bias[:, None]
        drift, d = self.fit(h, p, j, pelvis_height=1+.1*t)
        self.assertFalse(d['flight_mask'].any())
        self.assertGreaterEqual((h[:, 0]-drift).min(), .002-1e-7)
        self.assertLessEqual((h[:, 0]-drift).max(), .014+1e-7)

    def test_short_and_fast_stationarity_predictions_are_rejected(self):
        t, _, h, p, j = self.fixture()
        p[:] = .1
        p[5:7] = .99  # Too short to establish support.
        p[20:50] = .99
        j[:, :, 0] = (2.*t)[:, None]
        with self.assertRaisesRegex(ValueError, 'No credible foot-support'):
            self.fit(h, p, j)

    def test_floor_constraint_checks_unsupported_frames_without_fitting_them(self):
        t, _, h, p, j = self.fixture()
        p[40:80] = .05
        j[:, :, 0] = (2*np.clip(t-t[40], 0., t[79]-t[40]))[:, None]
        # A bad pose between supports would penetrate under an unconstrained fit.
        minimum = h.min(axis=1).copy()
        minimum[60] -= .12
        drift, d = self.fit(h, p, j, minimum=minimum)
        self.assertGreaterEqual((minimum-drift).min(), .002-1e-7)
        self.assertTrue(d['floor_constraint_active'][60])
        np.testing.assert_allclose(np.diff(d['baseline_drift_m'][40:80], n=2), 0, atol=1e-12)
        self.assertGreater(d['safety_lift_m'][60], .1)
        # The low unsupported pose must not move either contact endpoint.
        np.testing.assert_allclose(h[[39, 80], 0]-drift[[39, 80]], .002, atol=2e-4)

    def test_surface_regions_follow_skinning_instead_of_vertex_number(self):
        weights = np.zeros((20, 24))
        weights[[2, 15], 7] = .8
        weights[[3, 11], 11] = .9
        left, right = foot_vertex_indices(weights)
        np.testing.assert_array_equal(left, [2, 15])
        np.testing.assert_array_equal(right, [3, 11])
        with self.assertRaisesRegex(ValueError, 'no foot vertices'):
            foot_vertex_indices(np.zeros((20, 24)))

    def test_mesh_guard_reduces_edits_and_preserves_feasible_reference(self):
        reference = np.zeros((3, 72))
        candidate = reference.copy()
        candidate[:, 3] = [.1, .5, 1.]
        def minimum_height(pose, frames):
            return .01-.1*pose[:, 3]
        output, limited = limit_ik_mesh_penetration(candidate, reference, minimum_height)
        self.assertTrue(limited.all())
        self.assertTrue((minimum_height(output, np.arange(3)) >= .002-1e-5).all())
        np.testing.assert_array_equal(output[:, :3], reference[:, :3])


if __name__ == '__main__':
    unittest.main()
