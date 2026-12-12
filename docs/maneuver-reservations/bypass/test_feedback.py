"""Body-frame, gain and stop conventions for the paired wheel controllers."""
import math
import unittest

from tracking import Plant


class WheelFeedbackTests(unittest.TestCase):
    def test_controller_switch_preserves_reference_twist(self):
        start = (0.25, -0.5, math.pi - 0.03)
        end = (0.24, -0.5, -math.pi + 0.02)
        vehicle = Plant(*start, 0.0, 0.0)
        for law in ("kanayama", "samson"):
            v, w = vehicle.follow(start, end, 0.01, 0.1, feedback=law)
            self.assertAlmostEqual(v, 0.1)
            self.assertAlmostEqual(w, 0.5)

    def test_identical_straight_reference_lateral_correction(self):
        # A robot pointing north must turn left to reach a reference to its west.
        vehicle = Plant(0.1, 0.0, math.pi/2, 0.0, 0.0)
        start = (0.0, 0.0, math.pi/2)
        end = (0.0, 0.02, math.pi/2)
        for law in ("kanayama", "samson"):
            v, w = vehicle.follow(start, end, 0.02, 0.1, feedback=law)
            self.assertAlmostEqual(v, 0.2)
            self.assertAlmostEqual(w, 0.8)

    def test_finite_heading_error_distinguishes_the_laws(self):
        vehicle = Plant(0.0, 0.0, 0.0, 0.0, 0.0)
        start = (0.04, 0.05, math.pi/2)
        end = (0.04, 0.07, math.pi/2)
        default = vehicle.follow(start, end, 0.02, 0.1)
        self.assertEqual(default, vehicle.follow(start, end, 0.02, 0.1, feedback="kanayama"))
        self.assertAlmostEqual(default[0], 0.12)
        self.assertAlmostEqual(default[1], 2.4)
        v, w = vehicle.follow(start, end, 0.02, 0.1, feedback="samson")
        self.assertEqual(v, default[0])
        self.assertAlmostEqual(w, math.pi + 0.8/math.pi)

    def test_samson_continuous_unsaturated_lyapunov_identity(self):
        # Check the instantaneous error dynamics of the moving kinematic law.
        # This identity makes no assertion about discretization or saturation.
        vehicle = Plant(0.0, 0.0, 0.0, 0.0, 0.0)
        for speed in (0.02, 0.15, 0.3):
            for heading in (-1.1, -1e-12, 0.0, 0.8):
                dt, wr = 0.02, 0.35
                ex, ey = -0.03, 0.12
                start = (ex, ey, heading)
                end = (ex, ey, heading + wr*dt)
                v, w = vehicle.follow(start, end, speed*dt, dt, feedback="samson")
                dx = w*ey - v + speed*math.cos(heading)
                dy = -w*ex + speed*math.sin(heading)
                derivative = 40*(ex*dx + ey*dy) + heading*(wr-w)
                self.assertAlmostEqual(derivative, -120*ex**2 - 10*speed*heading**2)

    def test_stationary_reference_overrides_pose_correction(self):
        vehicle = Plant(0.5, 0.3, -1.0, 0.05, 0.07)
        reference = (0.0, 0.0, 0.2)
        for law in ("kanayama", "samson"):
            self.assertEqual(vehicle.follow(reference, reference, 0.0, 0.01, feedback=law),
                             (0.0, 0.0))

    def test_unknown_feedback_rejected_even_at_a_stop(self):
        vehicle = Plant(0.0, 0.0, 0.0, 0.0, 0.0)
        reference = (0.0, 0.0, 0.0)
        with self.assertRaisesRegex(ValueError, "feedback law"):
            vehicle.follow(reference, reference, 0.0, 0.01, feedback="misspelled")


if __name__ == "__main__":
    unittest.main()
