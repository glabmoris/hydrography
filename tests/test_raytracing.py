"""Georeferencing.raytrace() and its helpers, ported from Raytracing.hpp in MBES-lib (https://github.com/CIDCO-dev/MBES-lib).

The first test classes port MBES-lib's test/RaytracingTest.hpp: its expected values, and its comparison with the ray
tracing from before the refactoring (old_raytrace below). tests/data/svp/SVP-0.svp and SVP-0_1.svp are its
test/data/rayTracingTestData profiles (MIT License, (c) CIDCO). The last test classes are independent of MBES-lib:
a numerical integration of the ray equations, and consistency with the straight ray of Georeferencing.compute_ecef().

MBES-lib angles are in degrees, its along-track angle first; here they are radians, Ping(..., tilt_angle, beam_angle).

Run from the repository root: python -m pytest tests/test_raytracing.py
"""

import math
import os
import unittest

import numpy as np

from hydrography.Attitude import Attitude
from hydrography.Georeferencing import Georeferencing
from hydrography.Ping import Ping
from hydrography.Position import Position
from hydrography.SoundVelocityProfile import SoundVelocityProfile, SoundVelocityProfileSection

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "svp")
IDENTITY = np.identity(3)
EPS = 1e-9


def rotation(roll, pitch, heading):
	"""Rz(heading) Ry(pitch) Rx(roll), radians: CoordinateTransform::getDCM and Boresight::buildMatrix in MBES-lib."""
	cr, sr = math.cos(roll), math.sin(roll)
	cp, sp = math.cos(pitch), math.sin(pitch)
	ch, sh = math.cos(heading), math.sin(heading)
	return (np.array([[ch, -sh, 0.0], [sh, ch, 0.0], [0.0, 0.0, 1.0]])
	        @ np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
	        @ np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]]))

def profile(*samples):
	"""Sound velocity profile from (depth, sound speed) samples."""
	svp = SoundVelocityProfileSection(None, 0.0, 0.0)
	for depth, speed in samples:
		svp.add(depth, speed)
	return svp

def profile_file(name):
	svps = SoundVelocityProfile()
	svps.read(os.path.join(DATA, name))
	return svps.get_sections()[0]

def samples(svp):
	values = svp.get_values()
	return values["depth"].to_numpy(dtype=float), values["sound_speed"].to_numpy(dtype=float)

def ping(surface_sound_speed, one_way_travel_time, beam_angle_deg, tilt_angle_deg=0.0, transducer_depth=0.0):
	return Ping(0, 0, 0, 0, surface_sound_speed, 2.0 * one_way_travel_time, math.radians(tilt_angle_deg),
	            math.radians(beam_angle_deg), transducer_depth)

def launch_vector(d, boresight=IDENTITY, imu_2_ned=IDENTITY):
	"""Beam direction in the navigation frame."""
	sx, sy = math.sin(d.tilt_angle), math.sin(d.beam_angle)
	return imu_2_ned @ boresight @ np.array([sx, sy, math.sqrt(1.0 - sx * sx - sy * sy)])

def old_raytrace(d, svp, boresight=IDENTITY, imu_2_ned=IDENTITY):
	"""oldRayTrace in MBES-lib's RaytracingTest.hpp: the ray tracing before its refactoring, from the first svp sample
	and its sound speed (no transducer depth, no surface sound speed)."""
	depths, speeds = samples(svp)
	launch = launch_vector(d, boresight, imu_2_ned)
	v_norm = math.hypot(launch[0], launch[1])
	sin_az = launch[0] / v_norm if v_norm > 0 else 0.0
	cos_az = launch[1] / v_norm if v_norm > 0 else 0.0
	beta0 = math.asin(launch[2])

	gradient = [(speeds[k + 1] - speeds[k]) / (depths[k + 1] - depths[k]) for k in range(len(depths) - 1)]
	epsilon = math.cos(beta0) / speeds[0]
	one_way_travel_time = d.two_way_travel_time / 2.0
	n = 0
	sin_bn = sin_bnm1 = cos_bn = cos_bnm1 = 0.0
	dt = dtt = dz = dr = 0.0
	xff = zff = 0.0
	while dt + dtt <= one_way_travel_time and n < len(depths) - 1:
		sin_bnm1 = math.sqrt(1 - (epsilon * speeds[n]) ** 2)
		sin_bn = math.sqrt(1 - (epsilon * speeds[n + 1]) ** 2)
		cos_bnm1 = epsilon * speeds[n]
		cos_bn = epsilon * speeds[n + 1]
		if abs(gradient[n]) < 0.000001:
			dz = depths[n + 1] - depths[n]
			dtt = dz / (speeds[n] * sin_bn)
			dr = cos_bn * dtt * speeds[n]
		else:
			radius_of_curvature = 1.0 / (epsilon * gradient[n])
			dtt = abs((1.0 / abs(gradient[n])) * math.log((speeds[n + 1] / speeds[n]) * ((1.0 + sin_bnm1) / (1.0 + sin_bn))))
			dz = radius_of_curvature * (cos_bn - cos_bnm1)
			dr = radius_of_curvature * (sin_bnm1 - sin_bn)
		if dt + dtt <= one_way_travel_time:
			n += 1
			xff += dr
			zff += dz
			dt += dtt
	dtf = one_way_travel_time - dt
	xf = xff + speeds[n] * dtf * cos_bn
	zf = zff + speeds[n] * dtf * sin_bn
	return np.array([xf * sin_az, xf * cos_az, zf])


# ---------------------------------------------------------------------------------------------------------------------
# Ported from MBES-lib test/RaytracingTest.hpp
# ---------------------------------------------------------------------------------------------------------------------
class RaytracingLayerTest(unittest.TestCase):
	"""The per layer computations."""

	def test_gradient(self):
		self.assertAlmostEqual(Georeferencing.sound_speed_gradient(0.0, 1450.0, 50.0, 1500.0), 1.0, delta=EPS)

	def test_gradient_of_samples_at_same_depth(self):
		with self.assertRaises(ValueError):
			Georeferencing.sound_speed_gradient(5.0, 1450.0, 5.0, 1500.0)

	def test_last_layer_constant_speed(self):
		c = 1000.0
		snell_constant = math.cos(math.radians(45.0)) / c
		delta_z, delta_r = Georeferencing.last_layer_propagation(0.01, c, snell_constant)
		self.assertAlmostEqual(delta_z, 10 * math.sqrt(2) / 2, delta=EPS)
		self.assertAlmostEqual(delta_r, 10 * math.sqrt(2) / 2, delta=EPS)

	def test_constant_speed_layer(self):
		(z0, z1, c) = (5.0, 10.0, 1500.0)
		snell_constant = math.cos(math.radians(45.0)) / c
		delta_z, delta_r, delta_travel_time = Georeferencing.constant_celerity_ray_tracing(z0, z1, c, snell_constant)
		self.assertAlmostEqual(delta_z, z1 - z0, delta=EPS)
		self.assertAlmostEqual(delta_r, z1 - z0, delta=EPS)		# because the angle is 45 degrees
		self.assertAlmostEqual(delta_travel_time, math.hypot(delta_z, delta_r) / c, delta=EPS)

	def test_constant_gradient_layer(self):
		# The ray is an arc: the centre of its circle, a vertex of the rhombus built on the chord, is at the radius
		(z0, c0, z1, c1) = (0.0, 1450.0, 1.0, 1500.0)
		gradient = Georeferencing.sound_speed_gradient(z0, c0, z1, c1)
		snell_constant = math.cos(math.radians(45.0)) / c0
		radius_of_curvature = 1.0 / (snell_constant * gradient)
		delta_z, delta_r, delta_travel_time = Georeferencing.constant_gradient_ray_tracing(c0, c1, gradient, snell_constant)

		half_diagonal = np.array([delta_r / 2, delta_z / 2])
		a = np.linalg.norm(half_diagonal)
		b = math.sqrt(radius_of_curvature ** 2 - a ** 2)
		unit = half_diagonal / a
		centre = half_diagonal + b * np.array([-unit[1], unit[0]])
		self.assertAlmostEqual(delta_z, z1 - z0, delta=EPS)
		self.assertAlmostEqual(np.linalg.norm(centre), radius_of_curvature, delta=EPS)

	def test_launch_vector_parameters(self):
		sin_az, cos_az, beta0 = Georeferencing.launch_vector_parameters(ping(1475.0, 0.02, 45.0, transducer_depth=4.0), IDENTITY, IDENTITY)
		self.assertAlmostEqual(math.degrees(beta0), 45.0, delta=EPS)	# no boresight; roll, pitch, heading 0
		self.assertAlmostEqual(sin_az, 0.0, delta=EPS)
		self.assertAlmostEqual(cos_az, 1.0, delta=EPS)


class RaytraceTest(unittest.TestCase):
	"""Georeferencing.raytrace(), cases of MBES-lib's RaytracingTest.hpp."""

	# Two samples, 5 m and 7 m deep, for the transducer depth cases
	SVP = ((5.0, 1500.0), (7.0, 1550.0))

	def assertRay(self, actual, expected, tolerance=EPS):
		np.testing.assert_allclose(actual, expected, rtol=0.0, atol=tolerance, err_msg="north, east, down")

	def test_straight_down_constant_speed(self):
		# One way travel time 1 s at 1500 m/s; the svp ends before the bottom
		ray = Georeferencing.raytrace(ping(1500.0, 1.0, 0.0), profile((0.0, 1500.0), (10.0, 1500.0)), IDENTITY, IDENTITY)
		self.assertRay(ray, [0.0, 0.0, 1500.0])

	def test_reference_ray(self):
		# "Ray tracing test compare with Eliott's data cleaning raytracing": to 2 cm, as in MBES-lib
		d = Ping(0, 0, 0, 0, 1446.4250488, 0.0091418369 * 2, 0.0, 0.7031931281)
		boresight = rotation(math.radians(0.62), 0.0, 0.0)
		imu_2_ned = rotation(0.0273983876, 0.0243184966, 0.1056083942)	# roll at receive, pitch and heading at transmit
		ray = Georeferencing.raytrace(d, profile_file("SVP-0.svp"), boresight, imu_2_ned)
		self.assertRay(ray, [-0.6131269227, 8.2028276296, 10.4345279516], tolerance=2e-2)

	def test_same_as_before_refactoring(self):
		# Transducer at the first svp sample, with its sound speed: the ray tracing from before the refactoring
		svp = profile_file("SVP-0.svp")
		depths, speeds = samples(svp)
		d = ping(speeds[0], 0.004, 45.0, transducer_depth=depths[0])
		self.assertRay(Georeferencing.raytrace(d, svp, IDENTITY, IDENTITY), old_raytrace(d, svp))

	def test_same_as_before_refactoring_with_transducer_depth(self):
		# SVP-0_1.svp is SVP-0.svp from 4.35 m down: from a transducer at 4.35 m, ray tracing through SVP-0.svp is the
		# old ray tracing through SVP-0_1.svp
		shallow = profile_file("SVP-0_1.svp")
		depths, speeds = samples(shallow)
		d = ping(speeds[0], 0.004, 45.0, transducer_depth=depths[0])
		self.assertRay(Georeferencing.raytrace(d, profile_file("SVP-0.svp"), IDENTITY, IDENTITY), old_raytrace(d, shallow))

	def test_transducer_above_svp(self):
		# Transducer at 4 m: layers from the transducer (surface sound speed) to 5 m, 5 m to 7 m, then below 7 m
		one_way_travel_time = 0.02
		d = ping(1475.0, one_way_travel_time, 45.0, transducer_depth=4.0)
		snell_constant = math.cos(math.radians(45.0)) / 1475.0
		dz1, dr1, dt1 = Georeferencing.constant_gradient_ray_tracing(1475.0, 1500.0, Georeferencing.sound_speed_gradient(4.0, 1475.0, 5.0, 1500.0), snell_constant)
		dz2, dr2, dt2 = Georeferencing.constant_gradient_ray_tracing(1500.0, 1550.0, Georeferencing.sound_speed_gradient(5.0, 1500.0, 7.0, 1550.0), snell_constant)
		dt3 = one_way_travel_time - dt1 - dt2
		dr3 = 1550.0 * dt3 * (1550.0 * snell_constant)
		dz3 = 1550.0 * dt3 * math.sqrt(1 - (1550.0 * snell_constant) ** 2)
		self.assertRay(Georeferencing.raytrace(d, profile(*self.SVP), IDENTITY, IDENTITY), [0.0, dr1 + dr2 + dr3, dz1 + dz2 + dz3])

	def test_transducer_within_svp(self):
		# Transducer at 6 m: from the transducer to 7 m, then below 7 m
		one_way_travel_time = 0.02
		d = ping(1525.0, one_way_travel_time, 45.0, transducer_depth=6.0)
		snell_constant = math.cos(math.radians(45.0)) / 1525.0
		dz1, dr1, dt1 = Georeferencing.constant_gradient_ray_tracing(1525.0, 1550.0, Georeferencing.sound_speed_gradient(6.0, 1525.0, 7.0, 1550.0), snell_constant)
		dt2 = one_way_travel_time - dt1
		dr2 = 1550.0 * dt2 * (1550.0 * snell_constant)
		dz2 = 1550.0 * dt2 * math.sqrt(1 - (1550.0 * snell_constant) ** 2)
		self.assertRay(Georeferencing.raytrace(d, profile(*self.SVP), IDENTITY, IDENTITY), [0.0, dr1 + dr2, dz1 + dz2])

	def test_transducer_at_last_svp_sample(self):
		# Transducer at 7 m, the deepest sample: a straight ray at the surface sound speed
		d = ping(1525.0, 0.02, 25.0, transducer_depth=7.0)
		(_, _, beta0) = Georeferencing.launch_vector_parameters(d, IDENTITY, IDENTITY)
		delta_z, delta_r = Georeferencing.last_layer_propagation(0.02, 1525.0, math.cos(beta0) / 1525.0)
		self.assertRay(Georeferencing.raytrace(d, profile(*self.SVP), IDENTITY, IDENTITY), [0.0, delta_r, delta_z])

	def test_transducer_below_svp(self):
		# Transducer at 8 m: a straight ray at the surface sound speed
		d = ping(1575.0, 0.02, 45.0, transducer_depth=8.0)
		distance = 1575.0 * 0.02
		self.assertRay(Georeferencing.raytrace(d, profile(*self.SVP), IDENTITY, IDENTITY),
		               [0.0, distance * math.cos(math.radians(45.0)), distance * math.sin(math.radians(45.0))])


# ---------------------------------------------------------------------------------------------------------------------
# Independent of MBES-lib
# ---------------------------------------------------------------------------------------------------------------------
def integrate_ray(depths, speeds, transducer_depth, surface_sound_speed, beta0, one_way_travel_time, steps=4000):
	"""Horizontal and vertical distances (m) the ray travels in one_way_travel_time: Runge-Kutta integration of
	dr/dt = c cos(beta), dz/dt = c sin(beta), with Snell's law cos(beta) = c cos(beta0) / surface_sound_speed. The
	sound speed is linear from the transducer to the first sample below it, then between samples, and constant below
	the deepest one."""
	below = [(z, c) for z, c in zip(depths, speeds) if z > transducer_depth]
	profile_depths = [transducer_depth] + [z for z, _ in below]
	profile_speeds = [surface_sound_speed] + [c for _, c in below]
	snell_constant = math.cos(beta0) / surface_sound_speed

	def derivatives(z):
		c = float(np.interp(z, profile_depths, profile_speeds))
		cos_beta = snell_constant * c
		return c * cos_beta, c * math.sqrt(1.0 - cos_beta * cos_beta)

	r, z = 0.0, transducer_depth
	dt = one_way_travel_time / steps
	for _ in range(steps):
		(r1, z1) = derivatives(z)
		(r2, z2) = derivatives(z + dt / 2 * z1)
		(r3, z3) = derivatives(z + dt / 2 * z2)
		(r4, z4) = derivatives(z + dt * z3)
		r += dt / 6 * (r1 + 2 * r2 + 2 * r3 + r4)
		z += dt / 6 * (z1 + 2 * z2 + 2 * z3 + z4)
	return r, z - transducer_depth


class RaytraceIndependentTest(unittest.TestCase):

	# Speed decreasing then increasing with depth, with a surface layer, and beams to both sides
	SVP = ((2.0, 1490.0), (10.0, 1485.0), (25.0, 1475.0), (40.0, 1480.0), (60.0, 1482.0))
	BORESIGHT = rotation(math.radians(0.5), math.radians(-0.3), math.radians(0.2))
	ATTITUDE = rotation(math.radians(3.0), math.radians(-1.0), math.radians(70.0))

	def test_against_numerical_integration(self):
		# The ray ends below the deepest sample, where the layer-by-layer ray tracing is exact
		depths, speeds = samples(profile(*self.SVP))
		for beam, tilt in ((0.0, 0.0), (30.0, 2.0), (-55.0, -1.0), (65.0, 0.5)):
			with self.subTest(beam_angle=beam, tilt_angle=tilt):
				d = ping(1495.0, 0.1, beam, tilt, transducer_depth=1.0)
				launch = launch_vector(d, self.BORESIGHT, self.ATTITUDE)
				r, z = integrate_ray(depths, speeds, 1.0, 1495.0, math.asin(launch[2]), 0.1)
				horizontal = launch[:2] / np.linalg.norm(launch[:2])
				np.testing.assert_allclose(Georeferencing.raytrace(d, profile(*self.SVP), self.BORESIGHT, self.ATTITUDE),
				                           [r * horizontal[0], r * horizontal[1], z], rtol=0.0, atol=1e-3)

	def test_constant_speed_is_straight_ray(self):
		# The surface sound speed throughout: a straight ray along the beam, rotated by the boresight and the attitude
		svp = profile((0.0, 1500.0), (20.0, 1500.0), (100.0, 1500.0))
		for beam, tilt in ((0.0, 0.0), (40.0, 3.0), (-60.0, -2.0)):
			with self.subTest(beam_angle=beam, tilt_angle=tilt):
				d = ping(1500.0, 0.05, beam, tilt, transducer_depth=1.0)
				np.testing.assert_allclose(Georeferencing.raytrace(d, svp, self.BORESIGHT, self.ATTITUDE),
				                           1500.0 * 0.05 * launch_vector(d, self.BORESIGHT, self.ATTITUDE), rtol=0.0, atol=1e-9)

	def test_ray_ending_in_layer_below_transducer(self):
		# The travel time ends above the first sample (10 m): a straight ray at the sound speed at the transducer, not
		# at that of the first sample (Raytracing.hpp uses 1550 m/s here)
		d = ping(1500.0, 0.004, 30.0, transducer_depth=1.0)
		(_, _, beta0) = Georeferencing.launch_vector_parameters(d, IDENTITY, IDENTITY)
		distance = 1500.0 * 0.004
		np.testing.assert_allclose(Georeferencing.raytrace(d, profile((10.0, 1550.0), (20.0, 1550.0)), IDENTITY, IDENTITY),
		                           [0.0, distance * math.cos(beta0), distance * math.sin(beta0)], rtol=0.0, atol=1e-9)

	def test_without_surface_sound_speed(self):
		with self.assertRaises(ValueError):
			Georeferencing.raytrace(ping(0.0, 0.05, 10.0), profile(*self.SVP), IDENTITY, IDENTITY)

	def test_empty_svp(self):
		with self.assertRaises(ValueError):
			Georeferencing.raytrace(ping(1500.0, 0.05, 10.0), profile(), IDENTITY, IDENTITY)


class ComputeEcefRaytracingTest(unittest.TestCase):
	"""Georeferencing.compute_ecef() with a sound velocity profile."""

	POSITION = Position(0, math.radians(48.45), math.radians(-68.52), 12.0)
	ATTITUDE = Attitude(0, math.radians(2.0), math.radians(-1.5), math.radians(130.0))
	OFFSET = np.array([1.2, -0.4, 2.5])

	def imu_2_ned(self):
		return rotation(self.ATTITUDE.roll, self.ATTITUDE.pitch, self.ATTITUDE.heading)

	def test_position_plus_lever_arm_plus_ray(self):
		svp = profile(*RaytraceIndependentTest.SVP)
		d = ping(1495.0, 0.05, 35.0, 1.0, transducer_depth=1.0)
		point = Georeferencing.compute_ecef(self.POSITION, self.ATTITUDE, d, svp, self.OFFSET, IDENTITY)
		lat, lon = self.POSITION.latitude, self.POSITION.longitude
		ned_2_ecef = np.array([[-math.sin(lat) * math.cos(lon), -math.sin(lon), -math.cos(lat) * math.cos(lon)],
		                       [-math.sin(lat) * math.sin(lon), math.cos(lon), -math.cos(lat) * math.sin(lon)],
		                       [math.cos(lat), 0.0, -math.sin(lat)]])
		ray = Georeferencing.raytrace(d, svp, IDENTITY, self.imu_2_ned())
		expected = Georeferencing.llh2ecef(self.POSITION) + ned_2_ecef @ (self.imu_2_ned() @ self.OFFSET + ray)
		np.testing.assert_allclose(point, expected, rtol=0.0, atol=1e-6)

	def test_constant_svp_same_as_straight_ray(self):
		# A profile at the surface sound speed gives what compute_ecef gives without a profile
		svp = profile((0.0, 1500.0), (200.0, 1500.0))
		for beam, tilt in ((0.0, 0.0), (45.0, 2.0), (-62.0, -1.0)):
			with self.subTest(beam_angle=beam, tilt_angle=tilt):
				d = ping(1500.0, 0.08, beam, tilt, transducer_depth=1.0)
				np.testing.assert_allclose(Georeferencing.compute_ecef(self.POSITION, self.ATTITUDE, d, svp, self.OFFSET, IDENTITY),
				                           Georeferencing.compute_ecef(self.POSITION, self.ATTITUDE, d, False, self.OFFSET, IDENTITY),
				                           rtol=0.0, atol=1e-6)


if __name__ == "__main__":
	unittest.main()
