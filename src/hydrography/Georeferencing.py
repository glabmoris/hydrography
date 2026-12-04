import bisect
import dataclasses
import math
import numpy as np
from hydrography.Position import Position
from hydrography.Attitude import Attitude
from hydrography.Ping     import Ping
from hydrography.SoundVelocityProfile import SoundVelocityProfileSection

class Georeferencing:

	# Ray tracing, ported from Raytracing.hpp in MBES-lib (https://github.com/CIDCO-dev/MBES-lib).
	# The ray is described by its depression angle beta (below the horizontal): by Snell's law, cos(beta) / c is the
	# same in every layer, so each layer's cos(beta) is snell_constant * c.

	# Sound speed gradients (1/s) smaller than this are treated as zero: a layer of constant sound speed
	GRADIENT_EPSILON = 0.000001

	@staticmethod
	def _sin_from_cos(cos_beta):
		# NaN, as sqrt() gives in C++, when the ray cannot reach that sound speed (cos(beta) > 1: it turns back). The
		# layer's travel time is then NaN, which fails the travel time comparisons and ends the layer by layer tracing
		sin_squared = 1.0 - cos_beta * cos_beta
		return math.sqrt(sin_squared) if sin_squared >= 0.0 else math.nan

	@staticmethod
	def constant_celerity_ray_tracing(z0, z1, c, snell_constant):
		"""Straight ray through a layer of constant sound speed c, from depth z0 to depth z1.
		Returns (delta_z, delta_r, delta_travel_time): vertical and horizontal distances (m) and one-way time (s)."""
		cos_bn = snell_constant * c
		sin_bn = Georeferencing._sin_from_cos(cos_bn)

		delta_z = z1 - z0
		delta_travel_time = delta_z / (c * sin_bn)
		delta_r = cos_bn * delta_travel_time * c
		return delta_z, delta_r, delta_travel_time

	@staticmethod
	def last_layer_propagation(travel_time, c, snell_constant):
		"""Straight ray at sound speed c for the rest of the one-way travel time.
		Returns (delta_z, delta_r): vertical and horizontal distances (m)."""
		cos_bn = snell_constant * c
		sin_bn = Georeferencing._sin_from_cos(cos_bn)
		return c * travel_time * sin_bn, c * travel_time * cos_bn

	@staticmethod
	def constant_gradient_ray_tracing(c0, c1, gradient, snell_constant):
		"""Ray through a layer where the sound speed goes linearly from c0 to c1, with the given gradient: an arc of
		radius 1 / (snell_constant * gradient).
		Returns (delta_z, delta_r, delta_travel_time): vertical and horizontal distances (m) and one-way time (s)."""
		cos_bnm1 = snell_constant * c0
		cos_bn   = snell_constant * c1
		sin_bnm1 = Georeferencing._sin_from_cos(cos_bnm1)
		sin_bn   = Georeferencing._sin_from_cos(cos_bn)

		radius_of_curvature = 1.0 / (snell_constant * gradient)

		delta_travel_time = abs((1.0 / abs(gradient)) * math.log((c1 / c0) * ((1.0 + sin_bnm1) / (1.0 + sin_bn))))
		delta_z = radius_of_curvature * (cos_bn - cos_bnm1)
		delta_r = radius_of_curvature * (sin_bnm1 - sin_bn)
		return delta_z, delta_r, delta_travel_time

	@staticmethod
	def sound_speed_gradient(z0, c0, z1, c1):
		"""Sound speed gradient (1/s) between (depth z0, speed c0) and (depth z1, speed c1)."""
		if z1 == z0:
			# this happens when the svp contains several samples at the same depth
			raise ValueError(f"Can't calculate gradient for svp samples at same depth: z0={z0} z1={z1}")
		return (c1 - c0) / (z1 - z0)

	@staticmethod
	def layer_index_for_depth(depths, depth):
		"""Index of the svp layer that contains depth: 0 above the first sample, k + 1 between samples k and k + 1, and
		len(depths) below the last sample (SoundVelocityProfile::getLayerIndexForDepth in MBES-lib)."""
		return bisect.bisect_right(depths, depth)

	@staticmethod
	def launch_vector_parameters(d: Ping, boresight: np.array, imu_2_ned: np.array):
		"""Direction of the beam in the navigation frame (NED), after the boresight and the attitude.
		Returns (sin_az, cos_az, beta0): the north and east components of its horizontal direction (0 for a vertical
		beam), and its depression angle below the horizontal (radians)."""
		sx = math.sin(d.tilt_angle)
		sy = math.sin(d.beam_angle)
		sz = math.sqrt(max(0.0, 1.0 - sx*sx - sy*sy))
		norm = math.sqrt(sx*sx + sy*sy + sz*sz)
		launch_vector_sonar = np.array([sx / norm, sy / norm, sz / norm])

		# convert to the navigation frame, where the ray tracing occurs
		launch_vector_nav = np.matmul(imu_2_ned, np.matmul(boresight, launch_vector_sonar))

		v_norm = math.sqrt(launch_vector_nav[0] ** 2 + launch_vector_nav[1] ** 2)
		sin_az = launch_vector_nav[0] / v_norm if v_norm > 0 else 0.0
		cos_az = launch_vector_nav[1] / v_norm if v_norm > 0 else 0.0
		beta0 = math.asin(min(1.0, max(-1.0, launch_vector_nav[2])))
		return sin_az, cos_az, beta0

	@staticmethod
	def raytrace(d: Ping, svp: SoundVelocityProfileSection, boresight: np.array, imu_2_ned: np.array):
		"""Ray traced sounding re. the transducer, in the navigation frame (north, east, down), in metres. A port of
		Raytracing::rayTrace() in MBES-lib (src/georeferencing/Raytracing.hpp).

		The ray leaves the transducer, at d.transducer_depth, along the beam (d.tilt_angle, d.beam_angle) rotated by the
		boresight and then by imu_2_ned. It bends through the sound velocity profile by Snell's law, with
		d.surface_sound_speed as the sound speed at the transducer: from there to the first svp sample below it, the
		sound speed goes linearly to that sample's; between samples, linearly from one to the next. Each layer is
		crossed in a straight line (constant sound speed) or along an arc (constant gradient). When half of
		d.two_way_travel_time ends inside a layer, or below the deepest sample, the rest of the ray is a straight line
		at the sound speed of the top of that layer (of the transducer, below the deepest sample). Unlike
		Raytracing.hpp, this holds for the layer below the transducer too: a ray that ends in it goes on at the sound
		speed at the transducer, not at that of the first sample below it, so that a profile that does not reach the
		sounding (e.g. MbesReader.default_svp()) does not override the surface sound speed.

		svp: the sound velocity profile, depths increasing. Its first and last samples bound the layers; there is no
		extrapolation. Rays that turn back are not modelled: a ray that cannot enter a layer (Snell's law would need
		cos(beta) > 1) goes on as a straight line at the sound speed of the top of that layer."""
		depths, speeds, gradient = svp.get_samples()
		if len(depths) == 0:
			raise ValueError("Can't raytrace through an empty sound velocity profile")
		if not d.surface_sound_speed > 0:
			raise ValueError(f"Can't raytrace without the sound speed at the transducer: {d.surface_sound_speed}")

		sin_az, cos_az, beta0 = Georeferencing.launch_vector_parameters(d, boresight, imu_2_ned)

		current_layer_raytrace_time = 0.0
		current_layer_delta_z = 0.0
		current_layer_delta_r = 0.0

		cumulative_raytrace_time = 0.0
		cumulative_ray_x = 0.0
		cumulative_ray_z = 0.0

		one_way_travel_time = d.two_way_travel_time / 2

		# Snell's law's coefficient, using the sound speed at the transducer
		snell_constant = math.cos(beta0) / d.surface_sound_speed
		svp_cutoff_index = Georeferencing.layer_index_for_depth(depths, d.transducer_depth)
		svp_size = len(depths)
		c_layer_top = d.surface_sound_speed		# sound speed at the top of the layer the ray has reached

		if svp_cutoff_index < svp_size:
			# transducer depth is within the svp bounds: ray tracing in the first layer, from the sound speed at the
			# transducer
			gradient_transducer_svp = Georeferencing.sound_speed_gradient(d.transducer_depth, d.surface_sound_speed, depths[svp_cutoff_index], speeds[svp_cutoff_index])

			if abs(gradient_transducer_svp) < Georeferencing.GRADIENT_EPSILON:
				current_layer_delta_z, current_layer_delta_r, current_layer_raytrace_time = Georeferencing.constant_celerity_ray_tracing(
					d.transducer_depth, depths[svp_cutoff_index], d.surface_sound_speed, snell_constant)
			else:
				current_layer_delta_z, current_layer_delta_r, current_layer_raytrace_time = Georeferencing.constant_gradient_ray_tracing(
					d.surface_sound_speed, speeds[svp_cutoff_index], gradient_transducer_svp, snell_constant)

			# to keep the cumulated travel time of the layers before the current one
			if cumulative_raytrace_time + current_layer_raytrace_time <= one_way_travel_time:
				cumulative_ray_x += current_layer_delta_r
				cumulative_ray_z += current_layer_delta_z
				cumulative_raytrace_time += current_layer_raytrace_time
				c_layer_top = speeds[svp_cutoff_index]
		# else: the transducer is below the deepest svp sample: last layer ray tracing after the loop

		current_layer_index = svp_cutoff_index
		while (cumulative_raytrace_time + current_layer_raytrace_time <= one_way_travel_time	# ray tracing time must be smaller than the one way travel time
		       and current_layer_index < svp_size - 1):												# stop before the last layer
			if abs(gradient[current_layer_index]) < Georeferencing.GRADIENT_EPSILON:
				current_layer_delta_z, current_layer_delta_r, current_layer_raytrace_time = Georeferencing.constant_celerity_ray_tracing(
					depths[current_layer_index], depths[current_layer_index + 1], speeds[current_layer_index], snell_constant)
			else:
				current_layer_delta_z, current_layer_delta_r, current_layer_raytrace_time = Georeferencing.constant_gradient_ray_tracing(
					speeds[current_layer_index], speeds[current_layer_index + 1], gradient[current_layer_index], snell_constant)

			# to keep the cumulated travel time of the layers before the current one
			if cumulative_raytrace_time + current_layer_raytrace_time <= one_way_travel_time:
				current_layer_index += 1
				cumulative_ray_x += current_layer_delta_r
				cumulative_ray_z += current_layer_delta_z
				cumulative_raytrace_time += current_layer_raytrace_time
				c_layer_top = speeds[current_layer_index]
			else:
				break	# this layer's travel time overshoots the one way travel time

		# Last layer propagation, at the sound speed at the top of the layer reached: of the transducer if the ray ends
		# in the layer below it (Raytracing.hpp uses the sound speed of the bottom of that layer), or if it is deeper
		# than the last svp sample
		c_last_layer = c_layer_top

		last_layer_travel_time = one_way_travel_time - cumulative_raytrace_time
		dzf, dxf = Georeferencing.last_layer_propagation(last_layer_travel_time, c_last_layer, snell_constant)

		xf = cumulative_ray_x + dxf
		zf = cumulative_ray_z + dzf

		# re-orient the ray in the navigation frame
		return np.array([xf * sin_az, xf * cos_az, zf])

	# Convert WGS84 lat/lon to ECEF
	@staticmethod
	def llh2ecef(p: Position):
		return np.array([
			(6378137.0 / (math.sqrt(1 - (0.081819190842622 ** 2) * (math.sin(p.latitude) ** 2))) + p.ellipsoidal_height) * math.cos(p.latitude) * math.cos(p.longitude),
			(6378137.0 / (math.sqrt(1 - (0.081819190842622 ** 2) * (math.sin(p.latitude) ** 2))) + p.ellipsoidal_height) * math.cos(p.latitude) * math.sin(p.longitude),
			(6378137.0 / (math.sqrt(1 - (0.081819190842622 ** 2) * (math.sin(p.latitude) ** 2))) * (1 - (0.081819190842622 **2)) + p.ellipsoidal_height) * math.sin(p.latitude)
		])

	# Computes the position of a sonar sounding in the ECEF frame. With a sound velocity profile (svp), the beam is ray
	# traced through it (raytrace()), from the profile's sound speed at the transducer if the ping has no surface sound
	# speed; without one (None or False), it is a straight line at the surface sound speed (1500 m/s if none).
	@staticmethod
	def compute_ecef(p: Position, a: Attitude,d: Ping, svp: SoundVelocityProfileSection, offset: np.array, boresight: np.array):
		# Compute frame conversion matrix between local (NED) and terrestrial (ECEF) frames
		ned_2_ecef = np.array([
			[-math.cos(p.longitude)*math.sin(p.latitude),-math.sin(p.longitude),-math.cos(p.latitude)*math.cos(p.longitude)],
			[-math.sin(p.latitude)*math.sin(p.longitude),math.cos(p.longitude),-math.cos(p.latitude)*math.sin(p.longitude)],
			[math.cos(p.latitude),0,-math.sin(p.latitude)]
		])

		# Compute motion compensation matrix
		imu_2_ned  = np.array([
			[math.cos(a.heading)*math.cos(a.pitch), math.cos(a.heading)*math.sin(a.pitch)*math.sin(a.roll)-math.cos(a.roll)*math.sin(a.heading), math.cos(a.heading)*math.cos(a.roll)*math.sin(a.pitch)+math.sin(a.roll)*math.sin(a.heading)],
			[math.cos(a.pitch)*math.sin(a.heading), math.cos(a.heading)*math.cos(a.roll)+math.sin(a.pitch)*math.sin(a.roll)*math.sin(a.heading), math.sin(a.heading)*math.cos(a.roll)*math.sin(a.pitch)-math.cos(a.heading)*math.sin(a.roll)],
			[-math.sin(a.pitch),  math.cos(a.pitch) * math.sin(a.roll), math.cos(a.roll) * math.cos(a.pitch)]
		]);

		if svp:
			if not d.surface_sound_speed > 0:
				# No sound speed at the transducer: the profile's, at the transducer depth
				depths, speeds, _ = svp.get_samples()
				d = dataclasses.replace(d, surface_sound_speed=float(np.interp(d.transducer_depth, depths, speeds)))

			# Sum the position, offset and ray traced ping in the same frame (ECEF)
			ping_ned = Georeferencing.raytrace(d, svp, boresight, imu_2_ned)
			offset_ned = np.matmul(imu_2_ned, np.array([offset[0],offset[1],offset[2]]))
			return Georeferencing.llh2ecef(p) + np.matmul(ned_2_ecef, offset_ned + ping_ned)

		# Sum the position, offset and depth vectors in the same frame (ECEF)
		sound_speed = d.surface_sound_speed if d.surface_sound_speed > 0 else 1500.0
		distance = d.two_way_travel_time * sound_speed / 2

		sx = math.sin(d.tilt_angle)
		sy = math.sin(d.beam_angle)
		sz = math.sqrt(max(0.0, 1.0 - sx*sx - sy*sy))
		ping = distance * np.array([sx, sy, sz])

		#TODO: handle boresight
		return Georeferencing.llh2ecef(p) + np.matmul(np.matmul(ned_2_ecef,imu_2_ned) , (np.array([offset[0],offset[1],offset[2]]) + ping));
