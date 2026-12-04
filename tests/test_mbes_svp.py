"""The sound velocity profile of MbesReader: given to its constructor (from the command line with --svp), or a constant
1500 m/s profile from 0 to 12000 m without one, and the cast nearest in time used to ray trace each ping.

Run from the repository root: python -m pytest tests/test_mbes_svp.py
"""

import contextlib
import io
import math
import os
import subprocess
import sys
import unittest
from datetime import datetime, timezone
from unittest import mock

import numpy as np

from hydrography.Attitude import Attitude
from hydrography.Georeferencing import Georeferencing
from hydrography.MbesReader import MbesReader, main
from hydrography.Ping import Ping
from hydrography.Position import Position
from hydrography.SoundVelocityProfile import SoundVelocityProfile, SoundVelocityProfileSection

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
KMALL_FILE = os.path.join(DATA, "kmall", "0006_20200917_015203_LowResPhase_subset.kmall")
SVP_FILE = os.path.join(DATA, "svp", "SVP-0.svp")


def cast(time, *samples):
	"""A cast at time (naive datetime, UTC, as SoundVelocityProfile.read() makes them) from (depth, sound speed) samples."""
	section = SoundVelocityProfileSection(time, 0.0, 0.0)
	for depth, speed in samples:
		section.add(depth, speed)
	return section

def profile(*casts):
	svp = SoundVelocityProfile()
	svp.sections.extend(casts)
	return svp

def svp_file():
	svp = SoundVelocityProfile()
	svp.read(SVP_FILE)
	return svp

def microseconds(time):
	return int(time.replace(tzinfo=timezone.utc).timestamp()) * 1_000_000

def georeference(reader, path):
	"""reader.read(path), and for each sounding (its ping, the cast it was ray traced through, the arguments of
	Georeferencing.compute_ecef and the point)."""
	soundings = []
	compute_ecef = Georeferencing.compute_ecef
	def spy(p, a, d, svp, offset, boresight):
		point = compute_ecef(p, a, d, svp, offset, boresight)
		soundings.append((d, svp, (p, a, d, svp, offset, boresight), point))
		return point
	with mock.patch.object(Georeferencing, "compute_ecef", staticmethod(spy)), contextlib.redirect_stderr(io.StringIO()):
		reader.read(path)
	return soundings


class MbesReaderSvpTest(unittest.TestCase):

	def test_default_svp(self):
		casts = MbesReader().svp.get_sections()
		self.assertEqual(len(casts), 1)
		depths, speeds, _ = casts[0].get_samples()
		self.assertEqual(depths, [0.0, 12000.0])
		self.assertEqual(speeds, [1500.0, 1500.0])

	def test_given_svp_is_kept(self):
		svp = svp_file()
		self.assertIs(MbesReader(svp).svp, svp)

	def test_svp_set_to_none_is_default(self):
		reader = MbesReader(svp_file())
		reader.svp = None
		self.assertEqual(reader.svp.get_sections()[0].get_samples()[0], [0.0, 12000.0])

	def test_svp_without_cast_rejected(self):
		with self.assertRaises(ValueError):
			MbesReader(SoundVelocityProfile())

	def test_cast_without_sample_rejected(self):
		with self.assertRaises(ValueError):
			MbesReader(profile(cast(datetime(2024, 1, 15, 12, 0)), cast(datetime(2024, 1, 15, 13, 0), (0.0, 1500.0))))


class SvpCastTest(unittest.TestCase):
	"""MbesReader.svp_cast(): the cast nearest in time."""

	NOON = datetime(2024, 1, 15, 12, 0)

	def at(self, hours):
		return microseconds(self.NOON) + int(hours * 3600 * 1_000_000)

	def test_nearest_in_time(self):
		casts = [cast(datetime(2024, 1, 15, hour, minute), (0.0, 1500.0)) for hour, minute in ((12, 0), (12, 30), (13, 0))]
		reader = MbesReader(profile(casts[1], casts[2], casts[0]))	# not in time order
		for hours, expected in ((-1.0, 0), (0.2, 0), (0.3, 1), (0.25, 0), (0.75, 1), (0.8, 2), (5.0, 2)):
			with self.subTest(hours_after_noon=hours):
				self.assertIs(reader.svp_cast(self.at(hours)), casts[expected])

	def test_single_cast_whatever_its_time(self):
		only = cast(self.NOON, (0.0, 1500.0))
		self.assertIs(MbesReader(profile(only)).svp_cast(self.at(100.0)), only)

	def test_casts_without_time(self):
		first, second = cast(None, (0.0, 1500.0)), cast(None, (0.0, 1480.0))
		self.assertIs(MbesReader(profile(first, second)).svp_cast(self.at(0.0)), first)


class MbesReaderRaytracingTest(unittest.TestCase):
	"""What MbesReader.read() ray traces the soundings through."""

	def test_default_svp_used(self):
		reader = MbesReader()
		soundings = georeference(reader, KMALL_FILE)
		self.assertTrue(soundings)
		self.assertTrue(all(svp is reader.svp.get_sections()[0] for _, svp, _, _ in soundings))

	def test_default_svp_same_as_straight_ray(self):
		# Constant 1500 m/s from the surface sound speed at the transducer: within a millimetre of a straight ray
		for _, _, (p, a, d, svp, offset, boresight), point in georeference(MbesReader(), KMALL_FILE):
			np.testing.assert_allclose(point, Georeferencing.compute_ecef(p, a, d, False, offset, boresight), rtol=0.0, atol=1e-3)

	def test_given_svp_used(self):
		svp = svp_file()
		soundings = georeference(MbesReader(svp), KMALL_FILE)
		self.assertTrue(soundings)
		self.assertTrue(all(cast_used is svp.get_sections()[0] for _, cast_used, _, _ in soundings))

		# and the profile matters: SVP-0 is slower than the surface sound speed
		default = georeference(MbesReader(), KMALL_FILE)
		self.assertEqual(len(default), len(soundings))
		self.assertGreater(max(np.linalg.norm(a[3] - b[3]) for a, b in zip(soundings, default)), 0.05)

	def test_nearest_cast_used(self):
		# Casts at the first and last ping of the file: each ping uses the one nearest in time
		times = [d.timestamp for d, _, _, _ in georeference(MbesReader(), KMALL_FILE)]
		first, last = (datetime.fromtimestamp(t / 1e6, timezone.utc).replace(tzinfo=None) for t in (min(times), max(times)))
		casts = [cast(first, (0.0, 1480.0), (50.0, 1470.0)), cast(last, (0.0, 1490.0), (50.0, 1475.0))]
		reader = MbesReader(profile(*casts))
		soundings = georeference(reader, KMALL_FILE)
		self.assertEqual({id(svp) for _, svp, _, _ in soundings}, {id(c) for c in casts}, "both casts used")
		for d, svp, _, _ in soundings:
			self.assertIs(svp, reader.svp_cast(d.timestamp))

	def test_surface_sound_speed_from_profile_when_missing(self):
		# A ping without surface sound speed is ray traced from the profile's sound speed at the transducer
		p = Position(0, math.radians(48.45), math.radians(-68.52), 10.0)
		a = Attitude(0, 0.02, -0.01, 1.2)
		svp = cast(None, (0.0, 1480.0), (100.0, 1480.0))
		without = Ping(0, 0, 0, 0, 0.0, 0.04, 0.01, 0.5, 2.0)
		with_speed = Ping(0, 0, 0, 0, 1480.0, 0.04, 0.01, 0.5, 2.0)
		np.testing.assert_allclose(Georeferencing.compute_ecef(p, a, without, svp, np.zeros(3), np.identity(3)),
		                           Georeferencing.compute_ecef(p, a, with_speed, svp, np.zeros(3), np.identity(3)), rtol=0.0, atol=1e-9)


class CommandLineTest(unittest.TestCase):
	"""python -m hydrography.MbesReader [--svp SVP_FILE] sonar_file"""

	def run_main(self, argv):
		"""main(argv) with MbesReader.read() mocked: the MbesReader it was called on, and what was printed."""
		with mock.patch.object(MbesReader, "read", autospec=True, return_value=[np.array([1.0, 2.0, 3.0])]) as read, \
		     contextlib.redirect_stdout(io.StringIO()) as out:
			main(argv)
		self.assertEqual(read.call_args.args[1], "survey.kmall")
		return read.call_args.args[0], out.getvalue()

	def test_svp_option(self):
		reader, out = self.run_main(["--svp", SVP_FILE, "survey.kmall"])
		self.assertEqual(reader.svp.get_sections()[0].get_samples()[:2], svp_file().get_sections()[0].get_samples()[:2])
		self.assertEqual(out, "1.0 2.0 3.0\n")

	def test_without_svp_option(self):
		reader, _ = self.run_main(["survey.kmall"])
		self.assertEqual(reader.svp.get_sections()[0].get_samples()[:2], ([0.0, 12000.0], [1500.0, 1500.0]))

	def test_command_line(self):
		result = subprocess.run([sys.executable, "-m", "hydrography.MbesReader", "--svp", SVP_FILE, KMALL_FILE],
		                        capture_output=True, text=True, timeout=300)
		self.assertEqual(result.returncode, 0, result.stderr)
		self.assertIn("Sound velocity profile: SVP-0.svp (1 casts)", result.stderr)
		lines = result.stdout.splitlines()
		self.assertGreater(len(lines), 1000)
		self.assertTrue(all(len(line.split()) == 3 for line in lines))


if __name__ == "__main__":
	unittest.main()
