import os
import sys
import math
import bisect
import calendar
import argparse
from datetime import datetime, timezone

import pandas as pd
import numpy as np

from hydrography.KmallReader import KmallReader
from hydrography.S7kReader import S7kReader
from hydrography.AllReader import AllReader
from hydrography.XtfReader import XtfReader
from hydrography.HsxReader import HsxReader
from hydrography.SbetReader import SbetReader

from hydrography.Position import Position
from hydrography.Interpolator import Interpolator, InterpolationError
from hydrography.Georeferencing import Georeferencing
from hydrography.SoundVelocityProfile import SoundVelocityProfile, SoundVelocityProfileSection

# Sound velocity profile used without one: constant sound speed, down to the deepest ocean depths
DEFAULT_SVP_DEPTHS = (0.0, 12000.0)	# m
DEFAULT_SVP_SOUND_SPEED = 1500.0		# m/s

GPS_EPOCH_UNIX = 315964800	# 1980-01-06T00:00:00Z in Unix seconds
SECONDS_PER_WEEK = 604800

# GPS-UTC offset in seconds, as (UTC date from which it applies, offset)
LEAP_SECONDS = [
	((1981, 7, 1), 1),
	((1982, 7, 1), 2),
	((1983, 7, 1), 3),
	((1985, 7, 1), 4),
	((1988, 1, 1), 5),
	((1990, 1, 1), 6),
	((1991, 1, 1), 7),
	((1992, 7, 1), 8),
	((1993, 7, 1), 9),
	((1994, 7, 1), 10),
	((1996, 1, 1), 11),
	((1997, 7, 1), 12),
	((1999, 1, 1), 13),
	((2006, 1, 1), 14),
	((2009, 1, 1), 15),
	((2012, 7, 1), 16),
	((2015, 7, 1), 17),
	((2017, 1, 1), 18),
]

def _iso(timestamp_us):
	return datetime.fromtimestamp(timestamp_us / 1e6, timezone.utc).isoformat()

class MbesReader:

	def __init__(self, svp=None):
		"""svp: SoundVelocityProfile through which read() ray traces the soundings; each ping uses its cast nearest in
		time (the only one, if it has one). Without one, a constant 1500 m/s profile from 0 to 12000 m (default_svp())."""
		self.svp = svp

	@property
	def svp(self):
		"""The SoundVelocityProfile through which read() ray traces the soundings."""
		return self._svp

	@svp.setter
	def svp(self, svp):
		if svp is None:
			svp = MbesReader.default_svp()
		casts = svp.get_sections()
		if not casts:
			raise ValueError("The sound velocity profile has no cast")
		for cast in casts:
			if len(cast.get_values()) == 0:
				raise ValueError(f"The sound velocity profile cast of {cast.get_timestamp()} has no sample")
		self._svp = svp

		# Casts with a time, sorted by time (microseconds since the Unix epoch, UTC), for svp_cast()
		timed = sorted((calendar.timegm(cast.get_timestamp().timetuple()) * 1_000_000, i) for i, cast in enumerate(casts) if cast.get_timestamp() is not None)
		self._cast_times = [t for t, _ in timed]
		self._timed_casts = [casts[i] for _, i in timed]

	@staticmethod
	def default_svp():
		"""Sound velocity profile used without one: a single cast, with a constant sound speed of 1500 m/s from 0 to
		12000 m deep."""
		cast = SoundVelocityProfileSection(None, math.nan, math.nan)
		for depth in DEFAULT_SVP_DEPTHS:
			cast.add(depth, DEFAULT_SVP_SOUND_SPEED)
		svp = SoundVelocityProfile()
		svp.name = f"constant {DEFAULT_SVP_SOUND_SPEED:g} m/s"
		svp.sections.append(cast)
		return svp

	def svp_cast(self, timestamp):
		"""The cast of self.svp to ray trace a ping at timestamp (microseconds since the Unix epoch) through: the one
		nearest in time (cast times are UTC; the earlier one when two are as near), or the first cast if none has a time."""
		casts = self._svp.get_sections()
		if len(casts) == 1 or not self._cast_times:
			return casts[0]
		i = bisect.bisect_left(self._cast_times, timestamp)
		nearest = min((j for j in (i - 1, i) if 0 <= j < len(self._cast_times)), key=lambda j: abs(self._cast_times[j] - timestamp))
		return self._timed_casts[nearest]

	@staticmethod
	def gps_utc_offset(unix_seconds):
		"""Number of leap seconds between GPS time and UTC at the given Unix time."""
		offset = 0
		for (y, m, d), leap in LEAP_SECONDS:
			if unix_seconds >= calendar.timegm((y, m, d, 0, 0, 0)):
				offset = leap
		return offset

	@staticmethod
	def read_sbet_positions(sbet_filename, t_start, t_end):
		"""Read the positions of an SBET file, with timestamps converted to microseconds since the Unix epoch (UTC).

		SBET times are GPS seconds of week, which carry neither the GPS week number nor the GPS-UTC
		leap second offset. Both are taken from t_start (microseconds since the Unix epoch, from the
		MBES file), so the SBET must cover the same period as the MBES data.
		Only the records spanning [t_start, t_end] (plus one on each side, for interpolation) are returned.
		"""
		data = SbetReader(sbet_filename).read()
		if len(data) == 0:
			return []

		tow = np.array(data["time"], dtype=np.float64)

		# Undo week rollovers inside the file (time of week dropping back to ~0)
		rollovers = np.diff(tow) < -SECONDS_PER_WEEK / 2
		tow[1:] += np.cumsum(rollovers) * SECONDS_PER_WEEK

		# GPS week and leap seconds at the start of the MBES data
		start_unix = t_start / 1e6
		leap = MbesReader.gps_utc_offset(start_unix)
		start_gps = start_unix - GPS_EPOCH_UNIX + leap
		week = math.floor(start_gps / SECONDS_PER_WEEK)
		start_tow = start_gps - week * SECONDS_PER_WEEK

		# The SBET may have started in the previous week (or, unusually, the next one)
		if tow[0] - start_tow > SECONDS_PER_WEEK / 2:
			week -= 1
		elif start_tow - tow[0] > SECONDS_PER_WEEK / 2:
			week += 1

		# Integer microseconds for the week start, so no precision is lost on large Unix timestamps
		week_start_us = (GPS_EPOCH_UNIX + week * SECONDS_PER_WEEK - leap) * 1_000_000
		timestamps = week_start_us + np.round(tow * 1e6).astype(np.int64)

		order = np.argsort(timestamps, kind="stable")
		timestamps = timestamps[order]
		lat = data["lat"][order]
		lon = data["lon"][order]
		alt = data["alt"][order]

		if timestamps[-1] < t_start or timestamps[0] > t_end:
			sys.stderr.write(
				f"SBET ({_iso(timestamps[0])} to {_iso(timestamps[-1])}) does not overlap "
				f"the MBES data ({_iso(t_start)} to {_iso(t_end)})\n")
			return []

		# Keep the last record at or before t_start through the first record at or after t_end
		first = max(np.searchsorted(timestamps, t_start, side="right") - 1, 0)
		last = min(np.searchsorted(timestamps, t_end, side="left") + 1, len(timestamps))

		return [
			Position(int(timestamps[i]), float(lat[i]), float(lon[i]), float(alt[i]))
			for i in range(first, last)
		]

	@staticmethod
	def checked_offset(offset):
		"""An offset given to read(): None, or 3 finite values (x forward, y starboard, z down, metres) as a float array."""
		if offset is None:
			return None
		checked = np.asarray(offset, dtype=float)
		if checked.shape != (3,) or not np.isfinite(checked).all():
			raise ValueError(f"offset must be 3 finite values (x forward, y starboard, z down), not {offset!r}")
		return checked

	def read(self,filename, offset=None, boresight=np.identity(3), sbet_filename=None):
		"""Read a multibeam file and georeference its soundings, as ECEF X Y Z. The soundings are ray traced through the
		sound velocity profile given to the constructor (self.svp).

		offset: sonar position re. the positions (x forward, y starboard, z down, metres). When given, it is used.
		Otherwise the offset in the file's installation parameters is used (reader.get_offset()), or zeros if it has none.
		boresight: rotation of the sonar re. the vessel frame, applied to the beams.
		sbet_filename: SBET trajectory whose positions replace those of the file."""
		offset = self.checked_offset(offset)
		filename_components = os.path.splitext(filename)

		reader = False;

		ext = filename_components[1].lower()

		if ext =='.kmall':
			reader = KmallReader()
		elif ext =='.s7k':
			reader = S7kReader()
		elif ext =='.all':
			reader = AllReader()
		elif ext =='.xtf':
			reader = XtfReader()
		elif ext =='.hsx':
			reader = HsxReader(crs="EPSG:2948")
		else:
			raise ValueError(f"Unknown file extension {filename_components[1]}\n")

		# Read file
		reader.read(filename)

		sys.stderr.write(f"{len(reader.positions)} positions\n")
		sys.stderr.write(f"{len(reader.attitudes)} attitudes\n")
		sys.stderr.write(f"{len(reader.pings)} pings\n")

		#If SBET is given, use that as a position source instead
		if sbet_filename and reader.pings:
			t_start = min(p.timestamp for p in reader.pings)
			t_end = max(p.timestamp for p in reader.pings)
			reader.positions = self.read_sbet_positions(sbet_filename, t_start, t_end)
			sys.stderr.write(f"{len(reader.positions)} positions from SBET {sbet_filename}\n")

		# Interpolate time-series
		if not reader.positions or not reader.attitudes or not reader.pings:
			# Not enough data to georeference
			sys.stderr.write("Not enough data to georeference\n")
			return []

		# Sonar offset re. the positions: use the installation parameters unless given explicitly
		if offset is None:
			offset = reader.get_offset()

		offset = np.zeros(3) if offset is None else np.asarray(offset, dtype=float)

		sys.stderr.write(f"Offset (x forward, y starboard, z down): {offset}\n")
		sys.stderr.write(f"Sound velocity profile: {self.svp.name.strip()} ({len(self.svp.get_sections())} casts)\n")

		reader.positions.sort(key=lambda x: x.timestamp)
		reader.attitudes.sort(key=lambda x: x.timestamp)
		reader.pings.sort(key=lambda x: x.timestamp)

		# Interpolate attitudes and positions around pings
		attitude_index = 0
		position_index = 0
		n_att = len(reader.attitudes)
		n_pos = len(reader.positions)

		georeferenced_pings = []

		for ping in reader.pings:
			t = ping.timestamp

			#print(f"Ping: {ping.timestamp} Position:{reader.positions[position_index].timestamp} Attitude: {reader.attitudes[attitude_index].timestamp}")

			while attitude_index + 1 < n_att and reader.attitudes[attitude_index + 1].timestamp < t:
				attitude_index += 1

			# No more attitudes available
			if attitude_index >= n_att - 1:
				#sys.stderr.write("No more attitudes\n")
				break

			while position_index + 1 < n_pos and reader.positions[position_index + 1].timestamp < t:
				position_index += 1

			# No more positions available
			if position_index >= n_pos - 1:
				#sys.stderr.write("No more positions\n")
				break

			# No position or attitude earlier than the ping, so discard it
			if reader.positions[position_index].timestamp > t or reader.attitudes[attitude_index].timestamp > t:
				#print(f"rejecting ping {ping.id} {t} {reader.positions[position_index].timestamp} {reader.attitudes[attitude_index].timestamp}", file=sys.stderr)
				continue

			try:
				interpolated_attitude = Interpolator.interpolate_attitude(reader.attitudes[attitude_index], reader.attitudes[attitude_index + 1], t)
				interpolated_position = Interpolator.interpolate_position(reader.positions[position_index], reader.positions[position_index + 1], t)
			except InterpolationError as e:
				sys.stderr.write(f"Skipping sounding {ping.id} at {t}: {e}\n")
				continue

			svp = self.svp_cast(t)
			georeferenced_pings.append(Georeferencing.compute_ecef(interpolated_position, interpolated_attitude,ping, svp, offset, boresight))

		# return XYZ data
		return georeferenced_pings

def main(argv=None):
	parser = argparse.ArgumentParser(description="Georeference a multibeam sonar file and print ECEF X Y Z")
	parser.add_argument("sonar_file", help="sonar file (.kmall, .s7k, .all, .xtf, .hsx)")
	parser.add_argument("--sbet", metavar="SBET_FILE", default=None,
		help="SBET trajectory (GPS time of week) whose positions replace those of the sonar file")
	parser.add_argument("--svp", metavar="SVP_FILE", default=None,
		help="sound velocity profile (CARIS SVP version 2) to ray trace the soundings through; each ping uses the cast "
		     "nearest in time. Default: a constant 1500 m/s from 0 to 12000 m")
	parser.add_argument("--offset", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None,
		help="sonar position re. the positions, in metres: x forward, y starboard, z down. Default: from the "
		     "installation parameters in the sonar file")
	args = parser.parse_args(argv)

	try:
		offset = MbesReader.checked_offset(args.offset)
	except ValueError as e:
		parser.error(str(e))

	svp = None
	if args.svp:
		svp = SoundVelocityProfile()
		svp.read(args.svp)

	r = MbesReader(svp)
	pings = r.read(args.sonar_file, offset=offset, sbet_filename=args.sbet)

	for p in pings:
		print(f"{p[0]} {p[1]} {p[2]}")

if __name__ == "__main__":
	main()
