import os
import sys
import math
import argparse
from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.transform import from_origin

from hydrography.XtfReader import XtfReader
from hydrography.MbesReader import MbesReader

from hydrography.Attitude import Attitude
from hydrography.Position import Position
from hydrography.SideScanPing import SideScanPing
from hydrography.Interpolator import Interpolator, InterpolationError

# WGS84, as in Georeferencing.llh2ecef
WGS84_A  = 6378137.0
WGS84_E2 = 0.081819190842622 ** 2

DEFAULT_SOUND_SPEED = 1500.0
DEFAULT_MAX_CELLS   = 50_000_000	# largest mosaic (pixels): the resolution is coarsened to stay under it
MAX_PING_GAP        = 3.0			# consecutive pings further apart than this many median ping intervals are not joined
MAX_FILL_LINES      = 256			# most lines interpolated between two consecutive pings
FLUSH_POINTS        = 2_000_000		# points gathered before they are binned into the mosaic (bounds the memory used)

@dataclass
class GeoreferencedSideScanPing:
	ping: SideScanPing
	latitude: float  # radians, of the sonar (lever arm and layback applied)
	longitude: float  # radians
	heading: float  # radians; the swath is perpendicular to it, starboard towards heading + 90 degrees

def radii_of_curvature(latitude):
	"""Meridian and prime vertical radii of curvature (meters) of the WGS84 ellipsoid at a latitude in radians."""
	w = np.sqrt(1.0 - WGS84_E2 * np.sin(latitude) ** 2)
	return WGS84_A * (1.0 - WGS84_E2) / w ** 3, WGS84_A / w

def offset_latlon(latitude, longitude, north, east):
	"""Latitude and longitude (radians) of points north and east meters from a position (radians), on the tangent plane:
	accurate to millimeters over a sidescan swath."""
	m, n = radii_of_curvature(latitude)
	return latitude + north / m, longitude + east / (n * np.cos(latitude))

class SideScanReader:

	@staticmethod
	def attitude_matrix(a: Attitude):
		"""Rotation from the vessel frame (x forward, y starboard, z down) to NED, the imu_2_ned of Georeferencing.compute_ecef."""
		return np.array([
			[math.cos(a.heading)*math.cos(a.pitch), math.cos(a.heading)*math.sin(a.pitch)*math.sin(a.roll)-math.cos(a.roll)*math.sin(a.heading), math.cos(a.heading)*math.cos(a.roll)*math.sin(a.pitch)+math.sin(a.roll)*math.sin(a.heading)],
			[math.cos(a.pitch)*math.sin(a.heading), math.cos(a.heading)*math.cos(a.roll)+math.sin(a.pitch)*math.sin(a.roll)*math.sin(a.heading), math.sin(a.heading)*math.cos(a.roll)*math.sin(a.pitch)-math.cos(a.heading)*math.sin(a.roll)],
			[-math.sin(a.pitch),  math.cos(a.pitch) * math.sin(a.roll), math.cos(a.roll) * math.cos(a.pitch)]
		])

	@staticmethod
	def sonar_position(p: Position, a: Attitude, offset: np.array, layback: float):
		"""Latitude and longitude (radians) of the sonar: the reference point, plus the lever arm rotated by the attitude,
		then the layback behind it along the heading (a towfish, placed as Isis does with the XTF Layback)."""
		north, east, down = np.matmul(SideScanReader.attitude_matrix(a), offset)
		north -= layback * math.cos(a.heading)
		east  -= layback * math.sin(a.heading)
		return offset_latlon(p.latitude, p.longitude, north, east)

	@staticmethod
	def ground_ranges(ping: SideScanPing):
		"""Horizontal distance (meters) from the sonar to each sample, nan in the water column. Slant ranges are corrected
		with the altitude for a flat seabed; without an altitude they are used as ground ranges."""
		n = len(ping.samples)
		if ping.is_ground_range:
			span = ping.ground_range if ping.ground_range > 0.0 else ping.slant_range
			return (np.arange(n) + 0.5) * (span / n)

		sound_speed = ping.sound_speed if ping.sound_speed > 0.0 else DEFAULT_SOUND_SPEED
		slant = ping.time_delay * sound_speed / 2 + (np.arange(n) + 0.5) * (ping.slant_range / n)
		if not ping.altitude > 0.0:
			return slant
		squared = slant * slant - ping.altitude * ping.altitude
		return np.sqrt(np.where(squared > 0.0, squared, np.nan))

	@staticmethod
	def resample(ground_range, samples, step):
		"""Mean of the samples in bins of step meters of ground range. Bins without samples (near nadir, where the slant
		range correction spreads the samples out) are interpolated. Returns the index of the first bin and the bin values."""
		bins = np.floor(ground_range / step).astype(np.int64)
		first = int(bins.min())
		bins -= first
		counts = np.bincount(bins)
		sums = np.bincount(bins, weights=samples)
		filled = counts > 0
		values = np.empty(len(counts), dtype=np.float32)
		values[filled] = sums[filled] / counts[filled]
		if not filled.all():
			index = np.arange(len(counts))
			values[~filled] = np.interp(index[~filled], index[filled], values[filled])
		return first, values

	def read(self, filename, channels=None, offset=None, sbet_filename=None, apply_layback=True):
		"""Read a sidescan file and georeference its pings, for write_geotiff.

		channels: the sonar channels to use. By default the first port and the first starboard channel, which for a dual
		frequency XTF sidescan is the low frequency pair; mixing frequencies in one mosaic would mix their amplitudes.
		offset: sonar position re. the reference point (x forward, y starboard, z down). When given, it is used for every
		channel; otherwise each channel's offset in the file's installation parameters, or zeros if it has none.
		apply_layback: put the sonar behind the reference point by the layback recorded with each ping; turn it off when
		the file positions are already those of the towfish."""
		offset = MbesReader.checked_offset(offset)
		filename_components = os.path.splitext(filename)

		ext = filename_components[1].lower()

		if ext == '.xtf':
			reader = XtfReader()
		else:
			raise ValueError(f"No sidescan reader for file extension {filename_components[1]}\n")

		# Read file
		reader.read(filename)

		sys.stderr.write(f"{len(reader.positions)} positions\n")
		sys.stderr.write(f"{len(reader.attitudes)} attitudes\n")
		sys.stderr.write(f"{len(reader.sidescan_data)} sidescan channel pings\n")

		#If SBET is given, use that as a position source instead
		if sbet_filename and reader.sidescan_data:
			t_start = min(p.timestamp for p in reader.sidescan_data)
			t_end = max(p.timestamp for p in reader.sidescan_data)
			reader.positions = MbesReader.read_sbet_positions(sbet_filename, t_start, t_end)
			sys.stderr.write(f"{len(reader.positions)} positions from SBET {sbet_filename}\n")

		if not reader.positions or not reader.attitudes or not reader.sidescan_data:
			# Not enough data to georeference
			sys.stderr.write("Not enough data to georeference\n")
			return []

		# Channels: one port and one starboard unless given
		sides = {}
		for p in reader.sidescan_data:
			sides.setdefault(p.channel, p.side)
		if channels is None:
			channels = [min(c for c in sides if sides[c] == side) for side in (-1, 1) if side in sides.values()]
		pings = [p for p in reader.sidescan_data if p.channel in channels]
		if not pings:
			sys.stderr.write(f"No data in channels {sorted(channels)}, the sidescan channels are {sorted(sides)}\n")
			return []
		sys.stderr.write(f"Channels {sorted(channels)} of {sorted(sides)} (port: " + ", ".join(str(c) for c in sorted(sides) if sides[c] < 0) + ")\n")

		# Sonar offset re. reference point: use the installation parameters unless given explicitly
		offsets = {}
		for channel in sorted(set(channels) & set(sides)):
			channel_offset = offset if offset is not None else reader.get_sidescan_offset(channel)
			offsets[channel] = np.zeros(3) if channel_offset is None else np.asarray(channel_offset, dtype=float)
			sys.stderr.write(f"Channel {channel} offset (x forward, y starboard, z down): {offsets[channel]}\n")

		if apply_layback and any(p.layback > 0.0 for p in pings):
			sys.stderr.write(f"Layback up to {max(p.layback for p in pings):.1f} m applied\n")
		if any(not p.is_ground_range and not p.altitude > 0.0 for p in pings):
			sys.stderr.write(f"{sum(not p.is_ground_range and not p.altitude > 0.0 for p in pings)} pings without an altitude: slant ranges used as ground ranges\n")

		reader.positions.sort(key=lambda x: x.timestamp)
		reader.attitudes.sort(key=lambda x: x.timestamp)
		pings.sort(key=lambda x: (x.timestamp, x.channel))

		# Interpolate attitudes and positions around pings
		attitude_index = 0
		position_index = 0
		n_att = len(reader.attitudes)
		n_pos = len(reader.positions)
		skipped = 0

		georeferenced_pings = []

		for ping in pings:
			t = ping.timestamp

			while attitude_index + 1 < n_att and reader.attitudes[attitude_index + 1].timestamp < t:
				attitude_index += 1

			# No more attitudes available
			if attitude_index >= n_att - 1:
				break

			while position_index + 1 < n_pos and reader.positions[position_index + 1].timestamp < t:
				position_index += 1

			# No more positions available
			if position_index >= n_pos - 1:
				break

			# No position or attitude earlier than the ping, so discard it
			if reader.positions[position_index].timestamp > t or reader.attitudes[attitude_index].timestamp > t:
				continue

			try:
				interpolated_attitude = Interpolator.interpolate_attitude(reader.attitudes[attitude_index], reader.attitudes[attitude_index + 1], t)
				interpolated_position = Interpolator.interpolate_position(reader.positions[position_index], reader.positions[position_index + 1], t)
			except InterpolationError as e:
				skipped += 1
				continue

			latitude, longitude = self.sonar_position(interpolated_position, interpolated_attitude, offsets[ping.channel], ping.layback if apply_layback else 0.0)
			georeferenced_pings.append(GeoreferencedSideScanPing(ping, latitude, longitude, interpolated_attitude.heading))

		if skipped:
			sys.stderr.write(f"Skipped {skipped} pings that could not be interpolated\n")
		sys.stderr.write(f"{len(georeferenced_pings)} of {len(pings)} channel pings georeferenced\n")

		return georeferenced_pings

	def write_geotiff(self, georeferenced_pings, tiff_filename, resolution=None, max_cells=DEFAULT_MAX_CELLS):
		"""Mosaic georeferenced pings into a single band float32 GeoTIFF in EPSG:4326 (WGS84 latitude/longitude, degrees):
		the mean echo amplitude of each pixel, nan where there is no data. resolution is the pixel size in meters, at the
		centre latitude so pixels are square on the ground; by default the along-track spacing of the pings.
		Returns the resolution used, or None when there was nothing to write."""

		# Extent of the swaths, and the pings of each channel in time order
		lat_min = lon_min = math.inf
		lat_max = lon_max = -math.inf
		by_channel = {}
		sample_spacing = []
		for g in georeferenced_pings:
			ground = self.ground_ranges(g.ping)
			if not np.isfinite(ground).any():
				continue	# altitude above the slant range: only water column
			far = float(np.nanmax(ground))
			lat, lon = offset_latlon(g.latitude, g.longitude, np.array([0.0, -g.ping.side * far * math.sin(g.heading)]),
			                         np.array([0.0, g.ping.side * far * math.cos(g.heading)]))
			lat_min, lat_max = min(lat_min, lat.min()), max(lat_max, lat.max())
			lon_min, lon_max = min(lon_min, lon.min()), max(lon_max, lon.max())
			by_channel.setdefault(g.ping.channel, []).append(g)
			sample_spacing.append(far / len(g.ping.samples))

		if not by_channel:
			sys.stderr.write("No seabed samples to mosaic\n")
			return None

		latitude_centre = (lat_min + lat_max) / 2
		meridian_radius, normal_radius = radii_of_curvature(latitude_centre)

		# Default resolution: the median distance between consecutive pings, at least the across-track sample spacing
		if resolution is None:
			spacing = []
			for channel_pings in by_channel.values():
				lat = np.array([g.latitude for g in channel_pings])
				lon = np.array([g.longitude for g in channel_pings])
				spacing.append(np.hypot(np.diff(lat) * meridian_radius, np.diff(lon) * normal_radius * math.cos(latitude_centre)))
			spacing = np.concatenate(spacing)
			spacing = spacing[spacing > 0.0]
			resolution = max(float(np.median(spacing)) if len(spacing) else 0.0, float(np.median(sample_spacing)))

		# Mosaic grid, padded by a pixel; coarsened when too large
		while True:
			dlat = math.degrees(resolution / meridian_radius)
			dlon = math.degrees(resolution / (normal_radius * math.cos(latitude_centre)))
			west, north = math.degrees(lon_min) - dlon, math.degrees(lat_max) + dlat
			n_cols = math.ceil((math.degrees(lon_max) + dlon - west) / dlon)
			n_rows = math.ceil((north - math.degrees(lat_min) + dlat) / dlat)
			if n_cols * n_rows <= max_cells:
				break
			coarser = resolution * math.sqrt(n_cols * n_rows / max_cells) * 1.01
			sys.stderr.write(f"A {resolution:.3f} m mosaic would be {n_cols} x {n_rows} pixels: using {coarser:.3f} m\n")
			resolution = coarser

		sums = np.zeros(n_rows * n_cols, dtype=np.float32)
		counts = np.zeros(n_rows * n_cols, dtype=np.uint32)
		buffer = []

		def flush():
			if not buffer:
				return
			cols, rows, values = (np.concatenate(a) for a in zip(*buffer))
			buffer.clear()
			col = np.floor(cols).astype(np.int64)
			row = np.floor(rows).astype(np.int64)
			inside = (col >= 0) & (col < n_cols) & (row >= 0) & (row < n_rows) & np.isfinite(values)
			cells, index = np.unique(row[inside] * n_cols + col[inside], return_inverse=True)
			sums[cells] += np.bincount(index, weights=values[inside]).astype(np.float32)
			counts[cells] += np.bincount(index).astype(np.uint32)

		# Each ping is resampled every half pixel across-track; lines are interpolated between consecutive pings of a
		# channel so they are at most half a pixel apart too, unless the pings are too far apart in time or space
		step = resolution / 2
		pending = 0
		for channel, channel_pings in sorted(by_channel.items()):
			times = np.array([g.ping.timestamp for g in channel_pings])
			intervals = np.diff(times)
			intervals = intervals[intervals > 0]
			max_gap = MAX_PING_GAP * float(np.median(intervals)) if len(intervals) else 0.0

			previous = None
			for g in channel_pings:
				ground = self.ground_ranges(g.ping)
				valid = np.isfinite(ground)
				if not valid.any():
					previous = None
					continue
				first, values = self.resample(ground[valid], g.ping.samples[valid], step)
				distance = (first + np.arange(len(values)) + 0.5) * step
				lat, lon = offset_latlon(g.latitude, g.longitude, -g.ping.side * distance * math.sin(g.heading),
				                         g.ping.side * distance * math.cos(g.heading))
				line = (g.ping.timestamp, first, (np.degrees(lon) - west) / dlon, (north - np.degrees(lat)) / dlat, values)
				buffer.append(line[2:])
				pending += len(values)

				if previous is not None and 0 < line[0] - previous[0] <= max_gap:
					# Bins that both pings have
					start, end = max(first, previous[1]), min(first + len(values), previous[1] + len(previous[4]))
					if start < end:
						a = [x[start - previous[1] : end - previous[1]] for x in previous[2:]]
						b = [x[start - first : end - first] for x in line[2:]]
						n = math.ceil(2 * float(np.max(np.hypot(b[0] - a[0], b[1] - a[1]))))
						if 1 < n <= MAX_FILL_LINES:
							t = (np.arange(1, n) / n)[:, None]
							buffer.append(tuple((x + t * (y - x)).ravel() for x, y in zip(a, b)))
							pending += (n - 1) * (end - start)
				previous = line

				if pending >= FLUSH_POINTS:
					flush()
					pending = 0
		flush()

		# Mean amplitude, nan where there is no data
		filled = counts > 0
		sums[~filled] = np.nan
		sums[filled] /= counts[filled]
		mosaic = sums.reshape(n_rows, n_cols)

		with rasterio.open(tiff_filename, "w", driver="GTiff", width=n_cols, height=n_rows, count=1, dtype="float32",
		                   crs="EPSG:4326", transform=from_origin(west, north, dlon, dlat), nodata=np.nan,
		                   compress="deflate", tiled=True, BIGTIFF="IF_SAFER") as tiff:
			tiff.write(mosaic, 1)
			tiff.set_band_description(1, "sidescan amplitude")

		sys.stderr.write(f"{n_cols} x {n_rows} pixels of {resolution:.3f} m ({dlon:.3g} x {dlat:.3g} degrees), "
		                 f"{100.0 * filled.mean():.0f}% with data, written to {tiff_filename}\n")
		return resolution

def main(argv=None):
	parser = argparse.ArgumentParser(description="Georeference a sidescan sonar file into a GeoTIFF mosaic in EPSG:4326")
	parser.add_argument("sonar_file", help="sidescan sonar file (.xtf)")
	parser.add_argument("tiff_file", nargs="?", default=None, help="output GeoTIFF (default: the sonar file name with .tif)")
	parser.add_argument("--resolution", type=float, default=None, metavar="METERS",
		help="pixel size in meters (default: the along-track ping spacing)")
	parser.add_argument("--channels", type=int, nargs="+", default=None, metavar="CHANNEL",
		help="sonar channels to mosaic (default: the first port and the first starboard channel)")
	parser.add_argument("--sbet", metavar="SBET_FILE", default=None,
		help="SBET trajectory (GPS time of week) whose positions replace those of the sonar file")
	parser.add_argument("--no-layback", action="store_true",
		help="do not move the sonar behind the positions by the recorded layback (positions already of the towfish)")
	parser.add_argument("--offset", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None,
		help="sonar position re. the positions, in metres: x forward, y starboard, z down, for every channel. "
		     "Default: each channel's, from the installation parameters in the sonar file")
	args = parser.parse_args(argv)

	try:
		offset = MbesReader.checked_offset(args.offset)
	except ValueError as e:
		parser.error(str(e))

	r = SideScanReader()
	pings = r.read(args.sonar_file, channels=args.channels, offset=offset, sbet_filename=args.sbet, apply_layback=not args.no_layback)

	if pings:
		r.write_geotiff(pings, args.tiff_file or os.path.splitext(args.sonar_file)[0] + ".tif", resolution=args.resolution)

if __name__ == "__main__":
	main()
