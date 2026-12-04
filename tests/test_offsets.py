"""Offsets and lever arms in the BaseReader subclasses (KmallReader, S7kReader, AllReader, XtfReader, HsxReader), and
how Georeferencing, MbesReader and SideScanReader apply them.

Frame: the vessel coordinate system (VCS), x forward, y starboard, z down, in metres. get_offset() is the sonar position
re. the positions the reader produces: Georeferencing rotates it by the attitude and adds it to them.

The expected values come from the format specifications (doc/ and the XTF specification), not from the readers:
  .kmall  #IIP TRAI_TX1 / TRAI_RX1 X, Y, Z are in the VCS. #SPO positions are "corrected for position system
          installation parameters", i.e. at the reference point, so the POSI_n offsets must not be applied again.
  .all    Installation datagram S0-S3 X (along), Y (athwart), Z (vertical); which is the TX, the RX or the head is
          given by STC (Table 45 note 26). Beam data are given re. "the horizontal location of the active positioning
          system's antenna": the P datagram positions are those of the antenna, so the sonar offset re. the positions
          is the sonar lever arm minus the active position system (APS) lever arm.
  .s7k    7030 and 1020 offsets have X starboard, Y forward, Z up (7k DFD 2.2). The sonar reference point is the
          centre of the RX in X and Z and of the TX in Y (7k DFD 2.4).
  .xtf    CHANINFO Offset and file header NavOffset: X starboard, Y forward, Z down. Navigation packets (42, 107) are
          positions of the navigation system, at NavOffset.
  .hsx    OF2: starboard, forward, down, in work units. POS records are antenna positions (OF2 offset 0).

Synthetic files are written from the specification tables, so the struct layouts here are independent of the readers'.

Run from the repository root: python -m pytest tests/test_offsets.py
"""

import contextlib
import datetime
import io
import math
import os
import struct
import tempfile
import unittest
from unittest import mock

import numpy as np

from hydrography.Attitude import Attitude
from hydrography.Position import Position
from hydrography.Ping import Ping
from hydrography.Georeferencing import Georeferencing
from hydrography.MbesReader import MbesReader, main
from hydrography.SideScanReader import SideScanReader, main as sidescan_main
from hydrography.KmallReader import KmallReader
from hydrography.S7kReader import S7kReader
from hydrography.AllReader import AllReader
from hydrography.XtfReader import XtfReader
from hydrography.HsxReader import HsxReader

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
KMALL_FILE   = os.path.join(DATA, "kmall", "0006_20200917_015203_LowResPhase_subset.kmall")
ALL_FILE     = os.path.join(DATA, "kongsberg_all", "0008_20160909_135801_Panopee.all")
S7K_SAUCIER  = os.path.join(DATA, "s7k", "20141016_150519_FJ-Saucier.s7k")
S7K_SEABAT   = os.path.join(DATA, "s7k", "20170529_111841_Seabat.s7k")
S7K_DENEB    = os.path.join(DATA, "s7k", "20170529_111858_VWFS Deneb_PDS.s7k")
XTF_MBES     = os.path.join(DATA, "xtf", "0008_20160909_EM2040C_MIBAC - 0001.xtf")
XTF_SIDESCAN = os.path.join(DATA, "xtf", "plane-sidescan2d.xtf")

# Installation offsets of the test files (VCS), read from the raw bytes and mapped by the specifications
EXPECTED_FILE_OFFSETS = {
	KMALL_FILE:  (KmallReader, [3.017, 0.000, 0.023]),		# #IIP TRAI_TX1 X, TRAI_RX1 Y and Z
	ALL_FILE:    (AllReader,   [-0.192, 0.092, 1.331]),		# STC=1: S1 (sonar head) X, Y, Z; APS=0: P1 X, Y, Z = 0
	S7K_DENEB:   (S7kReader,   [-2.590, -1.904, 4.300]),		# 7030: TX Y, RX X, -RX Z
	S7K_SAUCIER: (S7kReader,   [0.000, 0.000, 0.000]),		# 7030: TX Y = 0, RX X = 0, RX Z = 0
	S7K_SEABAT:  (S7kReader,   None),						# neither 1020 nor 7030
	XTF_MBES:    (XtfReader,   [0.004, 0.040, -0.006]),		# bathymetry CHANINFO OffsetY, OffsetX, OffsetZ; NavOffset 0
}


# ---------------------------------------------------------------------------------------------------------------------
# Geometry, written independently of the library
# ---------------------------------------------------------------------------------------------------------------------
WGS84_A  = 6378137.0
WGS84_E2 = 6.69437999014e-3

def geodetic_to_ecef(latitude, longitude, height):
	n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * math.sin(latitude) ** 2)
	return np.array([(n + height) * math.cos(latitude) * math.cos(longitude),
	                 (n + height) * math.cos(latitude) * math.sin(longitude),
	                 (n * (1.0 - WGS84_E2) + height) * math.sin(latitude)])

def ecef_to_ned(latitude, longitude):
	"""Rotation from ECEF to the local north, east, down frame."""
	sl, cl = math.sin(latitude), math.cos(latitude)
	so, co = math.sin(longitude), math.cos(longitude)
	return np.array([[-sl * co, -sl * so,  cl],
	                 [-so,       co,       0.0],
	                 [-cl * co, -cl * so, -sl]])

def vessel_to_ned(roll, pitch, heading):
	"""Rz(heading) Ry(pitch) Rx(roll): roll positive port side up, pitch positive bow up, heading clockwise from north."""
	cr, sr = math.cos(roll), math.sin(roll)
	cp, sp = math.cos(pitch), math.sin(pitch)
	ch, sh = math.cos(heading), math.sin(heading)
	rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
	ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
	rz = np.array([[ch, -sh, 0.0], [sh, ch, 0.0], [0.0, 0.0, 1.0]])
	return rz @ ry @ rx

def local_ned(position, ecef_point):
	"""An ECEF point re. a Position, in its north, east, down frame."""
	origin = geodetic_to_ecef(position.latitude, position.longitude, position.ellipsoidal_height)
	return ecef_to_ned(position.latitude, position.longitude) @ (np.asarray(ecef_point) - origin)

def surface_frame(position, attitude, ecef_point):
	"""An ECEF point re. a Position in the Kongsberg surface coordinate system: x along the heading, y to starboard
	(both horizontal), z down."""
	north, east, down = local_ned(position, ecef_point)
	ch, sh = math.cos(attitude.heading), math.sin(attitude.heading)
	return np.array([ch * north + sh * east, -sh * north + ch * east, down])

def north_east(origin, latitude, longitude):
	"""Metres north and east of a Position on its tangent plane (WGS84 radii of curvature)."""
	w = math.sqrt(1.0 - WGS84_E2 * math.sin(origin.latitude) ** 2)
	return np.array([(latitude - origin.latitude) * WGS84_A * (1.0 - WGS84_E2) / w ** 3,
	                 (longitude - origin.longitude) * WGS84_A / w * math.cos(origin.latitude)])


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic files
# ---------------------------------------------------------------------------------------------------------------------

# KMALL (EMdgmFormat.h)
KMALL_HEADER = struct.Struct("<I4sBBHII")	# numBytesDgm, dgmType, dgmVersion, systemID, echoSounderID, time_sec, time_nanosec

def kmall_datagram(kind, body, time_sec=1705320000):
	size = KMALL_HEADER.size + len(body) + 4	# header, body and a trailing copy of the size
	return KMALL_HEADER.pack(size, kind, 0, 0, 0, time_sec, 0) + body + struct.pack("<I", size)

def kmall_installation(sensors):
	"""#IIP datagram. sensors: {"TRAI_TX1": {"X": 3.0, ...}, ...}, written like K-Controller does ("NAME:K=V;K=V,")."""
	text = "OSCV:Empty,EMXV:EM2040,\nSYSTEM:EM 2040 - Single Tx single Rx,"
	text += ",".join(f"{name}:" + ";".join(f"{k}={v}" for k, v in fields.items()) for name, fields in sensors.items()) + ",\n"
	return kmall_datagram(b"#IIP", struct.pack("<HHH", 6, 0, 0) + text.encode("ascii") + b"\0")

def kmall_runtime_parameters():
	"""#IOP datagram, for a file without installation parameters."""
	return kmall_datagram(b"#IOP", struct.pack("<HHH", 6, 0, 0) + b"Depth settings: Auto\0")

# S7K (7k DFD v2.41)
S7K_DRF = struct.Struct("<HHIIIIHHfBBHIIHHIHHIII")	# Table 5, with the 7KTIME of Table 3 inlined

def s7k_record(record_type, body):
	size = S7K_DRF.size + len(body) + 4
	frame = S7K_DRF.pack(5, S7K_DRF.size - 4, 0x0000FFFF, size, 0, 0,	# version, offset to the RTH (from the sync pattern), sync, size, no optional data
	                     2024, 15, 0.0, 12, 0,							# 7KTIME
	                     1, record_type, 7125, 0, 0, 0,					# record version, type, device, reserved, system enumerator, reserved
	                     1, 0, 0, 0, 0)									# flags (checksum valid), reserved, reserved, not fragmented
	data = frame + body
	return data + struct.pack("<I", sum(data) & 0xFFFFFFFF)

def s7k_installation_identifiers(vrp_to_srp):
	"""1020 record data (Table 33). vrp_to_srp: (X starboard, Y forward, Z up)."""
	return (struct.pack("<5I", 7125, 1, 1, 0, 0)
	        + struct.pack("<4f3f3f", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)	# TX size, SRP to TX, TX angles
	        + struct.pack("<4f3f3f", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)	# RX size, SRP to RX, RX angles
	        + struct.pack("<f3fI", 400000.0, *vrp_to_srp, 0) + bytes(44))				# frequency, VRP to SRP, cable length, reserved

def s7k_installation_parameters(transmit, receive, position_sensor=(0.0, 0.0, 0.0)):
	"""7030 record data (Table 71). Offsets are (X starboard, Y forward, Z up)."""
	version = lambda text: struct.pack("<H128s", len(text), text)
	return (struct.pack("<f", 400000.0) + version(b"1.0") + version(b"1.0") + version(b"1.0") + version(b"5")
	        + struct.pack("<6f", *transmit, 0.0, 0.0, 0.0) + struct.pack("<6f", *receive, 0.0, 0.0, 0.0)
	        + struct.pack("<6fH", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)		# motion sensor offsets, calibration, time delay
	        + struct.pack("<3fH", *position_sensor, 0)					# position sensor offsets, time delay
	        + struct.pack("<f", 0.0))									# water line vertical offset

def s7k_file_header():
	"""7200 record, for a file without installation records (not read by S7kReader)."""
	return s7k_record(7200, bytes(16))

# .all (EM datagram formats 850-160692/W)
def all_datagram(kind, data, em_model=2040):
	"""Length, STX, header, data, a spare byte for an even length, ETX and the checksum of the bytes between STX and ETX."""
	payload = struct.pack("<BBHIIHH", 0x02, ord(kind), em_model, 20240115, 43200000, 0, 100) + data
	if (len(payload) + 3) % 2:
		payload += b"\0"
	payload += b"\x03"
	payload += struct.pack("<H", sum(payload[1:-1]) & 0xFFFF)
	return struct.pack("<I", len(payload)) + payload

def all_installation(parameters, em_model=2040):
	"""Installation parameters (Table 45): secondary serial number and "XXX=value," ASCII fields."""
	text = ",".join(f"{k}={v}" for k, v in parameters.items()) + ",\0"
	return all_datagram("I", struct.pack("<H", 0) + text.encode("ascii"), em_model)

def all_height():
	"""Height datagram, for a file without installation parameters (not read by AllReader)."""
	return all_datagram("h", struct.pack("<iB", 0, 0) + bytes(3))

# XTF (Rev. 41)
XTF_FILE_HEADER = struct.Struct("<BB8s8s16sH64s64sHHHBBHBBHf12s10si12f")	# XTFFILEHEADER up to the CHANINFO array
XTF_CHANINFO    = struct.Struct("<BBHHHI16s11fHB53s")
XTF_NAVIGATION  = struct.Struct("<HB7sIHBBBBBIIIdddB6s")				# XTFHEADERNAVIGATION (type 42)
XTF_PORT, XTF_STBD, XTF_BATHY = 1, 2, 3

def xtf_file(channels, nav_offset=(0.0, 0.0, 0.0), navigation=()):
	"""channels: [(TypeOfChannel, (OffsetX starboard, OffsetY forward, OffsetZ down))], sonar channels first.
	nav_offset: (NavOffsetX starboard, NavOffsetY forward, NavOffsetZ down). navigation: [(Unix seconds, lat, lon)]."""
	n_bathy = sum(1 for kind, _ in channels if kind == XTF_BATHY)
	(nx, ny, nz) = nav_offset
	data = XTF_FILE_HEADER.pack(123, 1, b"test", b"1.0", b"test", 0, b"", b"", 3, len(channels) - n_bathy, n_bathy,
	                            0, 0, 0, 0, 0, 0, 0.0, b"", b"", 0,
	                            0.0, 0.0, ny, nx, nz, 0.0,		# OriginY, OriginX, NavOffsetY, NavOffsetX, NavOffsetZ, NavOffsetYaw
	                            0.0, 0.0, 0.0, 0.0, 0.0, 0.0)		# MRU offsets
	for number, (kind, (ox, oy, oz)) in enumerate(channels):
		data += XTF_CHANINFO.pack(kind, number, 1, 0, 2, 0, b"", 1.0, 400.0, 0.0, 0.0, 1.0, ox, oy, oz, 0.0, 0.0, 0.0, 0, 3, b"")
	data += bytes(-len(data) % 1024)
	for (epoch_s, latitude, longitude) in navigation:
		data += XTF_NAVIGATION.pack(0xFACE, 42, b"", XTF_NAVIGATION.size, 2024, 1, 15, 12, 0, 0, 0, epoch_s, 0, latitude, longitude, 0.0, 0, b"")
	return data

XTF_PING_HEADER = struct.Struct("<HBBHHHIHBBBBBBHIIffI21fddHHBBBBffddHHHH10fIfIBBBBhhBIB6s")	# XTFPINGHEADER, 256 bytes
XTF_PING_HEADER_FIELDS = (
	"MagicNumber", "HeaderType", "SubChannelNumber", "NumChansToFollow", "Reserved1a", "Reserved1b", "NumBytesThisRecord",
	"Year", "Month", "Day", "Hour", "Minute", "Second", "HSeconds", "JulianDay", "EventNumber", "PingNumber",
	"SoundVelocity", "OceanTide", "Reserved2", "ConductivityFreq", "TemperatureFreq", "PressureFreq", "PressureTemp",
	"Conductivity", "WaterTemperature", "Pressure", "ComputedSoundVelocity", "MagX", "MagY", "MagZ",
	"AuxVal1", "AuxVal2", "AuxVal3", "AuxVal4", "AuxVal5", "AuxVal6", "SpeedLog", "Turbidity", "ShipSpeed", "ShipGyro",
	"ShipYcoordinate", "ShipXcoordinate", "ShipAltitude", "ShipDepth",
	"FixTimeHour", "FixTimeMinute", "FixTimeSecond", "FixTimeHsecond", "SensorSpeed", "KP",
	"SensorYcoordinate", "SensorXcoordinate", "SonarStatus", "RangeToFish", "BearingToFish", "CableOut",
	"Layback", "CableTension", "SensorDepth", "SensorPrimaryAltitude", "SensorAuxAltitude",
	"SensorPitch", "SensorRoll", "SensorHeading", "Heave", "Yaw", "AttitudeTimeTag", "DOT", "NavFixMilliseconds",
	"ComputerClockHour", "ComputerClockMinute", "ComputerClockSecond", "ComputerClockHsec",
	"FishPositionDeltaX", "FishPositionDeltaY", "FishPositionErrorCode", "OptionalOffset", "CableOutHundredths", "ReservedSpace2")
XTF_PING_CHAN_HEADER = struct.Struct("<HHfffffHHHHHIHBBIHfBBfh4s")	# XTFPINGCHANHEADER, 64 bytes

def xtf_sidescan_ping(second, latitude, longitude, heading, num_channels=2, num_samples=100):
	"""Sonar packet (type 0): a ping header with the sensor position (degrees) and heading, then for each channel a
	channel header and its 16-bit samples, 50 m of slant range at 10 m altitude."""
	fields = dict.fromkeys(XTF_PING_HEADER_FIELDS, 0)
	fields.update(MagicNumber=0xFACE, NumChansToFollow=num_channels,
	              NumBytesThisRecord=XTF_PING_HEADER.size + num_channels * (XTF_PING_CHAN_HEADER.size + 2 * num_samples),
	              Year=2024, Month=1, Day=15, Hour=12, Second=second, PingNumber=second, SoundVelocity=750.0,
	              SensorYcoordinate=latitude, SensorXcoordinate=longitude, SensorPrimaryAltitude=10.0,
	              SensorHeading=heading, ReservedSpace2=b"")
	data = XTF_PING_HEADER.pack(*(fields[name] for name in XTF_PING_HEADER_FIELDS))
	for channel in range(num_channels):
		data += XTF_PING_CHAN_HEADER.pack(channel, 0, 50.0, 0.0, 0.0, 0.0, 0.0, 0, 400, 0, 0, 0, 0, 0, 0, 0, num_samples,
		                                  0, 0.0, 0, 0, 0.0, 0, b"")
		data += struct.pack(f"<{num_samples}H", *([100] * num_samples))
	return data

# A stationary vessel heading 30 degrees, whose port and starboard sonars have different CHANINFO offsets
SIDESCAN_LATITUDE, SIDESCAN_LONGITUDE, SIDESCAN_HEADING = 47.5, -70.5, 30.0
SIDESCAN_CHANNELS = [(XTF_PORT, (-1.0, -5.0, 2.0)), (XTF_STBD, (1.5, -5.0, 2.0))]	# OffsetX starboard, OffsetY forward, OffsetZ down
SIDESCAN_CHANNEL_OFFSETS = {0: [-5.0, -1.0, 2.0], 1: [-5.0, 1.5, 2.0]}				# the same in the VCS

def xtf_sidescan_file():
	"""An XTF file of five pings of that vessel."""
	pings = b"".join(xtf_sidescan_ping(second, SIDESCAN_LATITUDE, SIDESCAN_LONGITUDE, SIDESCAN_HEADING) for second in range(5))
	return xtf_file(SIDESCAN_CHANNELS) + pings

# HSX (HYPACK "HSX Format", version 7). Devices: 0 = GPS, 1 = MRU, 2 = gyro, 3 = multibeam.
HSX_SURVEY = """POS 0 60.000 304800.00 5300000.00
POS 0 62.000 304800.00 5300000.00
HCP 1 60.000 0.00 10.00 -5.00
HCP 1 61.000 0.00 10.00 -5.00
HCP 1 62.000 0.00 10.00 -5.00
GYR 2 60.000 30.00
GYR 2 61.000 30.00
GYR 2 62.000 30.00
RMB 3 61.000 1 0 81 3 1500.00 1
10.00 12.00 15.00
0.00 20.00 -30.00
"""
HSX_RANGES = [10.0, 12.0, 15.0]				# RMB slant ranges, m
HSX_BEAM_ROLLS = [0.0, 20.0, -30.0]			# RMB beam roll angles (TSS: positive moves the beam to port), degrees
HSX_ATTITUDE = (10.0, -5.0, 30.0)			# HCP roll, pitch and GYR heading, degrees

def hsx_file(offsets, work_units=0, records=HSX_SURVEY):
	"""offsets: {(device, offset number): (starboard, forward, down)}, written as OF2 records."""
	lines = ["FTP NEW 2", "HSX 7", "TND 00:01:00 01/15/24",
	         'DEV 0 32 "GPS"', 'DEV 1 512 "MRU"', 'DEV 2 4 "Gyro"', 'DEV 3 0 "Multibeam"',
	         f"HSP 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 {work_units} 0", "PRI 0",
	         'INF "surveyor" "boat" "project" "area" 0.00 0.00 1500.00']
	for (device, number), (starboard, forward, down) in offsets.items():
		lines.append(f"OF2 {device} {number} {starboard} {forward} {down} 0.00 0.00 0.00 0.000")
	lines += ["MBI 3 1 0 81 3 0 0.0 0.0", "EOH"]
	return "\n".join(lines) + "\n" + records


# ---------------------------------------------------------------------------------------------------------------------
# Manufacturer sounding positions, as an independent check of the georeferenced soundings
# ---------------------------------------------------------------------------------------------------------------------
def kmall_reference_point_soundings(path):
	"""Kongsberg's own soundings from the #MRZ datagrams: x_reRefPoint_m, y_reRefPoint_m, z_reRefPoint_m (surface
	coordinate system, re. the vessel reference point), by (ping time in microseconds, soundingIndex). Normal
	detections only. Offsets are from EMdgmMRZ_pingInfo_def and EMdgmMRZ_sounding_def in EMdgmFormat.h."""
	with open(path, "rb") as f:
		data = f.read()
	soundings = {}
	offset = 0
	while offset + KMALL_HEADER.size <= len(data):
		(size, kind, _, _, _, time_sec, time_nanosec) = KMALL_HEADER.unpack_from(data, offset)
		if kind == b"#MRZ":
			p = offset + KMALL_HEADER.size + 4						# after the header and partition
			p += struct.unpack_from("<H", data, p)[0]				# common part: numBytesCmnPart
			(num_tx_sectors, bytes_per_tx_sector) = struct.unpack_from("<HH", data, p + 92)
			p += struct.unpack_from("<H", data, p)[0] + num_tx_sectors * bytes_per_tx_sector	# ping info, TX sectors
			(rx_info_bytes, max_main, _, bytes_per_sounding) = struct.unpack_from("<HHHH", data, p)
			(extra, classes, bytes_per_class) = struct.unpack_from("<HHH", data, p + 26)
			p += rx_info_bytes + classes * bytes_per_class
			epoch_us = time_sec * 1000000 + time_nanosec // 1000
			for _ in range(max_main + extra):
				(index,) = struct.unpack_from("<H", data, p)
				(z, y, x) = struct.unpack_from("<3f", data, p + 96)
				if data[p + 3] == 0:								# detectionType 0: normal detection
					soundings[(epoch_us, index)] = np.array([x, y, z])
				p += bytes_per_sounding
		offset += size
	return soundings

def all_xyz88_soundings(path):
	"""Kongsberg's own soundings from the XYZ 88 datagrams: along-track x and across-track y re. the active positioning
	system's antenna, and depth re. the water line (depth re. the transmit transducer plus the transducer depth), by
	(ping time in microseconds, beam number). Valid detections only."""
	with open(path, "rb") as f:
		data = f.read()
	soundings = {}
	offset = 0
	while offset + 20 <= len(data):
		(num_bytes, stx, kind, model, date, time_ms, counter, serial) = struct.unpack_from("<IBBHIIHH", data, offset)
		if stx != 0x02:
			break
		if kind == ord("X"):
			d = offset + 20
			(heading, sound_speed, transducer_depth, num_beams) = struct.unpack_from("<HHfH", data, d)
			day = (datetime.date(date // 10000, date // 100 % 100, date % 100) - datetime.date(1970, 1, 1)).days
			epoch_us = day * 86400000000 + time_ms * 1000
			for beam in range(num_beams):
				(z, y, x, _, _, _, detection_info) = struct.unpack_from("<fffHBbB", data, d + 20 + 20 * beam)
				if not detection_info & 0x80:
					soundings[(epoch_us, beam)] = np.array([x, y, z + transducer_depth])
		offset += 4 + num_bytes
	return soundings


# ---------------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def quiet():
	with contextlib.redirect_stderr(io.StringIO()):
		yield

def read(reader, path):
	with quiet():
		reader.read(path)
	return reader

def georeference(path, hook=None, **kwargs):
	"""MbesReader().read(path, **kwargs), and the distinct offsets Georeferencing.compute_ecef was called with.
	hook(position, attitude, ping, ecef_point) is called for each sounding."""
	offsets = set()
	compute_ecef = Georeferencing.compute_ecef
	def spy(p, a, d, svp, offset, boresight):
		point = compute_ecef(p, a, d, svp, offset, boresight)
		offsets.add(tuple(round(float(v), 6) for v in offset))
		if hook is not None:
			hook(p, a, d, point)
		return point
	with mock.patch.object(Georeferencing, "compute_ecef", staticmethod(spy)), quiet():
		points = MbesReader().read(path, **kwargs)
	return points, offsets

class OffsetTestCase(unittest.TestCase):
	def setUp(self):
		self._tmp = tempfile.TemporaryDirectory()
		self.addCleanup(self._tmp.cleanup)

	def write(self, name, content):
		path = os.path.join(self._tmp.name, name)
		with open(path, "wb" if isinstance(content, bytes) else "w") as f:
			f.write(content)
		return path

	def assertOffset(self, actual, expected, what="offset"):
		self.assertIsNotNone(actual, f"{what} is None: the lever arm would be dropped (zeros used)")
		np.testing.assert_allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float), atol=1e-5,
		                           err_msg=f"{what} (x forward, y starboard, z down)")

	def assertNoOffset(self, actual, what="offset"):
		if actual is not None:
			np.testing.assert_allclose(np.asarray(actual, dtype=float), np.zeros(3), atol=1e-9,
			                           err_msg=f"{what}: expected none (None or zeros)")


# ---------------------------------------------------------------------------------------------------------------------
# Georeferencing
# ---------------------------------------------------------------------------------------------------------------------
class GeoreferencingLeverArmTest(OffsetTestCase):
	"""Georeferencing.compute_ecef: the position, plus the lever arm and the beam rotated by the attitude."""

	@staticmethod
	def displacement(offset, roll=0.0, pitch=0.0, heading=0.0, latitude=0.0, longitude=0.0, height=0.0, range_m=0.0, tilt=0.0, beam=0.0):
		"""Georeferenced point minus the position, in ECEF."""
		p = Position(0, latitude, longitude, height)
		a = Attitude(0, roll, pitch, heading)
		d = Ping(0, 0, 0, 0, 1500.0, 2.0 * range_m / 1500.0, tilt, beam)
		point = Georeferencing.compute_ecef(p, a, d, False, np.asarray(offset, dtype=float), np.identity(3))
		return point - geodetic_to_ecef(latitude, longitude, height)

	def ned(self, offset, **kwargs):
		latitude, longitude = kwargs.get("latitude", 0.0), kwargs.get("longitude", 0.0)
		return ecef_to_ned(latitude, longitude) @ self.displacement(offset, **kwargs)

	def test_axes_at_latitude_0_longitude_0(self):
		# Heading north, level. ECEF there: north = +Z, east = +Y, down = -X
		np.testing.assert_allclose(self.displacement([1.0, 0.0, 0.0]), [0.0, 0.0, 1.0], atol=1e-6, err_msg="forward should be north")
		np.testing.assert_allclose(self.displacement([0.0, 1.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-6, err_msg="starboard should be east")
		np.testing.assert_allclose(self.displacement([0.0, 0.0, 1.0]), [-1.0, 0.0, 0.0], atol=1e-6, err_msg="down should be down")

	def test_heading_east(self):
		h = math.radians(90.0)
		np.testing.assert_allclose(self.ned([1.0, 0.0, 0.0], heading=h), [0.0, 1.0, 0.0], atol=1e-6, err_msg="forward should be east")
		np.testing.assert_allclose(self.ned([0.0, 1.0, 0.0], heading=h), [-1.0, 0.0, 0.0], atol=1e-6, err_msg="starboard should be south")

	def test_positive_roll_lowers_starboard(self):
		r = math.radians(30.0)		# port side up
		np.testing.assert_allclose(self.ned([0.0, 1.0, 0.0], roll=r), [0.0, math.cos(r), math.sin(r)], atol=1e-6)

	def test_positive_pitch_raises_bow(self):
		p = math.radians(30.0)		# bow up
		np.testing.assert_allclose(self.ned([1.0, 0.0, 0.0], pitch=p), [math.cos(p), 0.0, -math.sin(p)], atol=1e-6)

	def test_any_attitude_and_position(self):
		rng = np.random.default_rng(1)
		for _ in range(50):
			offset = rng.uniform(-10.0, 10.0, 3)
			roll, pitch = rng.uniform(-0.4, 0.4, 2)
			heading = rng.uniform(0.0, 2.0 * math.pi)
			latitude, longitude = rng.uniform(-1.4, 1.4), rng.uniform(-math.pi, math.pi)
			np.testing.assert_allclose(self.ned(offset, roll=roll, pitch=pitch, heading=heading, latitude=latitude, longitude=longitude, height=30.0),
			                           vessel_to_ned(roll, pitch, heading) @ offset, atol=1e-6)

	def test_lever_arm_and_beam_add_up(self):
		offset = np.array([2.0, -1.0, 3.0])
		roll, pitch, heading = math.radians(5.0), math.radians(-3.0), math.radians(200.0)
		np.testing.assert_allclose(self.ned(offset, roll=roll, pitch=pitch, heading=heading, range_m=20.0),
		                           vessel_to_ned(roll, pitch, heading) @ (offset + [0.0, 0.0, 20.0]), atol=1e-6)

	def test_lever_arm_moves_soundings_rigidly(self):
		# Changing the lever arm by v moves every sounding by the rotated v: by |v|, whatever the beam
		rng = np.random.default_rng(2)
		for _ in range(50):
			o1, o2 = rng.uniform(-10.0, 10.0, (2, 3))
			kwargs = dict(roll=rng.uniform(-0.4, 0.4), pitch=rng.uniform(-0.4, 0.4), heading=rng.uniform(0.0, 6.28),
			              latitude=0.8, longitude=-1.2, range_m=rng.uniform(5.0, 200.0), tilt=rng.uniform(-0.1, 0.1), beam=rng.uniform(-1.2, 1.2))
			moved = self.displacement(o1, **kwargs) - self.displacement(o2, **kwargs)
			self.assertAlmostEqual(np.linalg.norm(moved), np.linalg.norm(o1 - o2), places=6)


# ---------------------------------------------------------------------------------------------------------------------
# Readers, on synthetic files
# ---------------------------------------------------------------------------------------------------------------------
TRAI_TX1 = {"N": 351, "X": 3.0, "Y": 0.1, "Z": 0.4, "R": 0.0, "P": 0.0, "H": 0.0}
TRAI_RX1 = {"N": 2074, "X": 2.7, "Y": -0.2, "Z": 0.5, "R": 0.0, "P": 0.0, "H": 0.0}

class KmallReaderOffsetTest(OffsetTestCase):

	def test_along_track_from_tx_across_and_vertical_from_rx(self):
		path = self.write("a.kmall", kmall_installation({"TRAI_TX1": TRAI_TX1, "TRAI_RX1": TRAI_RX1}))
		self.assertOffset(read(KmallReader(), path).get_offset(), [3.0, -0.2, 0.5])

	def test_position_system_offsets_are_not_applied(self):
		# #SPO positions are already corrected to the reference point: POSI_1 must not change the offset
		posi = {"X": -4.0, "Y": 0.5, "Z": -7.0, "D": 0.0, "G": "WGS84", "U": "ACTIVE"}
		path = self.write("a.kmall", kmall_installation({"TRAI_TX1": TRAI_TX1, "TRAI_RX1": TRAI_RX1, "POSI_1": posi}))
		self.assertOffset(read(KmallReader(), path).get_offset(), [3.0, -0.2, 0.5])

	def test_no_installation_parameters(self):
		path = self.write("a.kmall", kmall_runtime_parameters())
		self.assertNoOffset(read(KmallReader(), path).get_offset())

	def test_offset_not_kept_from_previous_file(self):
		# A reader used for several files, get_offset() called after each read as MbesReader does
		reader = read(KmallReader(), self.write("a.kmall", kmall_installation({"TRAI_TX1": TRAI_TX1, "TRAI_RX1": TRAI_RX1})))
		self.assertOffset(reader.get_offset(), [3.0, -0.2, 0.5], "offset of the first file")
		read(reader, self.write("b.kmall", kmall_runtime_parameters()))
		self.assertNoOffset(reader.get_offset(), "offset after reading a file without #IIP")


class S7kReaderOffsetTest(OffsetTestCase):
	# Different TX and RX positions, so the along-track (TX) and across-track and vertical (RX) choice is visible
	TRANSMIT = (0.3, 2.0, -1.0)		# X starboard, Y forward, Z up
	RECEIVE  = (-0.5, 1.8, -1.2)

	def test_installation_parameters_7030(self):
		path = self.write("a.s7k", s7k_record(7030, s7k_installation_parameters(self.TRANSMIT, self.RECEIVE)))
		self.assertOffset(read(S7kReader(), path).get_offset(), [2.0, -0.5, 1.2])

	def test_installation_identifiers_1020(self):
		path = self.write("a.s7k", s7k_record(1020, s7k_installation_identifiers((-0.5, 2.0, -1.2))))
		self.assertOffset(read(S7kReader(), path).get_offset(), [2.0, -0.5, 1.2])

	def test_7030_preferred_over_1020(self):
		path = self.write("a.s7k", s7k_record(1020, s7k_installation_identifiers((9.0, 9.0, 9.0)))
		                         + s7k_record(7030, s7k_installation_parameters(self.TRANSMIT, self.RECEIVE)))
		self.assertOffset(read(S7kReader(), path).get_offset(), [2.0, -0.5, 1.2])

	def test_no_installation_records(self):
		self.assertNoOffset(read(S7kReader(), self.write("a.s7k", s7k_file_header())).get_offset())

	def test_offset_not_kept_from_previous_file(self):
		reader = read(S7kReader(), self.write("a.s7k", s7k_record(1020, s7k_installation_identifiers((-0.5, 2.0, -1.2)))))
		self.assertOffset(reader.get_offset(), [2.0, -0.5, 1.2], "offset of the first file")
		read(reader, self.write("b.s7k", s7k_file_header()))
		self.assertNoOffset(reader.get_offset(), "offset after reading a file without 1020 or 7030")


class AllReaderOffsetTest(OffsetTestCase):
	# Separate TX and RX (STC=0), positions from position system 1 (APS=0)
	TX_RX = {"STC": 0, "S1X": 2.0, "S1Y": 0.3, "S1Z": 1.0, "S1H": 0.0, "S1R": 0.0, "S1P": 0.0,
	         "S2X": 1.8, "S2Y": -0.5, "S2Z": 1.2, "S2H": 0.0, "S2R": 0.0, "S2P": 0.0,
	         "APS": 0, "P1X": -3.0, "P1Y": 0.4, "P1Z": -6.0, "P2X": 0.0, "P2Y": 0.0, "P2Z": 0.0}

	def reader(self, parameters, em_model=2040):
		return read(AllReader(), self.write("a.all", all_installation(parameters, em_model)))

	def test_lever_arm_separate_tx_and_rx(self):
		self.assertOffset(self.reader(self.TX_RX).lever_arm(), [2.0, -0.5, 1.2], "lever_arm()")

	def test_lever_arm_sonar_head(self):
		reader = self.reader({"STC": 1, "S1X": 0.7, "S1Y": -0.2, "S1Z": 0.9, "APS": 0, "P1X": 0.0, "P1Y": 0.0, "P1Z": 0.0})
		self.assertOffset(reader.lever_arm(), [0.7, -0.2, 0.9], "lever_arm()")

	def test_lever_arm_two_tx_two_rx(self):
		# STC=4: S0 = TX 1, S1 = TX 2, S2 = RX 1, S3 = RX 2
		reader = self.reader({"STC": 4, "S0X": 2.1, "S0Y": 0.0, "S0Z": 1.0, "S1X": 5.0, "S1Y": 0.0, "S1Z": 1.0,
		                      "S2X": 1.8, "S2Y": -0.6, "S2Z": 1.1, "S3X": 4.8, "S3Y": 0.6, "S3Z": 1.1, "APS": 0})
		self.assertOffset(reader.lever_arm(), [2.1, -0.6, 1.1], "lever_arm()")

	def test_lever_arm_sonar_head_without_stc(self):
		# Older datagrams have no STC: an EM 3002 is a sonar head system, in S1
		reader = self.reader({"S1X": 0.7, "S1Y": -0.2, "S1Z": 0.9, "S2X": 9.0, "S2Y": 9.0, "S2Z": 9.0, "APS": 0}, em_model=3002)
		self.assertOffset(reader.lever_arm(), [0.7, -0.2, 0.9], "lever_arm()")

	def test_position_lever_arm_of_active_system(self):
		parameters = dict(self.TX_RX, APS=1, P2X=-2.0, P2Y=-0.4, P2Z=-5.0)
		self.assertOffset(self.reader(parameters).position_lever_arm(), [-2.0, -0.4, -5.0], "position_lever_arm()")

	def test_offset_is_sonar_lever_arm_minus_antenna_lever_arm(self):
		# P datagram positions are those of the antenna (the beam data are re. its horizontal location)
		self.assertOffset(self.reader(self.TX_RX).get_offset(), [5.0, -0.9, 7.2], "get_offset()")

	def test_offset_with_antenna_at_reference_point(self):
		reader = self.reader({"STC": 1, "S1X": 0.7, "S1Y": -0.2, "S1Z": 0.9, "APS": 0, "P1X": 0.0, "P1Y": 0.0, "P1Z": 0.0})
		self.assertOffset(reader.get_offset(), [0.7, -0.2, 0.9], "get_offset()")

	def test_offset_not_kept_from_previous_file(self):
		reader = self.reader(self.TX_RX)
		reader.get_offset()
		read(reader, self.write("b.all", all_height()))
		self.assertNoOffset(reader.get_offset(), "offset after reading a file without installation parameters")


class XtfReaderOffsetTest(OffsetTestCase):
	PORT  = (XTF_PORT, (-1.0, -5.0, 2.0))		# OffsetX starboard, OffsetY forward, OffsetZ down
	STBD  = (XTF_STBD, (1.0, -5.0, 2.0))
	BATHY = (XTF_BATHY, (0.5, 2.0, 1.5))

	def test_bathymetry_channel(self):
		path = self.write("a.xtf", xtf_file([self.PORT, self.STBD, self.BATHY]))
		self.assertOffset(read(XtfReader(), path).get_offset(), [2.0, 0.5, 1.5])

	def test_first_bathymetry_channel(self):
		# get_offset() documents "from the first bathymetry CHANINFO"
		path = self.write("a.xtf", xtf_file([self.BATHY, (XTF_BATHY, (-0.5, 2.0, 1.5))]))
		self.assertOffset(read(XtfReader(), path).get_offset(), [2.0, 0.5, 1.5])

	def test_no_bathymetry_channel(self):
		path = self.write("a.xtf", xtf_file([self.PORT, self.STBD]))
		self.assertNoOffset(read(XtfReader(), path).get_offset())

	def test_sidescan_channel_offsets(self):
		reader = read(XtfReader(), self.write("a.xtf", xtf_file([self.PORT, self.STBD, self.BATHY])))
		self.assertOffset(reader.get_sidescan_offset(0), [-5.0, -1.0, 2.0], "port channel")
		self.assertOffset(reader.get_sidescan_offset(1), [-5.0, 1.0, 2.0], "starboard channel")
		self.assertIsNone(reader.get_sidescan_offset(2), "the bathymetry channel is not a sonar channel")

	def test_position_lever_arm(self):
		reader = read(XtfReader(), self.write("a.xtf", xtf_file([self.BATHY], nav_offset=(-0.4, -3.0, -6.0))))
		self.assertOffset(reader.position_lever_arm(), [-3.0, -0.4, -6.0], "position_lever_arm()")

	def test_offset_re_navigation_positions(self):
		# Positions from navigation packets are at the navigation system (NavOffset), as position_lever_arm() says
		navigation = [(1705320000, 47.5, -70.5), (1705320001, 47.5, -70.5)]
		reader = read(XtfReader(), self.write("a.xtf", xtf_file([self.BATHY], nav_offset=(-0.4, -3.0, -6.0), navigation=navigation)))
		self.assertEqual(len(reader.positions), 2, "positions from the navigation packets")
		self.assertOffset(reader.get_offset(), [5.0, 0.9, 7.5], "get_offset() (sonar re. the navigation positions)")

	def test_offset_not_kept_from_previous_file(self):
		reader = read(XtfReader(), self.write("a.xtf", xtf_file([self.PORT, self.STBD, self.BATHY])))
		self.assertOffset(reader.get_offset(), [2.0, 0.5, 1.5], "offset of the first file")
		read(reader, self.write("b.xtf", xtf_file([self.PORT, self.STBD])))
		self.assertNoOffset(reader.get_offset(), "offset after reading a file without a bathymetry channel")


class HsxReaderOffsetTest(OffsetTestCase):
	OFFSETS = {(0, 0): (0.4, -3.0, -6.0),	# antenna: starboard, forward, down
	           (3, 3): (0.5, 2.0, 1.5),		# sonar head 1
	           (3, 4): (-0.5, 2.0, 1.5)}	# sonar head 2

	def test_lever_arms_and_offset(self):
		reader = read(HsxReader(), self.write("a.hsx", hsx_file(self.OFFSETS)))
		self.assertOffset(reader.lever_arm(), [2.0, 0.5, 1.5], "lever_arm()")
		self.assertOffset(reader.position_lever_arm(), [-3.0, 0.4, -6.0], "position_lever_arm()")
		self.assertOffset(reader.get_offset(), [5.0, 0.1, 7.5], "get_offset() (sonar re. the antenna positions)")

	def test_second_sonar_head(self):
		reader = HsxReader()
		reader.sonar_head = 2
		read(reader, self.write("a.hsx", hsx_file(self.OFFSETS)))
		self.assertOffset(reader.lever_arm(), [2.0, -0.5, 1.5], "lever_arm() of head 2 (OF2 offset 4)")

	def test_work_units(self):
		for units, metres in ((1, 1200.0 / 3937.0), (2, 0.3048)):
			with self.subTest(work_units=units):
				reader = read(HsxReader(), self.write(f"{units}.hsx", hsx_file(self.OFFSETS, work_units=units)))
				self.assertOffset(reader.get_offset(), np.array([5.0, 0.1, 7.5]) * metres)

	def test_offset_not_kept_from_previous_file(self):
		reader = read(HsxReader(), self.write("a.hsx", hsx_file(self.OFFSETS)))
		self.assertOffset(reader.get_offset(), [5.0, 0.1, 7.5], "offset of the first file")
		read(reader, self.write("b.hsx", hsx_file({})))
		self.assertNoOffset(reader.get_offset(), "offset after reading a file without OF2 records")

	def test_soundings_through_mbes_reader(self):
		# End to end: MbesReader reads .hsx POS records in EPSG:2948. Each sounding is the antenna position plus the
		# sonar head re. the antenna and the beam, rotated by the attitude
		path = self.write("survey.hsx", hsx_file(self.OFFSETS))
		soundings = []
		points, offsets = georeference(path, hook=lambda p, a, d, point: soundings.append((d.id, local_ned(p, point))))
		self.assertEqual(len(soundings), 3)
		roll, pitch, heading = (math.radians(v) for v in HSX_ATTITUDE)
		attitude = vessel_to_ned(roll, pitch, heading)
		lever_arm = np.array([5.0, 0.1, 7.5])
		for beam, ned in soundings:
			rho = math.radians(HSX_BEAM_ROLLS[beam])
			beam_vector = HSX_RANGES[beam] * np.array([0.0, -math.sin(rho), math.cos(rho)])
			np.testing.assert_allclose(ned, attitude @ (lever_arm + beam_vector), atol=1e-3, err_msg=f"beam {beam}, north east down re. the antenna")


# ---------------------------------------------------------------------------------------------------------------------
# Readers, on the test data files
# ---------------------------------------------------------------------------------------------------------------------
class DataFileOffsetTest(OffsetTestCase):
	"""get_offset() of each reader on the files of tests/data, against their installation parameters."""

	def check(self, path):
		(reader_class, expected) = EXPECTED_FILE_OFFSETS[path]
		offset = read(reader_class(), path).get_offset()
		if expected is None:
			self.assertNoOffset(offset)
		else:
			self.assertOffset(offset, expected, f"{reader_class.__name__}.get_offset()")

	def test_kmall(self):
		self.check(KMALL_FILE)

	def test_all(self):
		self.check(ALL_FILE)

	def test_s7k_7030_pds(self):
		self.check(S7K_DENEB)

	def test_s7k_7030_zero_offsets(self):
		self.check(S7K_SAUCIER)

	def test_s7k_without_installation(self):
		self.check(S7K_SEABAT)

	def test_xtf(self):
		self.check(XTF_MBES)


# ---------------------------------------------------------------------------------------------------------------------
# MbesReader
# ---------------------------------------------------------------------------------------------------------------------
class MbesReaderOffsetTest(OffsetTestCase):
	"""The offset MbesReader georeferences with: the one given to read() when there is one, otherwise the one in the
	file's installation parameters (zeros when it has none). Checked for every file format."""

	GIVEN = (1.25, -2.5, 0.75)	# differs from the installation offset of every file

	def hsx(self):
		return self.write("survey.hsx", hsx_file(HsxReaderOffsetTest.OFFSETS))

	def check_installation_offset(self, path, expected):
		"""expected: the offset in the file's installation parameters, None if it has none."""
		points, offsets = georeference(path)
		self.assertTrue(points, "no soundings georeferenced")
		self.assertEqual(len(offsets), 1, f"several offsets used: {offsets}")
		self.assertOffset(next(iter(offsets)), np.zeros(3) if expected is None else expected, "offset used by MbesReader")

	def check_given_offset(self, path, offset=GIVEN):
		points, offsets = georeference(path, offset=offset)
		self.assertTrue(points, "no soundings georeferenced")
		self.assertEqual(offsets, {tuple(float(v) for v in offset)}, "the offset given to MbesReader.read() was not used")

	# No offset given: the file's
	def test_installation_offset_kmall(self):
		self.check_installation_offset(KMALL_FILE, EXPECTED_FILE_OFFSETS[KMALL_FILE][1])

	def test_installation_offset_all(self):
		self.check_installation_offset(ALL_FILE, EXPECTED_FILE_OFFSETS[ALL_FILE][1])

	def test_installation_offset_s7k(self):
		self.check_installation_offset(S7K_DENEB, EXPECTED_FILE_OFFSETS[S7K_DENEB][1])

	def test_installation_offset_s7k_without_installation(self):
		self.check_installation_offset(S7K_SEABAT, EXPECTED_FILE_OFFSETS[S7K_SEABAT][1])

	def test_installation_offset_xtf(self):
		self.check_installation_offset(XTF_MBES, EXPECTED_FILE_OFFSETS[XTF_MBES][1])

	def test_installation_offset_hsx(self):
		self.check_installation_offset(self.hsx(), [5.0, 0.1, 7.5])	# sonar head 1 minus antenna (HsxReaderOffsetTest)

	# Offset given: it, whatever the file has
	def test_given_offset_kmall(self):
		self.check_given_offset(KMALL_FILE)

	def test_given_offset_all(self):
		self.check_given_offset(ALL_FILE)

	def test_given_offset_s7k(self):
		self.check_given_offset(S7K_DENEB)

	def test_given_offset_s7k_without_installation(self):
		self.check_given_offset(S7K_SEABAT)

	def test_given_offset_xtf(self):
		self.check_given_offset(XTF_MBES)

	def test_given_offset_hsx(self):
		self.check_given_offset(self.hsx())

	def test_given_offset_as_list(self):
		self.check_given_offset(KMALL_FILE, list(self.GIVEN))

	def test_given_zero_offset(self):
		self.check_given_offset(KMALL_FILE, np.zeros(3))

	def test_malformed_offset_rejected(self):
		for bad in ([1.0, 2.0], [1.0, 2.0, 3.0, 4.0], [[1.0], [2.0], [3.0]], [1.0, float("nan"), 0.0]):
			with self.subTest(offset=bad), self.assertRaises(ValueError), quiet():
				MbesReader().read(KMALL_FILE, offset=bad)

	def test_boresight_is_applied(self):
		# MbesReader ray traces the beams, which applies the boresight to them (Georeferencing.raytrace())
		yaw_90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
		reference, _ = georeference(KMALL_FILE)
		rotated, _ = georeference(KMALL_FILE, boresight=yaw_90)
		self.assertEqual(len(reference), len(rotated))
		self.assertGreater(max(np.linalg.norm(a - b) for a, b in zip(reference, rotated)), 1.0, "boresight has no effect")


class ManufacturerSoundingsTest(OffsetTestCase):
	"""MbesReader soundings re. the reference point, against the sounding positions the echosounder computed itself
	(which include its lever arm). Refraction is not modelled by Georeferencing, so a few centimetres of difference
	remain; a lever arm that is missing, wrong or of the wrong sign shows as a decimetre to metre offset."""

	TOLERANCE = 0.15	# m, median distance

	def compare(self, path, manufacturer):
		differences = []
		def hook(p, a, d, point):
			expected = manufacturer.get((d.timestamp, d.id))
			if expected is not None:
				differences.append(surface_frame(p, a, point) - expected)
		georeference(path, hook=hook)
		differences = np.array(differences)
		differences = differences[np.isfinite(differences).all(axis=1)]
		self.assertGreater(len(differences), 1000, "too few soundings matched to the manufacturer's")
		median = float(np.median(np.linalg.norm(differences, axis=1)))
		self.assertLess(median, self.TOLERANCE,
		                f"median distance to the manufacturer's soundings {median:.3f} m; median difference along, across, "
		                f"down: {np.round(np.median(differences, axis=0), 3)} m")

	def test_kmall_against_mrz_soundings(self):
		self.compare(KMALL_FILE, kmall_reference_point_soundings(KMALL_FILE))

	def test_all_against_xyz88_soundings(self):
		# In this file the active position system (P1) is at the reference point and the water line too (WLZ = 0)
		self.compare(ALL_FILE, all_xyz88_soundings(ALL_FILE))


# ---------------------------------------------------------------------------------------------------------------------
# SideScanReader
# ---------------------------------------------------------------------------------------------------------------------
class SideScanReaderOffsetTest(OffsetTestCase):

	@staticmethod
	def moved(offset, layback=0.0, roll=0.0, pitch=0.0, heading=0.0):
		"""Metres north and east of the position where SideScanReader.sonar_position puts the sonar."""
		p = Position(0, math.radians(47.5), math.radians(-70.5), 0.0)
		latitude, longitude = SideScanReader.sonar_position(p, Attitude(0, roll, pitch, heading), np.asarray(offset, dtype=float), layback)
		return north_east(p, latitude, longitude)

	def test_forward_lever_arm_heading_north(self):
		np.testing.assert_allclose(self.moved([10.0, 0.0, 0.0]), [10.0, 0.0], atol=1e-6)

	def test_starboard_lever_arm_heading_east(self):
		np.testing.assert_allclose(self.moved([0.0, 10.0, 0.0], heading=math.radians(90.0)), [-10.0, 0.0], atol=1e-6)

	def test_layback_behind_along_heading(self):
		np.testing.assert_allclose(self.moved([2.0, 0.0, 0.0], layback=5.0, heading=math.radians(90.0)), [0.0, -3.0], atol=1e-6)

	def test_vertical_lever_arm_with_roll(self):
		# Port side up: the sonar below the reference point swings to port (west, heading north)
		np.testing.assert_allclose(self.moved([0.0, 0.0, 2.0], roll=math.radians(30.0)), [0.0, -1.0], atol=1e-6)

	def test_any_attitude(self):
		rng = np.random.default_rng(3)
		for _ in range(50):
			offset = rng.uniform(-10.0, 10.0, 3)
			layback = rng.uniform(0.0, 50.0)
			roll, pitch, heading = rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), rng.uniform(0.0, 6.28)
			expected = (vessel_to_ned(roll, pitch, heading) @ offset)[:2] - layback * np.array([math.cos(heading), math.sin(heading)])
			np.testing.assert_allclose(self.moved(offset, layback, roll, pitch, heading), expected, atol=1e-5)

	def read_sidescan(self, **kwargs):
		"""SideScanReader().read(XTF_SIDESCAN, **kwargs), and the offset each georeferenced ping was placed with."""
		offsets = []
		sonar_position = SideScanReader.sonar_position
		def spy(p, a, offset, layback):
			offsets.append(np.array(offset, dtype=float))
			return sonar_position(p, a, offset, layback)
		with mock.patch.object(SideScanReader, "sonar_position", staticmethod(spy)), quiet():
			pings = SideScanReader().read(XTF_SIDESCAN, **kwargs)
		self.assertTrue(pings, "no pings georeferenced")
		self.assertEqual(len(offsets), len(pings))
		return pings, offsets

	def test_given_offset_used_for_every_channel(self):
		pings, offsets = self.read_sidescan(offset=[1.0, -2.0, 0.5])
		for offset in offsets:
			self.assertOffset(offset, [1.0, -2.0, 0.5])

	def sidescan_file(self):
		return self.write("sidescan.xtf", xtf_sidescan_file())

	def sonar_displacements(self, **kwargs):
		"""(channel, metres north and east of the vessel) of each ping georeferenced by SideScanReader.read()."""
		with quiet():
			georeferenced = SideScanReader().read(self.sidescan_file(), **kwargs)
		self.assertEqual(sorted(g.ping.channel for g in georeferenced), [0] * 5 + [1] * 5, "pings georeferenced")
		vessel = Position(0, math.radians(SIDESCAN_LATITUDE), math.radians(SIDESCAN_LONGITUDE), 0.0)
		return [(g.ping.channel, north_east(vessel, g.latitude, g.longitude)) for g in georeferenced]

	def test_channel_offsets_from_file(self):
		attitude = vessel_to_ned(0.0, 0.0, math.radians(SIDESCAN_HEADING))
		for channel, moved in self.sonar_displacements():
			np.testing.assert_allclose(moved, (attitude @ SIDESCAN_CHANNEL_OFFSETS[channel])[:2], atol=1e-3,
			                           err_msg=f"channel {channel}: north, east of the vessel, with its CHANINFO offset")

	def test_given_offset_overrides_file(self):
		attitude = vessel_to_ned(0.0, 0.0, math.radians(SIDESCAN_HEADING))
		for channel, moved in self.sonar_displacements(offset=[1.0, -2.0, 0.5]):
			np.testing.assert_allclose(moved, (attitude @ [1.0, -2.0, 0.5])[:2], atol=1e-3,
			                           err_msg=f"channel {channel}: north, east of the vessel, with the given offset")

	def test_malformed_offset_rejected(self):
		path = self.sidescan_file()
		for bad in ([1.0, 2.0], [[1.0], [2.0], [3.0]], [1.0, float("nan"), 0.0]):
			with self.subTest(offset=bad), self.assertRaises(ValueError), quiet():
				SideScanReader().read(path, offset=bad)


# ---------------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------------
class CommandLineOffsetTest(OffsetTestCase):
	"""python -m hydrography.MbesReader --offset X Y Z sonar_file"""

	def offset_given(self, argv):
		"""The offset main(argv) gives MbesReader.read()."""
		with mock.patch.object(MbesReader, "read", autospec=True, return_value=[]) as read, contextlib.redirect_stdout(io.StringIO()):
			main(argv)
		self.assertEqual(read.call_args.args[1], "survey.kmall")
		return read.call_args.kwargs["offset"]

	def test_offset_option(self):
		self.assertOffset(self.offset_given(["--offset", "1.25", "-2.5", "0.75", "survey.kmall"]), [1.25, -2.5, 0.75])

	def test_negative_values(self):
		self.assertOffset(self.offset_given(["--offset", "-1.2", "-0.35", "-2.1", "survey.kmall"]), [-1.2, -0.35, -2.1])

	def test_offset_option_after_file(self):
		self.assertOffset(self.offset_given(["survey.kmall", "--offset", "0", "0.5", "3"]), [0.0, 0.5, 3.0])

	def test_without_offset_option(self):
		self.assertIsNone(self.offset_given(["survey.kmall"]))

	def test_malformed_offset_option(self):
		for argv in (["--offset", "1", "nan", "2", "survey.kmall"], ["--offset", "1", "2", "survey.kmall"], ["--offset", "1", "inf", "2", "survey.kmall"]):
			with self.subTest(argv=argv), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
				main(argv)

	def test_printed_points(self):
		# Not mocked: the points printed are those of MbesReader.read() with the offset
		with contextlib.redirect_stdout(io.StringIO()) as out, quiet():
			main(["--offset", "1.25", "-2.5", "0.75", KMALL_FILE])
		printed = np.array([[float(v) for v in line.split()] for line in out.getvalue().splitlines()])
		points, offsets = georeference(KMALL_FILE, offset=[1.25, -2.5, 0.75])
		self.assertEqual(offsets, {(1.25, -2.5, 0.75)})
		self.assertGreater(len(printed), 1000)
		np.testing.assert_array_equal(printed, np.array(points))


class SideScanCommandLineOffsetTest(OffsetTestCase):
	"""python -m hydrography.SideScanReader --offset X Y Z sonar_file [tiff_file]"""

	def read_call(self, argv):
		"""The call sidescan_main(argv) makes to SideScanReader.read()."""
		with mock.patch.object(SideScanReader, "read", autospec=True, return_value=[]) as read:
			sidescan_main(argv)
		self.assertEqual(read.call_args.args[1], "survey.xtf")
		return read.call_args

	def test_offset_option(self):
		self.assertOffset(self.read_call(["--offset", "-5", "0", "2", "survey.xtf"]).kwargs["offset"], [-5.0, 0.0, 2.0])

	def test_offset_option_after_files(self):
		self.assertOffset(self.read_call(["survey.xtf", "mosaic.tif", "--offset", "1.25", "-2.5", "0.75"]).kwargs["offset"], [1.25, -2.5, 0.75])

	def test_with_other_options(self):
		call = self.read_call(["--channels", "0", "1", "--offset", "1", "2", "3", "--no-layback", "survey.xtf"])
		self.assertOffset(call.kwargs["offset"], [1.0, 2.0, 3.0])
		self.assertEqual(call.kwargs["channels"], [0, 1])
		self.assertFalse(call.kwargs["apply_layback"])

	def test_without_offset_option(self):
		self.assertIsNone(self.read_call(["survey.xtf"]).kwargs["offset"])

	def test_malformed_offset_option(self):
		for argv in (["--offset", "1", "nan", "2", "survey.xtf"], ["--offset", "1", "2", "survey.xtf"], ["--offset", "1", "inf", "2", "survey.xtf"]):
			with self.subTest(argv=argv), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
				sidescan_main(argv)

	def test_mosaicked_pings(self):
		# Not mocked: the pings mosaicked are those SideScanReader.read() places with the offset, not the file's
		path = self.write("sidescan.xtf", xtf_sidescan_file())
		tiff = os.path.join(self._tmp.name, "mosaic.tif")
		with mock.patch.object(SideScanReader, "write_geotiff", autospec=True) as write, quiet():
			sidescan_main(["--offset", "1.0", "-2.0", "0.5", path, tiff])
		(_, mosaicked, written_to) = write.call_args.args
		self.assertEqual(written_to, tiff)
		with quiet():
			given = SideScanReader().read(path, offset=[1.0, -2.0, 0.5])
			default = SideScanReader().read(path)
		located = lambda pings: [(g.ping.channel, g.latitude, g.longitude) for g in pings]
		self.assertEqual(len(mosaicked), 10)
		self.assertEqual(located(mosaicked), located(given))
		self.assertNotEqual(located(mosaicked), located(default))

	def test_writes_mosaic(self):
		path = self.write("sidescan.xtf", xtf_sidescan_file())
		tiff = os.path.join(self._tmp.name, "mosaic.tif")
		with quiet():
			sidescan_main(["--offset", "1.0", "-2.0", "0.5", "--resolution", "0.5", path, tiff])
		self.assertGreater(os.path.getsize(tiff), 0)


if __name__ == "__main__":
	unittest.main()
