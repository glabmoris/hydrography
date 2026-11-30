from dataclasses import dataclass

import numpy as np

@dataclass
class SideScanPing:
	timestamp: int  # microseconds since Unix epoch
	ping_number: int
	channel: int  # sonar channel (XTF: index of its CHANINFO, typically 0 = port, 1 = starboard, 2/3 = second frequency)
	side: int  # -1 = port, +1 = starboard
	frequency: float  # centre transmit frequency, as recorded by the sonar (usually kHz)
	slant_range: float  # meters, range covered by the samples
	ground_range: float  # meters, range covered by the samples when they are already slant range corrected, else 0
	is_ground_range: bool  # samples already slant range corrected (evenly spaced in ground range)
	time_delay: float  # seconds from transmission to the first sample
	sound_speed: float  # meters/second, nan if unknown
	altitude: float  # meters from the sonar to the seabed, nan if unknown
	layback: float  # meters over ground from the position reference point back to the sonar (towfish), 0 if none
	samples: np.ndarray  # float32 echo amplitudes, nearest range first
