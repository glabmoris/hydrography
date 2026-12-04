import math
import numpy as np
import pandas as pd
import re
from datetime import datetime

class SoundVelocityProfileSection:
	def __init__(self,timestamp,longitude,latitude):
		self.longitude = longitude
		self.latitude  = latitude
		self.timestamp = timestamp
		self.values = pd.DataFrame(columns=["depth","sound_speed"])
		self._samples = None

	def get_values(self):
		return self.values

	def get_samples(self):
		"""(depths, sound speeds, gradients) as lists of floats: the samples in their order, and the sound speed
		gradient (1/s) between each sample and the next. Computed once, until add() is called again: to change the
		samples, use add() rather than the values DataFrame."""
		if self._samples is None:
			depths = self.values["depth"].to_numpy(dtype=float)
			speeds = self.values["sound_speed"].to_numpy(dtype=float)
			with np.errstate(divide="ignore", invalid="ignore"):
				gradients = np.diff(speeds) / np.diff(depths)
			self._samples = (depths.tolist(), speeds.tolist(), gradients.tolist())
		return self._samples

	def get_position(self):
		return (self.longitude,self.latitude)

	def get_timestamp(self):
		return self.timestamp

	def add(self,depth,sound_speed):
		self.values.loc[len(self.values)] = [depth,sound_speed]
		self._samples = None

class SoundVelocityProfile:
	def __init__(self):
		self.sections = []
		self.name   = ""

	def dms2dd(self,dms_string):
		degrees,minutes,seconds = re.split("[:]",dms_string)
		dd = abs(float(degrees)) + (float(minutes)/60.0) + (float(seconds)/(60.0*60.0))
		return dd if float(degrees) > 0 else -1 * dd

	def read(self,filename):
		with open(filename) as f:
			line_count = 0

			for line in f:
				if line_count == 0:
					if not line.startswith("[SVP_VERSION_2]"):
						raise Exception("Unsupported SVP file version: only version 2 is supported")
				elif line_count == 1:
					self.name = line.strip()
				else:
					tokens = line.split()

					if tokens[0]=="Section":
						timestamp = datetime.strptime(tokens[1] + " " + tokens[2],"%Y-%j %H:%M:%S")
						try:
							latitude = self.dms2dd(tokens[3])
						except Exception as e:
							print(f"{e}")
							latitude = math.nan
						try:
							longitude = self.dms2dd(tokens[4])
						except Exception as e:
							longitude = math.nan

						#new section
						new_section = SoundVelocityProfileSection(timestamp,longitude,latitude)
						self.sections.append(new_section)
					else:
						depth = float(tokens[0])
						sound_speed = float(tokens[1])

						self.sections[len(self.sections)-1].add(depth,sound_speed)

				line_count = line_count + 1
	def get_sections(self):
		return self.sections

