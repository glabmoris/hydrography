[![Unit Tests](https://github.com/glabmoris/hydrography/actions/workflows/python-app.yml/badge.svg)](https://github.com/glabmoris/hydrography/actions/workflows/python-app.yml)

# Hydrography library

Library to process sonar data files into hydrographic data products

# Usage

## Multibeam echosounders
The MbesReader class provides decoding and georeferencing of many binary file types recorded by sonars from a large variety manufacturers. It provides a unified hardware abstraction interface to generate 3D point clouds. 

### Examples
Support for Kongsberg's KMALL,ALL, Reson S7K, HyPACK HSX, and Triton XTF binary file formats is provided through the MbesReader class. File type is automatically inferred from the file extension and processed with the appropriate parser.

#### Quickstart
```python
r = MbesReader()
pings = r.read(filename)

for p in pings:
	print(f"{p[0]} {p[1]} {p[2]}")
```
Pings are georeferenced in the ECEF terrestrial frame using the WGS84 ellipsoid.

#### Sound velocity profiles
Soundings are ray traced through a sound velocity profile given to the MbesReader constructor. Each ping uses the cast nearest in time. Without one, a constant 1500 m/s profile from 0 to 12000 m is used.

```python
svp = SoundVelocityProfile()
svp.read("profile.svp")	# CARIS SVP version 2

r = MbesReader(svp)
pings = r.read(filename)
```

From the command line:

`python3 -m hydrography.MbesReader --svp profile.svp sonar_file > points.xyz`

#### SBET trajectories
The positions recorded in the sonar file can be replaced by those of an SBET (Smoothed Best Estimate of Trajectory) file, such as a post-processed trajectory from Applanix POSPac. Only the SBET's positions (latitude, longitude, ellipsoidal height) are used; the attitude still comes from the sonar file.

SBET times are GPS seconds of week: the GPS week and the GPS-UTC leap seconds are taken from the sonar file, so the SBET must cover the same period as the sonar data.

```python
r = MbesReader()
pings = r.read(filename, sbet_filename="sbet_trajectory.out")
```

From the command line:

`python3 -m hydrography.MbesReader --sbet sbet_trajectory.out sonar_file > points.xyz`

SBET positions are those of the point the trajectory was processed for, often the IMU or the vessel reference point. For .all and .hsx files, and XTF files with navigation packets, the default sonar offset is relative to the position antenna: give the sonar offset relative to the SBET's point with the offset parameter, or with `--offset` (see [Offsets and boresight angles](#offsets-and-boresight-angles)):

`python3 -m hydrography.MbesReader --sbet sbet_trajectory.out --offset 1.20 -0.35 2.10 sonar_file > points.xyz`

#### Offsets and boresight angles
The offset is the position of the sonar relative to the positions, in metres: x forward, y starboard, z down. By default it comes from the installation parameters recorded in the sonar file, or is zero if there are none:

| Format | Default offset |
|--------|----------------|
| .kmall | sonar lever arm: TX array along-track, RX array across-track and vertical |
| .s7k | sonar lever arm, from record 7030 (or 1020) |
| .all | sonar lever arm minus that of the active position system's antenna |
| .hsx | sonar head lever arm minus that of the antenna (OF2 records) |
| .xtf | bathymetry channel offset, minus the navigation antenna's when the positions are from navigation packets |

An offset given to `read()`, or with `--offset` on the command line, is used instead. The boresight is the rotation of the sonar relative to the vessel frame, as a 3x3 matrix applied to the beams; it can only be given in Python.

```python
r = MbesReader()
pings = r.read(filename, offset=[1.20, -0.35, 2.10], boresight=np.identity(3))
```

From the command line:

`python3 -m hydrography.MbesReader --offset 1.20 -0.35 2.10 sonar_file > points.xyz`

Examples:

<img width="2318" height="773" alt="Screenshot from 2026-11-26 14-15-02" src="https://github.com/user-attachments/assets/d823e0a1-4610-4561-8d76-3e751009e1ed" />

KMALL files (Municipal Water Intake, Courtesy of [CIDCO](https://cidco.ca))


<img width="2325" height="774" alt="Screenshot from 2026-11-25 15-24-50" src="https://github.com/user-attachments/assets/0373b46c-8014-4e09-94fa-1aa0f2153d59" />

S7K files (Dredging Hole, Courtesy of [CIDCO](https://cidco.ca))


<img width="2325" height="774" alt="Screenshot from 2026-11-25 15-48-38" src="https://github.com/user-attachments/assets/e7cca89c-7fa4-402a-915b-6675d40b7a61" />

XTF files (Underwater Landslide, Courtesy of [CIDCO](https://cidco.ca))


## Sidescan sonars
The SidescanReader class provides decoding and georeferencing of many binary file types recorded by sidescan sonars from a large variety manufacturers. It provides a unified hardware abstraction interface to generate 2D GeoTIFF files.

From the command line, a GeoTIFF mosaic of an XTF file:

`python3 -m hydrography.SideScanReader sonar_file.xtf mosaic.tif`

#### Offsets
The offset is the position of the sonar relative to the positions, in metres: x forward, y starboard, z down. By default, each channel's comes from the XTF file's channel information (CHANINFO), or is zero if there is none. An offset given to `read()`, or with `--offset` on the command line, is used for every channel instead. The towfish layback recorded with each ping is applied too, unless `--no-layback` is given.

```python
r = SideScanReader()
pings = r.read(filename, offset=[-5.0, 0.0, 2.0])
```

From the command line, alone or with the positions of an SBET file (see [SBET trajectories](#sbet-trajectories)):

`python3 -m hydrography.SideScanReader --offset -5.0 0.0 2.0 sonar_file.xtf mosaic.tif`

`python3 -m hydrography.SideScanReader --sbet sbet_trajectory.out --offset -5.0 0.0 2.0 sonar_file.xtf mosaic.tif`

Examples:

<img width="1435" height="685" alt="Screenshot from 2026-11-29 23-48-01" src="https://github.com/user-attachments/assets/4e9b7b7b-ae70-4470-bf05-3feae197bfc9" />

XTF files (Rocky bottom, Courtesy of [CIDCO](https://cidco.ca))


# Developers

## Build
To build the package, run the `python -m build` command from the top level directory

## Testing
To test the package, run the following command from the top level directory:
`python3 -m unittest discover tests`

Test data files are contained in the /tests/data/ folder
