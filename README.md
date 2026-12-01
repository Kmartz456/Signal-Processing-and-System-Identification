# Signal-Processing-and-System-Identification

## EGR3031 - Task 1: RC Band-Pass Filter

This project implements an RC band-pass filter
using Python with a target passband of 16–159 Hz.

## Required Libraries

- NumPy
- SciPy
- Matplotlib
- Pandas

## Installation

pip install -r requirements.txt

## How to Run

1. Place the supplied WAV file in the project folder.
2. Rename the WAV file to input.wav.
3. Run the following command:

python rc_bandpass.py

## Expected Results

- Original and filtered audio signals
- Time-domain graphs
- Frequency-domain FFT graphs
- Attenuation calculations
- Theoretical and measured frequency response
- CSV results for technical analysis

## Limitations

The initial program assumes 11 consecutive
frequency segments of equal duration.
This must be verified using the supplied WAV file.
