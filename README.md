# EGR3031 - Signal Processing and Systems Identification

## Project Overview

This project investigates digital band-pass filtering
with a target frequency range of 16–159 Hz.

Task 1 implements and evaluates an RC band-pass filter.

Task 2 compares Butterworth prototype orders of
2, 4, 6 and 8 to evaluate filtering performance
and computational efficiency.

## Project Files

- rc_bandpass.py - Task 1 implementation.
- higher_order_bandpass.py - Task 2 implementation.
- EGR3031_RC_Bandpass_Filter.ipynb - Google Colab notebook.
- requirements.txt - Required Python libraries.
- README.md - Project documentation.

## Required Libraries

- NumPy
- SciPy
- Matplotlib
- Pandas

## Installation

Install the required libraries using:

pip install -r requirements.txt

## Input Dataset

Place the supplied test_signals.wav file in the
project directory and rename it to input.wav.

The supplied dataset is excluded from this submission
in accordance with the assessment instructions.

## Running the Project

Run Task 1:

python rc_bandpass.py

Run Task 2:

python higher_order_bandpass.py

Alternatively, open the Jupyter notebook in Google
Colab, provide the input WAV file and run the cells
in sequential order.

## Final Filter Selection

The fourth-order Butterworth prototype was selected
as a compromise between passband preservation,
stopband attenuation and computational efficiency.

## Development Environment

Python, Google Colab and GitHub.
