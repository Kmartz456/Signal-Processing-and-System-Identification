
# EGR3031 - Signal Processing and Systems Identification
# Task 1: RC Band-Pass Filter Design and Evaluation

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from scipy.io import wavfile
from scipy import signal
from pathlib import Path

# -------------------------------------------
# 1. Filter specifications
# -------------------------------------------

LOW_CUTOFF = 16
HIGH_CUTOFF = 159

TEST_FREQUENCIES = [
    5, 15, 25, 50, 75, 100,
    150, 250, 300, 350, 450
]

WAV_FILE = "input.wav"

RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

# -------------------------------------------
# 2. Calculate RC component values
# -------------------------------------------

C = 100e-9

R1 = 1 / (2 * np.pi * LOW_CUTOFF * C)
R2 = 1 / (2 * np.pi * HIGH_CUTOFF * C)

print("RC Band-Pass Filter")
print(f"R1 = {R1:.2f} ohms")
print(f"R2 = {R2:.2f} ohms")
print(f"C1 = C2 = {C * 1e9:.0f} nF")

# -------------------------------------------
# 3. Read the WAV audio file
# -------------------------------------------

fs, audio = wavfile.read(WAV_FILE)

audio = audio.astype(np.float64)

# Convert stereo audio to mono if necessary
if audio.ndim > 1:
    audio = audio.mean(axis=1)

# Normalise the input signal
peak = np.max(np.abs(audio))

if peak == 0:
    raise ValueError("The WAV file is silent.")

audio = audio / peak

if fs <= 2 * max(TEST_FREQUENCIES):
    raise ValueError("Sampling frequency is too low.")

duration = len(audio) / fs

print(f"Sampling frequency: {fs} Hz")
print(f"Audio duration: {duration:.2f} seconds")

# -------------------------------------------
# 4. Design the digital RC band-pass filter
# -------------------------------------------

# First-order high-pass filter
hp = signal.butter(
    1,
    LOW_CUTOFF,
    btype="highpass",
    fs=fs,
    output="sos"
)

# First-order low-pass filter
lp = signal.butter(
    1,
    HIGH_CUTOFF,
    btype="lowpass",
    fs=fs,
    output="sos"
)

# Cascade both filter stages
sos = np.vstack((hp, lp))

# -------------------------------------------
# 5. Extract the frequency segments
# -------------------------------------------

# Assumption: all 11 segments have equal duration
segments = np.array_split(
    audio,
    len(TEST_FREQUENCIES)
)

# Calculate FFT amplitude spectrum
def calculate_fft(x):
    n = len(x)

    window = np.hanning(n)

    spectrum = (
        2 * np.abs(np.fft.rfft(x * window))
        / np.sum(window)
    )

    spectrum[0] /= 2

    if n % 2 == 0:
        spectrum[-1] /= 2

    frequencies = np.fft.rfftfreq(n, 1 / fs)

    return frequencies, spectrum


# Estimate amplitude at the known test frequency
def tone_amplitude(x, frequency):
    t = np.arange(len(x)) / fs

    basis = np.column_stack((
        np.sin(2 * np.pi * frequency * t),
        np.cos(2 * np.pi * frequency * t),
        np.ones(len(x))
    ))

    coefficients = np.linalg.lstsq(
        basis, x, rcond=None
    )[0]

    return np.hypot(
        coefficients[0],
        coefficients[1]
    )


# Theoretical analogue RC response
def theoretical_gain(f):
    high_pass = f / np.sqrt(
        f**2 + LOW_CUTOFF**2
    )

    low_pass = HIGH_CUTOFF / np.sqrt(
        f**2 + HIGH_CUTOFF**2
    )

    return high_pass * low_pass


# -------------------------------------------
# 6. Filter and analyse every frequency
# -------------------------------------------

results = []
filtered_segments = []

for frequency, x in zip(
    TEST_FREQUENCIES, segments
):

    # Apply the causal digital filter
    y = signal.sosfilt(sos, x)

    filtered_segments.append(y)

    t = np.arange(len(x)) / fs

    # Save original and filtered audio
    # Use the same scale to preserve attenuation
    wavfile.write(
        RESULTS / f"input_{frequency}Hz.wav",
        fs,
        x.astype(np.float32)
    )

    wavfile.write(
        RESULTS / f"output_{frequency}Hz.wav",
        fs,
        y.astype(np.float32)
    )

    # Save time-domain numerical data
    pd.DataFrame({
        "Time_s": t,
        "Input": x,
        "Output": y
    }).to_csv(
        RESULTS / f"signal_{frequency}Hz.csv",
        index=False
    )

    # Ignore the first 0.3 seconds to reduce
    # the effect of filter startup transients
    skip = int(0.3 * fs)

    if len(x) - skip < int(3 * fs / frequency):
        raise ValueError(
            f"{frequency} Hz segment is too short "
            "for the selected analysis window."
        )

    x_analysis = x[skip:]
    y_analysis = y[skip:]

    # Frequency-domain analysis
    f, input_fft = calculate_fft(x_analysis)
    _, output_fft = calculate_fft(y_analysis)

    # Check dominant input frequency
    dominant_frequency = f[
        np.argmax(input_fft[1:]) + 1
    ]

    # Measure amplitudes at the test frequency
    input_amplitude = tone_amplitude(
        x_analysis, frequency
    )

    output_amplitude = tone_amplitude(
        y_analysis, frequency
    )

    if input_amplitude < 1e-10:
        raise ValueError(
            f"No measurable {frequency} Hz input."
        )

    # Measured gain in decibels
    measured_db = 20 * np.log10(
        max(output_amplitude, 1e-12)
        / input_amplitude
    )

    # Theoretical analogue gain
    theoretical_db = 20 * np.log10(
        theoretical_gain(frequency)
    )

    # Predicted digital filter gain
    _, h = signal.sosfreqz(
        sos,
        worN=[frequency],
        fs=fs
    )

    digital_db = 20 * np.log10(abs(h[0]))

    error_db = measured_db - theoretical_db

    results.append({
        "Frequency_Hz": frequency,
        "Dominant_Input_Hz": dominant_frequency,
        "Input_Amplitude": input_amplitude,
        "Output_Amplitude": output_amplitude,
        "Measured_Gain_dB": measured_db,
        "Attenuation_dB": -measured_db,
        "Theoretical_Gain_dB": theoretical_db,
        "Digital_Gain_dB": digital_db,
        "Error_dB": error_db
    })

    # ---------------------------------------
    # 7. Time-domain graphs
    # ---------------------------------------

    plt.figure(figsize=(10, 5))

    plt.plot(t, x, label="Input signal")
    plt.plot(t, y, label="Filtered signal")

    plt.title(f"Time Domain - {frequency} Hz")
    plt.xlabel("Time (s)")
    plt.ylabel("Normalised amplitude")

    # Display approximately five cycles
    plt.xlim(
        t[skip],
        min(t[-1], t[skip] + 5 / frequency)
    )

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        RESULTS / f"time_{frequency}Hz.png",
        dpi=300
    )

    plt.close()

    # ---------------------------------------
    # 8. Frequency-domain graphs
    # ---------------------------------------

    plt.figure(figsize=(10, 5))

    plt.plot(f, input_fft, label="Input FFT")
    plt.plot(f, output_fft, label="Output FFT")

    plt.title(f"Frequency Domain - {frequency} Hz")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Amplitude")
    plt.xlim(0, min(500, fs / 2))

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        RESULTS / f"fft_{frequency}Hz.png",
        dpi=300
    )

    plt.close()

    print(
        f"{frequency} Hz: "
        f"Measured gain = {measured_db:.2f} dB, "
        f"Dominant input = {dominant_frequency:.2f} Hz"
    )

# -------------------------------------------
# 9. Save complete audio signals
# -------------------------------------------

filtered_audio = np.concatenate(
    filtered_segments
)

wavfile.write(
    RESULTS / "original_audio.wav",
    fs,
    audio.astype(np.float32)
)

wavfile.write(
    RESULTS / "filtered_audio.wav",
    fs,
    filtered_audio.astype(np.float32)
)

# -------------------------------------------
# 10. Export results table
# -------------------------------------------

df = pd.DataFrame(results)

df.to_csv(
    RESULTS / "attenuation_results.csv",
    index=False
)

print("\nFrequency Response Results:")
print(df.round(3).to_string(index=False))

rmse = np.sqrt(
    np.mean(df["Error_dB"]**2)
)

print(f"\nAnalogue response RMSE: {rmse:.4f} dB")

# -------------------------------------------
# 11. Frequency response comparison
# -------------------------------------------

frequencies = np.logspace(
    0,
    np.log10(min(1000, fs * 0.49)),
    2000
)

theory = 20 * np.log10(
    theoretical_gain(frequencies)
)

_, digital_response = signal.sosfreqz(
    sos,
    worN=frequencies,
    fs=fs
)

digital_response_db = 20 * np.log10(
    np.abs(digital_response)
)

plt.figure(figsize=(10, 6))

plt.semilogx(
    frequencies,
    theory,
    label="Theoretical analogue RC response"
)

plt.semilogx(
    frequencies,
    digital_response_db,
    linestyle="--",
    label="Predicted digital response"
)

plt.semilogx(
    df["Frequency_Hz"],
    df["Measured_Gain_dB"],
    "ro",
    label="Measured WAV response"
)

plt.axvline(
    LOW_CUTOFF,
    color="green",
    linestyle="--",
    label="Lower stage cutoff (16 Hz)"
)

plt.axvline(
    HIGH_CUTOFF,
    color="purple",
    linestyle="--",
    label="Upper stage cutoff (159 Hz)"
)

plt.axhline(
    -3,
    color="grey",
    linestyle=":",
    label="-3 dB reference"
)

plt.title("RC Band-Pass Filter Frequency Response")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Gain (dB)")
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS / "frequency_response.png",
    dpi=300
)

print("\nAnalysis complete.")
print("All results are saved in the results folder.")

plt.show()

