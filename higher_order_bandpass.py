# EGR3031 - Signal Processing and Systems Identification
# Task 2: Higher-Order Digital Band-Pass Filtering

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfreqz
from pathlib import Path

# Filter specifications
fs = 2000
low_cutoff = 16
high_cutoff = 159

orders = [2, 4, 6, 8]

# Create results folder
results = Path("task2_results")
results.mkdir(exist_ok=True)

# Reconstruct Task 1 RC filter
hp = butter(1, low_cutoff, btype="highpass",
            fs=fs, output="sos")

lp = butter(1, high_cutoff, btype="lowpass",
            fs=fs, output="sos")

rc_filter = np.vstack((hp, lp))

# Frequency response comparison
plt.figure(figsize=(12, 7))

f, h = sosfreqz(rc_filter, worN=16384, fs=fs)

plt.semilogx(
    f[1:],
    20 * np.log10(np.maximum(abs(h[1:]), 1e-12)),
    linestyle="--",
    color="black",
    label="Task 1 RC Filter"
)

# Design higher-order Butterworth filters
filters = {}

for order in orders:

    sos = butter(
        order,
        [low_cutoff, high_cutoff],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    filters[order] = sos

    f, h = sosfreqz(sos, worN=16384, fs=fs)

    gain_db = 20 * np.log10(
        np.maximum(abs(h), 1e-12)
    )

    plt.semilogx(
        f[1:],
        gain_db[1:],
        label=f"Butterworth Order {order} (Total {2*order})"
    )

    print(f"Design order {order} created successfully")
    print(f"Total filter order: {2*order}")
    print(f"Second-order sections: {len(sos)}")
    print()

# Required passband
plt.axvspan(
    low_cutoff,
    high_cutoff,
    color="green",
    alpha=0.1,
    label="Required Passband"
)

plt.axhline(
    -3.01,
    color="red",
    linestyle=":",
    label="-3 dB Cutoff"
)

plt.title("Higher-Order Band-Pass Filter Comparison")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Gain (dB)")
plt.xlim(1, 1000)
plt.ylim(-100, 5)
plt.grid(True, which="both")
plt.legend()
plt.tight_layout()

plt.savefig(
    results / "filter_order_comparison.png",
    dpi=300
)

plt.show()

print("Filter design comparison complete.")
