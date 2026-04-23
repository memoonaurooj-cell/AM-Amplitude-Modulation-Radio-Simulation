import numpy as np
import matplotlib.pyplot as plt
import sounddevice as sd
from scipy.signal import hilbert, butter, filtfilt
from scipy.fft import fft, fftfreq
# === PARAMETERS ===
fs = 44100                 
duration = 5             
carrier_freq = 10000       
# === STEP 1: RECORD LIVE VOICE ===
print("🎙 Speak now. Recording for 5 seconds...")
recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
sd.wait()
print(" Recording complete.")
signal = recording.flatten()
signal /= np.max(np.abs(signal))  # Normalize
t = np.arange(len(signal)) / fs
# === STEP 2: AM MODULATION ===
carrier = np.cos(2 * np.pi * carrier_freq * t)
modulated = (1 + 0.5 * signal) * carrier
# === STEP 3: ADD NOISE ===
noise = np.random.normal(0, 0.05, len(modulated))
noisy_signal = modulated + noise
# === STEP 4: DEMODULATION ===
analytic = hilbert(noisy_signal)
envelope = np.abs(analytic)
demodulated = (envelope - 1) * 2
# === STEP 5: LOW-PASS FILTERING (TO CLEAN SIGNAL) ===
def lowpass_filter(data, cutoff, fs, order=5):
    nyq = 0.5 * fs
    norm_cutoff = cutoff / nyq
    b, a = butter(order, norm_cutoff, btype='low')
    return filtfilt(b, a, data)
filtered_demod = lowpass_filter(demodulated, cutoff=4000, fs=fs)
# === STEP 6: PLAY ALL FOUR SIGNAL STAGES ===
print("🔊 1. Playing Original Voice...")
sd.play(signal, fs)
sd.wait()

print("🔊 2. Playing Modulated Voice (AM Signal)...")
sd.play(modulated / np.max(np.abs(modulated)), fs)
sd.wait()

print("🔊 3. Playing Demodulated Voice (Before Filtering)...")
sd.play(demodulated / np.max(np.abs(demodulated)), fs)
sd.wait()
print("🔊 4. Playing Cleaned Voice (After Filtering)...")
sd.play(filtered_demod / np.max(np.abs(filtered_demod)), fs)
sd.wait()
# === STEP 7: TIME DOMAIN PLOTS ===
plt.figure(figsize=(14, 12))
plt.subplot(4, 1, 1)
plt.plot(t[:2000], signal[:2000])
plt.title("🎤 Original Voice Signal")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.subplot(4, 1, 2)
plt.plot(t[:2000], modulated[:2000])
plt.title(" Modulated Signal")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.subplot(4, 1, 3)
plt.plot(t[:2000], noisy_signal[:2000])
plt.title(" Noisy Modulated Signal")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.subplot(4, 1, 4)
plt.plot(t[:2000], filtered_demod[:2000])
plt.title(" Cleaned Demodulated Signal")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.tight_layout()
plt.show()

# === STEP 8: FREQUENCY DOMAIN PLOTS ===
def plot_fft(sig, fs, title):
    N = len(sig)
    xf = fftfreq(N, 1/fs)[:N//2]
    yf = fft(sig)
    mag = 2.0/N * np.abs(yf[:N//2])
    
    plt.figure(figsize=(10, 4))
    plt.plot(xf, mag)
    plt.title(title)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

plot_fft(signal, fs, " Frequency of Original Voice")
plot_fft(modulated, fs, "Frequency of Modulated Signal")
plot_fft(noisy_signal, fs, " Frequency of Noisy Signal")
plot_fft(filtered_demod, fs, " Frequency of Cleaned Recovered Signal")
