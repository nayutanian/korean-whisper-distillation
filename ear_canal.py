"""외이도 내측 녹음 시뮬레이션 (Whisphone 음향 특성). 단일 파일 처리."""
import random
import numpy as np
from scipy import signal
import librosa
import soundfile as sf

PARAMS = {
    "hp_cutoff_low":  2000,
    "hp_cutoff_high": 1500,
    "hp_attenuation": 30,
    "lp_boost_low":  200,
    "lp_boost_high": 500,
    "lp_boost_db":   5,
    "resonance_freq": 3000,
    "resonance_q":    2.0,
    "resonance_db":   3,
    "noise_scale":    0.005,
    "noise_db_min":   20,
    "noise_db_max":   25,
    "target_sr":      16000,
}


def apply_lowpass_filter(audio, sr, cutoff_low, cutoff_high, attenuation_db):
    nyq = sr / 2.0
    b, a = signal.butter(6, min(cutoff_low / nyq, 0.99), btype="low")
    filtered = signal.filtfilt(b, a, audio)
    b2, a2 = signal.butter(4, min(cutoff_high / nyq, 0.99), btype="low")
    filtered2 = signal.filtfilt(b2, a2, audio)
    alpha = 10 ** (-attenuation_db / 40)
    return ((1 - alpha) * filtered + alpha * filtered2).astype(np.float32)


def apply_lowfreq_boost(audio, sr, freq_low, freq_high, boost_db):
    nyq = sr / 2.0
    b, a = signal.butter(4, [freq_low / nyq, min(freq_high / nyq, 0.99)], btype="band")
    band = signal.filtfilt(b, a, audio)
    gain = 10 ** (boost_db / 20) - 1
    return (audio + gain * band).astype(np.float32)


def apply_resonance_peak(audio, sr, freq, q, boost_db):
    w0 = min(freq / (sr / 2.0), 0.99)
    A = 10 ** (boost_db / 40)
    bw = w0 / q
    b0, b2 = 1 + A * bw, 1 - A * bw
    a0, a2 = 1 + bw / A, 1 - bw / A
    b = np.array([b0, -2 * np.cos(np.pi * w0), b2]) / a0
    a = np.array([1.0, -2 * np.cos(np.pi * w0) / a0, a2 / a0])
    try:
        return signal.lfilter(b, a, audio).astype(np.float32)
    except Exception:
        return audio


def add_gaussian_noise(audio, noise_scale, snr_db_min, snr_db_max):
    target_snr = random.uniform(snr_db_min, snr_db_max)
    signal_rms = np.sqrt(np.mean(audio ** 2))
    if signal_rms < 1e-8:
        return audio
    noise_rms_target = signal_rms / (10 ** (target_snr / 20))
    noise = np.random.normal(0, noise_scale, len(audio))
    noise_rms_actual = np.sqrt(np.mean(noise ** 2))
    if noise_rms_actual > 1e-8:
        noise = noise * (noise_rms_target / noise_rms_actual)
    noisy = audio + noise
    max_val = np.max(np.abs(noisy))
    if max_val > 0.99:
        noisy = noisy * (0.99 / max_val)
    return noisy.astype(np.float32)


def normalize_loudness(audio, target_db=-20.0):
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < 1e-8:
        return audio
    gain = (10 ** (target_db / 20)) / rms
    audio = audio * gain
    max_val = np.max(np.abs(audio))
    if max_val > 0.99:
        audio = audio * (0.99 / max_val)
    return audio.astype(np.float32)


def process_file(input_path, output_path, p=PARAMS):
    """오디오 파일에 외이도 가공을 적용해 16kHz PCM_16 wav로 저장."""
    audio, sr = librosa.load(input_path, sr=p["target_sr"], mono=True)
    audio = apply_lowfreq_boost(audio, sr, p["lp_boost_low"], p["lp_boost_high"], p["lp_boost_db"])
    audio = apply_lowpass_filter(audio, sr, p["hp_cutoff_low"], p["hp_cutoff_high"], p["hp_attenuation"])
    audio = apply_resonance_peak(audio, sr, p["resonance_freq"], p["resonance_q"], p["resonance_db"])
    audio = add_gaussian_noise(audio, p["noise_scale"], p["noise_db_min"], p["noise_db_max"])
    audio = normalize_loudness(audio, target_db=-20.0)
    sf.write(output_path, audio, p["target_sr"], subtype="PCM_16")
    return output_path
