import io
import zipfile
import urllib.request
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, stft
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import FS, RAW_DIR, RANDOM_STATE, TEST_SIZE


def download_and_load_ecg():
    """UCR / PhysioNet ECG5000 veri setini otomatik indirir ve yukler."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = RAW_DIR / "ecg5000.npz"
    if not cache_file.exists():
        url = "https://www.timeseriesclassification.com/aeon-toolkit/ECG5000.zip"
        req = urllib.request.urlopen(url, timeout=30)
        zf = zipfile.ZipFile(io.BytesIO(req.read()))
        train_txt = zf.read("ECG5000_TRAIN.txt").decode("utf-8")
        test_txt = zf.read("ECG5000_TEST.txt").decode("utf-8")
        tr = np.loadtxt(io.StringIO(train_txt))
        te = np.loadtxt(io.StringIO(test_txt))
        data = np.vstack([tr, te])
        y_raw = data[:, 0].astype(int)
        X_clean = data[:, 1:]
        # Sinif 1: Normal Sinus Ritmi (0), Sinif 2..5: Anormal / Aritmi (1)
        y = (y_raw != 1).astype(int)
        np.savez(cache_file, X=X_clean, y=y)
    loaded = np.load(cache_file)
    return loaded["X"], loaded["y"]


def butter_bandpass_filter(signals: np.ndarray, lowcut=0.5, highcut=40.0, fs=FS, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return filtfilt(b, a, signals, axis=1)


def add_realistic_noise(signals: np.ndarray, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    t = np.arange(signals.shape[1]) / FS
    baseline = 0.25 * np.sin(2 * np.pi * 0.2 * t)[None, :]  # dusuk frekansli solunum kaymasi
    hf_noise = rng.normal(0, 0.22, size=signals.shape)         # yuksek frekansli olcum gurultusu
    return signals + baseline + hf_noise


def compute_signal_quality_metrics(clean: np.ndarray, noisy: np.ndarray, denoised: np.ndarray):
    def snr_db(ref, est):
        p_sig = np.mean(ref ** 2, axis=1)
        p_err = np.mean((ref - est) ** 2, axis=1) + 1e-12
        return float(np.mean(10.0 * np.log10(p_sig / p_err)))

    def spectral_convergence(ref, est):
        mag_ref = np.abs(np.fft.rfft(ref, axis=1))
        mag_est = np.abs(np.fft.rfft(est, axis=1))
        num = np.linalg.norm(mag_ref - mag_est, axis=1)
        den = np.linalg.norm(mag_ref, axis=1) + 1e-12
        return float(np.mean(num / den))

    def dtw_distance(s1, s2):
        n, m = len(s1), len(s2)
        cost = np.full((n + 1, m + 1), np.inf)
        cost[0, 0] = 0.0
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                d = abs(s1[i - 1] - s2[j - 1])
                cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
        return cost[n, m] / (n + m)

    # Ilk 150 test sinyali uzerinde ortalama DTW mesafesi
    dtw_noisy = float(np.mean([dtw_distance(clean[i], noisy[i]) for i in range(min(150, len(clean)))]))
    dtw_filt = float(np.mean([dtw_distance(clean[i], denoised[i]) for i in range(min(150, len(clean)))]))

    return pd.DataFrame([
        {"Durum": "Gurultulu Ham Sinyal", "SNR_dB": snr_db(clean, noisy),
         "Spektral_Yakinsama": spectral_convergence(clean, noisy), "DTW_Mesafesi": dtw_noisy},
        {"Durum": "Butterworth Band-Pass Filtreli", "SNR_dB": snr_db(clean, denoised),
         "Spektral_Yakinsama": spectral_convergence(clean, denoised), "DTW_Mesafesi": dtw_filt},
    ])


def extract_fft_and_time_features(signals: np.ndarray):
    """Hanning pencereleme + FFT genlik spektrumu + zaman domeni istatistikleri."""
    N = signals.shape[1]
    win = np.hanning(N)[None, :]
    fft_mag = np.abs(np.fft.rfft(signals * win, axis=1))
    freqs = np.fft.rfftfreq(N, d=1.0 / FS)

    # Zaman domeni ozellikleri
    t_mean = signals.mean(axis=1, keepdims=True)
    t_std = signals.std(axis=1, keepdims=True)
    t_max = signals.max(axis=1, keepdims=True)
    t_min = signals.min(axis=1, keepdims=True)
    t_rms = np.sqrt(np.mean(signals ** 2, axis=1, keepdims=True))
    t_ptp = t_max - t_min

    X_feat = np.hstack([fft_mag, t_mean, t_std, t_max, t_min, t_rms, t_ptp])
    feat_names = [f"FFT_{f:.1f}Hz" for f in freqs] + [
        "Time_Mean", "Time_Std", "Time_Max", "Time_Min", "Time_RMS", "Time_PeakToPeak"
    ]
    return X_feat, feat_names, freqs


def prepare_datasets():
    X_clean, y = download_and_load_ecg()
    X_noisy = add_realistic_noise(X_clean)
    X_filt = butter_bandpass_filter(X_noisy)

    # Data leakage onleme: once stratified train/test ayrimi
    idx = np.arange(len(y))
    tr_idx, te_idx = train_test_split(idx, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    sig_metrics = compute_signal_quality_metrics(X_clean[te_idx], X_noisy[te_idx], X_filt[te_idx])

    # 1D-CNN icin zaman serisi olcekleme (yalnizca train'de fit)
    seq_scaler = StandardScaler()
    X_tr_seq = seq_scaler.fit_transform(X_filt[tr_idx])
    X_te_seq = seq_scaler.transform(X_filt[te_idx])

    # Klasik ML (RF / SVM) icin FFT + zaman ozellikleri (yalnizca train'de fit)
    X_all_feat, feat_names, freqs = extract_fft_and_time_features(X_filt)
    feat_scaler = StandardScaler()
    X_tr_feat = feat_scaler.fit_transform(X_all_feat[tr_idx])
    X_te_feat = feat_scaler.transform(X_all_feat[te_idx])

    return {
        "X_clean_te": X_clean[te_idx], "X_noisy_te": X_noisy[te_idx], "X_filt_te": X_filt[te_idx],
        "X_tr_seq": X_tr_seq, "X_te_seq": X_te_seq,
        "X_tr_feat": X_tr_feat, "X_te_feat": X_te_feat,
        "y_train": y[tr_idx], "y_test": y[te_idx],
        "feat_names": feat_names, "freqs": freqs, "sig_metrics": sig_metrics
    }
