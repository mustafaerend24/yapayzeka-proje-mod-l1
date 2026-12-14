import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import stft
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.svm import SVC

from config import FIG_DIR, FS, RANDOM_STATE, REPORT_DIR
from preprocessing import prepare_datasets

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ECG1DCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        return self.fc(self.net(x).squeeze(-1)).squeeze(-1)


def train_1d_cnn(X_tr, y_tr, X_te, epochs=18, batch_size=64):
    ds = torch.utils.data.TensorDataset(
        torch.tensor(X_tr[:, None, :], dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32)
    )
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)
    model = ECG1DCNN().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    model.train()
    for _ in range(epochs):
        for bx, by in dl:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            loss_fn(model(bx), by).backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_te[:, None, :], dtype=torch.float32).to(DEVICE))
        proba = torch.sigmoid(logits).cpu().numpy()
    return proba


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    data = prepare_datasets()
    data["sig_metrics"].to_csv(REPORT_DIR / "signal_quality_metrics.csv", index=False)
    print("Sinyal Gurultu Giderme Metrikleri:\n", data["sig_metrics"].round(3).to_string(index=False))

    # 1. Gorsel: Gurultulu vs Filtreli EKG Sinyali ve Spektrogram
    t = np.arange(data["X_clean_te"].shape[1]) / FS
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(t, data["X_noisy_te"][0], label="Gurultulu Sinyal", alpha=0.6, color="#95a5a6")
    ax[0].plot(t, data["X_filt_te"][0], label="Butterworth Filtreli (0.5-40 Hz)", color="#1f4e78", lw=1.6)
    ax[0].plot(t, data["X_clean_te"][0], "--", label="Referans Temiz EKG", color="#c0392b", lw=1.2)
    ax[0].set(xlabel="Zaman (sn)", ylabel="Genlik (mV)", title="EKG Sinyali: Band-Pass Filtreleme")
    ax[0].legend(fontsize=8)

    f_stft, t_stft, Zxx = stft(data["X_filt_te"][0], fs=FS, nperseg=32, noverlap=24)
    im = ax[1].pcolormesh(t_stft, f_stft, np.abs(Zxx), shading="gouraud", cmap="viridis")
    ax[1].set(xlabel="Zaman (sn)", ylabel="Frekans (Hz)", title="Filtreli EKG Spektrogrami (STFT)")
    plt.colorbar(im, ax=ax[1], label="Genlik")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "signal_and_spectrogram.png", dpi=200)
    plt.close()

    # 2. Modellerin Egitimi ve Karsilastirmasi
    y_tr, y_te = data["y_train"], data["y_test"]
    rf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(data["X_tr_feat"], y_tr)
    proba_rf = rf.predict_proba(data["X_te_feat"])[:, 1]

    svm = SVC(kernel="rbf", C=3.0, probability=True, random_state=RANDOM_STATE)
    svm.fit(data["X_tr_feat"], y_tr)
    proba_svm = svm.predict_proba(data["X_te_feat"])[:, 1]

    proba_cnn = train_1d_cnn(data["X_tr_seq"], y_tr, data["X_te_seq"])

    results = []
    probas = {
        "FFT + Random Forest": proba_rf,
        "FFT + SVM (RBF)": proba_svm,
        "Derin Ogrenme: 1D-CNN": proba_cnn,
    }
    for name, pr in probas.items():
        pred = (pr >= 0.5).astype(int)
        results.append({
            "Model": name,
            "Precision": precision_score(y_te, pred),
            "Recall": recall_score(y_te, pred),
            "F1_Score": f1_score(y_te, pred),
            "ROC_AUC": roc_auc_score(y_te, pr),
        })
    res_df = pd.DataFrame(results)
    res_df.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    print("\nTest Seti Model Karsilastirmasi:\n", res_df.round(4).to_string(index=False))

    # Hata Analizi: Confusion Matrix (1D-CNN vs Random Forest)
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4))
    for a, (name, pr) in zip(ax, [("FFT + Random Forest", proba_rf), ("Derin Ogrenme: 1D-CNN", proba_cnn)]):
        ConfusionMatrixDisplay.from_predictions(
            y_te, (pr >= 0.5).astype(int), display_labels=["Normal", "Aritmi"],
            cmap="Blues", colorbar=False, ax=a
        )
        a.set_title(name)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "confusion_matrices.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
