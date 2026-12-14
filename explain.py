import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from config import FIG_DIR, RANDOM_STATE, REPORT_DIR
from preprocessing import prepare_datasets


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = prepare_datasets()

    rf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(data["X_tr_feat"], data["y_train"])

    imp = pd.DataFrame({
        "Feature": data["feat_names"],
        "Importance": rf.feature_importances_
    }).sort_values("Importance", ascending=False)
    imp.to_csv(REPORT_DIR / "fft_feature_importance.csv", index=False)

    # Sadece FFT frekans bilesenlerinin spektral onem profili + En onemli 12 oznitelik
    n_fft = len(data["freqs"])
    fft_imp = rf.feature_importances_[:n_fft]

    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax[0].plot(data["freqs"], fft_imp, color="#c0392b", lw=1.6)
    ax[0].fill_between(data["freqs"], fft_imp, color="#c0392b", alpha=0.2)
    ax[0].set(xlabel="Frekans Bandi (Hz)", ylabel="Karar Onemi (Gini Importance)",
              title="FFT Frekans Bantlarinin Karar Verdiriciligi")

    top12 = imp.head(12).iloc[::-1]
    ax[1].barh(top12["Feature"], top12["Importance"], color="#3b6ea5")
    ax[1].set(xlabel="Onem Skoru", title="En Etkili 12 Frekans / Zaman Ozniteligi")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fft_band_importance.png", dpi=200)
    plt.close()
    print("En Kritik 8 Frekans / Sinyal Ozniteligi:\n", imp.head(8).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
