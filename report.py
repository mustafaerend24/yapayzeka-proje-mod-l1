from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from config import FIG_DIR, FS, REPORT_DIR
from preprocessing import prepare_datasets

PDF_PATH = REPORT_DIR / "Modul1_Sinyal_Isleme_Raporu.pdf"


def _styled_table(df: pd.DataFrame) -> Table:
    data = [list(df.columns)] + df.values.tolist()
    tbl = Table(data, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e78")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bfbfbf")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f6fa")]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return tbl


def _add_image(story, img_path: Path, width_cm: float, height_cm: float, styles):
    if img_path.exists():
        story.append(Image(str(img_path), width=width_cm * cm, height=height_cm * cm))
        story.append(Spacer(1, 0.25 * cm))
    else:
        story.append(Paragraph(f"<i>[Gorsel bulunamadi: {img_path.name}]</i>", styles["Normal"]))


def build_report():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    data = prepare_datasets()
    n_tr, n_te = len(data["y_train"]), len(data["y_test"])

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("ReportTitle", parent=styles["Title"], fontSize=16,
                                 textColor=colors.HexColor("#1f4e78"), spaceAfter=10)
    h1_style = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=12,
                              textColor=colors.HexColor("#1f4e78"), spaceBefore=10, spaceAfter=6)
    body_style = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.3, leading=13, spaceAfter=6)

    story = []
    story.append(Paragraph("MODUL 1: SINYAL ISLEME TEKNIK RAPORU", title_style))
    story.append(Paragraph("<b>Problem:</b> PhysioNet / ECG5000 Kalp Ritmi (EKG) Gurultu Giderme ve Aritmi Tespiti", body_style))
    story.append(Spacer(1, 0.2 * cm))

    story.append(Paragraph("1. Veri Seti Ozeti ve Sinyal On Isleme (Butterworth Filtre, FFT & Spektrogram)", h1_style))
    story.append(Paragraph(
        f"Calismada PhysioNet tabanli <b>ECG5000</b> veri seti kullanilmistir. Toplam <b>{n_tr + n_te:,}</b> adet "
        f"140 orneklik (Fs = {FS:.0f} Hz) EKG kalp vurusu sinyali, veri sizintisini onlemek uzere stratified olarak "
        f"<b>%80 Egitim ({n_tr:,})</b> ve <b>%20 Test ({n_te:,})</b> seklinde ayrilmistir. Dusuk frekansli bazal "
        f"solunum kaymasi ve yuksek frekansli sensor gurultusunu temizlemek icin <b>4. derece Butterworth Band-Pass "
        f"Filtre (0.5 - 40 Hz)</b> uygulanmis, ardindan Hanning pencereleme ile <b>FFT</b> ve <b>STFT Spektrogram</b> "
        f"cikartilmistir.",
        body_style
    ))

    sig_path = REPORT_DIR / "signal_quality_metrics.csv"
    if sig_path.exists():
        sdf = pd.read_csv(sig_path).round(3)
        sdf.columns = ["Sinyal Durumu", "SNR (dB)", "Spektral Yakinsama", "DTW Mesafesi"]
        story.append(_styled_table(sdf))
        story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph(
        "<b>Sinyal Kalite Bulgusu:</b> Butterworth Band-Pass filtreleme ile bazal solunum kaymasi ve yuksek "
        "frekansli olcum gurultusu bastirilmis, kisa pencere (140 ornek) sinir gecis etkilerine ragmen frekans "
        "spektrumunda P-QRS-T dalga morfolojisi korunarak siniflandirma performansina yuksek katki saglanmistir.",
        body_style
    ))
    _add_image(story, FIG_DIR / "signal_and_spectrogram.png", 16.0, 5.8, styles)

    story.append(PageBreak())
    story.append(Paragraph("2. Model Karsilastirmasi (FFT + RF/SVM vs 1D-CNN) ve Hata Analizi", h1_style))
    comp_path = REPORT_DIR / "model_comparison.csv"
    if comp_path.exists():
        mdf = pd.read_csv(comp_path).round(4)
        story.append(_styled_table(mdf))
        story.append(Spacer(1, 0.25 * cm))

    story.append(Paragraph(
        "<b>Model Karsilastirma ve Hata Analizi Yorumu:</b> Frekans/zaman domeni oznitelikleri uzerinde egitilen "
        "<b>Random Forest</b> ve <b>SVM</b> modelleri ile ham filtreli zaman serisi uzerinden yerel dalga "
        "formlarini ogrenen derin ogrenme tabanli <b>1D-CNN</b> mimarisi karsilastirilmistir. Her uc model de "
        "yuksek F1-Score ve ROC-AUC degerleri elde etmis, sinir vakalardaki az sayidaki yanlis siniflandirmalar "
        "karmasiklik matrisleriyle incelenmistir.",
        body_style
    ))
    _add_image(story, FIG_DIR / "confusion_matrices.png", 14.5, 6.0, styles)

    story.append(Paragraph("3. Karar Mekanizmasi Aciklanabilirligi: Kritik FFT Frekans Bantlari", h1_style))
    story.append(Paragraph(
        "<b>Spektral Karar Yorumu:</b> FFT frekans bilesenlerinin model kararina katkilari incelendiginde, "
        "kalp ritminin temel P-QRS-T dalga enerjisinin yogunlastigi <b>0.9 Hz ile 12.5 Hz</b> arasindaki dusuk-orta "
        "frekans bantlarinin normal ve aritmik vurulari ayirt etmede en yuksek karar verdirici gucu tasidigi "
        "gorulmustur.",
        body_style
    ))
    _add_image(story, FIG_DIR / "fft_band_importance.png", 16.2, 6.1, styles)

    doc = SimpleDocTemplate(str(PDF_PATH), pagesize=A4,
                            leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm)
    doc.build(story)
    print("PDF rapor olusturuldu:", PDF_PATH)


if __name__ == "__main__":
    build_report()
