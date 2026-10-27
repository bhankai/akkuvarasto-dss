import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from pathlib import Path

JUURI = Path(__file__).resolve().parent.parent
TULOKSET = JUURI / "data" / "tulokset"
KUVAT = JUURI / "figures"
KUVAT.mkdir(exist_ok=True)

NIMET = {
    "reservit": "Reservihintojen vuosimuutos",
    "reservitaso": "Reservihintojen nykytaso",
    "taitotaso": "Operaattorin taitotaso",
    "spot": "Hintaerojen vuosimuutos",
    "lattia": "Reservihintojen lattia",
    "hyppy": "Romahduksen suuruus",
}
JARJESTYS = ["perus", "vaihtelu", "hidas", "romahdus", "nopea"]

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 11
pilkku = FuncFormatter(lambda x, _: f"{x:.1f}".replace(".", ","))

tulot = pd.read_csv(TULOKSET / "vuositulot.csv")
tulot = tulot[tulot["strategia"] == "molemmat"]
tulot["markkinatulo"] = tulot["tulo_eur"] / 1e6
summa = tulot.groupby(["ajo", "skenaario"], as_index=False)["markkinatulo"].sum()

parametrit = pd.read_csv(TULOKSET / "ajojen_parametrit.csv")
avaimet = [s for s in ["ajo", "skenaario"] if s in parametrit.columns]
data = summa.merge(parametrit, on=avaimet)
muuttujat = [s for s in parametrit.select_dtypes("number").columns if s not in avaimet]

rivit = []
for skenaario, ryhma in data.groupby("skenaario"):
    for m in muuttujat:
        x = ryhma[[m, "markkinatulo"]].dropna()
        if x[m].nunique() < 10:
            continue
        ala = x.loc[x[m] <= x[m].quantile(0.1), "markkinatulo"].mean()
        yla = x.loc[x[m] >= x[m].quantile(0.9), "markkinatulo"].mean()
        rho = x[m].rank().corr(x["markkinatulo"].rank())
        rivit.append({"skenaario": skenaario, "muuttuja": m, "ala": ala, "yla": yla,
                      "vaikutus": abs(yla - ala), "rho": rho})

tulos = pd.DataFrame(rivit).sort_values(["skenaario", "vaikutus"], ascending=[True, False])
keskiarvot = data.groupby("skenaario")["markkinatulo"].mean()
print(tulos.round(2).to_string(index=False))
print("\nSkenaarioiden keskiarvot, M€")
print(keskiarvot.round(2))
print(f"\nSkenaarioiden välinen ero {keskiarvot.max() - keskiarvot.min():.2f} M€")
tulos.to_csv(TULOKSET / "herkkyys.csv", index=False)

taulu = tulos.pivot(index="muuttuja", columns="skenaario", values="vaikutus").reindex(columns=JARJESTYS)
taulu = taulu.loc[taulu.max(axis=1).sort_values(ascending=False).index]
kuva, ax = plt.subplots(figsize=(8, 3.8))
ax.imshow(taulu.fillna(0).values, cmap="Blues", vmin=0, vmax=taulu.max().max() * 1.2, aspect="auto")
for i in range(taulu.shape[0]):
    for j in range(taulu.shape[1]):
        arvo = taulu.iloc[i, j]
        teksti = "–" if pd.isna(arvo) else f"{arvo:.1f}".replace(".", ",")
        vari = "white" if not pd.isna(arvo) and arvo > taulu.max().max() * 0.6 else "black"
        ax.text(j, i, teksti, ha="center", va="center", color=vari)
ax.set_xticks(range(taulu.shape[1]), [f"{s}\n{keskiarvot[s]:.1f} M€".replace(".", ",") for s in JARJESTYS])
ax.set_yticks(range(taulu.shape[0]), [NIMET.get(m, m) for m in taulu.index])
ax.tick_params(length=0)
for reuna in ax.spines.values():
    reuna.set_visible(False)
kuva.tight_layout()
kuva.savefig(KUVAT / "herkkyys_skenaariot.png", dpi=300)

perus = tulos[tulos["skenaario"] == "perus"].sort_values("vaikutus")
keski = keskiarvot["perus"]
y = range(len(perus))
kuva, ax = plt.subplots(figsize=(8, 3.2))
ax.barh(y, perus["ala"] - keski, left=keski, color="#9bb3d1", label="Parametri alimmassa 10 %:ssa")
ax.barh(y, perus["yla"] - keski, left=keski, color="#2f5d8a", label="Parametri ylimmässä 10 %:ssa")
ax.axvline(keski, color="black", linewidth=1)
ax.set_yticks(list(y), [NIMET.get(m, m) for m in perus["muuttuja"]])
ax.set_xlabel("15 vuoden markkinatulot, M€")
ax.xaxis.set_major_formatter(pilkku)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="lower right")
kuva.tight_layout()
kuva.savefig(KUVAT / "tornado_perus.png", dpi=300)
