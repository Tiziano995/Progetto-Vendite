import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============================
# PARTE 1 – CREAZIONE DATASET (senza random)
# ============================

# Creo 35 date consecutive
date_range = pd.date_range(start="2023-09-01", periods=35)

negozi = ["Milano", "Roma", "Napoli", "Torino", "Bologna"]
prodotti = ["Smartphone", "Laptop", "TV", "Cuffie", "Smartwatch", "Tablet", "Console"]

# Prezzi fissi
prezzi = {
    "Smartphone": 499.99,
    "Laptop": 899.50,
    "TV": 699.00,
    "Cuffie": 79.99,
    "Smartwatch": 199.99,
    "Tablet": 349.99,
    "Console": 399.99
}

righe = []
for i, data in enumerate(date_range):

    # selezione ciclica del negozio
    negozio = negozi[i % len(negozi)]

    # selezione ciclica del prodotto
    prodotto = prodotti[i % len(prodotti)]

    # quantità deterministica (varia ciclicamente)
    quantita = (i % 7) + 1    # valori da 1 a 7

    # prezzo fisso dalla mappa
    prezzo = prezzi[prodotto]

    righe.append([
        data.strftime("%Y-%m-%d"),
        negozio,
        prodotto,
        quantita,
        prezzo
    ])

df = pd.DataFrame(righe, columns=["Data", "Negozio", "Prodotto", "Quantità", "Prezzo_unitario"])

# salvo dataset iniziale
df.to_csv("vendite.csv", index=False)


# ============================
# PARTE 2 – IMPORTAZIONE DATI
# ============================

df = pd.read_csv("vendite.csv", parse_dates=["Data"])

print("\nPrime 5 righe:")
print(df.head())

print("\nShape:")
print(df.shape)

print("\nInfo DataFrame:")
df.info()


# ============================
# PARTE 3 – ELABORAZIONI PANDAS
# ============================

df["Incasso"] = df["Quantità"] * df["Prezzo_unitario"]

incasso_totale = df["Incasso"].sum()
print(f"\nIncasso totale catena: {incasso_totale:.2f} €")

incasso_medio_negozio = df.groupby("Negozio")["Incasso"].sum().mean()
print(f"Incasso medio per negozio: {incasso_medio_negozio:.2f} €")

prodotti_top3 = df.groupby("Prodotto")["Quantità"].sum().sort_values(ascending=False).head(3)
print("\nTop 3 prodotti per quantità totale:")
print(prodotti_top3)

print("\nIncasso medio per Negozio e Prodotto (primi risultati):")
print(df.groupby(["Negozio", "Prodotto"])["Incasso"].mean().reset_index().head())


# ============================
# PARTE 4 – ANALISI NUMPY
# ============================

quantita_array = df["Quantità"].to_numpy()

media_q = quantita_array.mean()
min_q = quantita_array.min()
max_q = quantita_array.max()
std_q = quantita_array.std()

perc_sopra_media = (quantita_array > media_q).sum() / len(quantita_array) * 100

print("\nStatistiche Quantità:")
print(f"Media: {media_q:.2f}, Min: {min_q}, Max: {max_q}, Std: {std_q:.2f}")
print(f"Percentuale sopra media: {perc_sopra_media:.1f}%")

# verifica incasso via NumPy
arr = df[["Quantità", "Prezzo_unitario"]].to_numpy()
inc_np = arr[:, 0] * arr[:, 1]

if np.allclose(inc_np, df["Incasso"].to_numpy()):
    print("\nVerifica NumPy: OK, incassi corretti.")


# ============================
# PARTE 5 – GRAFICI MATPLOTLIB
# ============================

# Incasso per negozio
plt.figure()
df.groupby("Negozio")["Incasso"].sum().plot(kind="bar")
plt.title("Incasso totale per negozio")
plt.xlabel("Negozio")
plt.ylabel("Incasso (€)")
plt.tight_layout()
plt.show()

# Incassi per prodotto
plt.figure()
df.groupby("Prodotto")["Incasso"].sum().plot(kind="pie", autopct="%1.1f%%", ylabel="")
plt.title("Percentuale incassi per prodotto")
plt.tight_layout()
plt.show()

# Andamento giornaliero
plt.figure()
df.groupby("Data")["Incasso"].sum().plot(marker="o")
plt.title("Andamento giornaliero incassi")
plt.xlabel("Data")
plt.ylabel("Incasso (€)")
plt.tight_layout()
plt.show()


# ============================
# PARTE 6 – CATEGORIE PRODOTTO
# ============================

categorie = {
    "Smartphone": "Informatica",
    "Laptop": "Informatica",
    "Tablet": "Informatica",
    "Cuffie": "Accessori",
    "Smartwatch": "Accessori",
    "TV": "Elettrodomestici",
    "Console": "Elettronica"
}

df["Categoria"] = df["Prodotto"].map(categorie)

riepilogo_cat = df.groupby("Categoria").agg(
    Incasso_totale=("Incasso", "sum"),
    Quantità_media=("Quantità", "mean")
).reset_index()

print("\nRiepilogo per categoria:")
print(riepilogo_cat)

df.to_csv("vendite_analizzate.csv", index=False)
print("\nFile 'vendite_analizzate.csv' salvato correttamente.")
