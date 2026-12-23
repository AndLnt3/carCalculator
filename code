# Retea neuronala care estimeaza pretul tinand cont de model
import csv
import os
import numpy as np

FISIER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "anunturi_antara.csv")
rng = np.random.default_rng(1)

# Daca nu exista anunturi.csv, cream unul cu DATE INVENTATE (nu preturi reale)
if not os.path.exists(FISIER):
    baza = {"Golf": 25000, "Logan": 14000, "BMW Seria 3": 42000, "Opel Antara": 27000}
    with open(FISIER, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "an", "km", "motor", "pret"])
        for _ in range(800):
            model = str(rng.choice(list(baza)))
            an = int(rng.integers(2005, 2026))
            km = int(rng.integers(5, 350)) * 1000
            motor = int(rng.choice([1000, 1400, 1600, 2000]))
            if model == "Opel Antara":  # fabricata 2006-2015, motoare mai mari
                an = int(rng.integers(2007, 2016))
                motor = int(rng.choice([2000, 2200, 2400]))
            pret = baza[model] * 0.9 ** (2026 - an) * np.exp(-km / 600000) * (motor / 1600) ** 0.5
            w.writerow([model, an, km, motor, round(pret * rng.normal(1, 0.05))])

with open(FISIER, newline="", encoding="utf-8-sig") as f:
    date = list(csv.DictReader(f))

modele = sorted({r["model"] for r in date})
numere = np.array([[r["an"], r["km"], r["motor"]] for r in date], dtype=float)
medie, abatere = numere.mean(axis=0), numere.std(axis=0) + 1e-8

def intrare(model, an, km, motor):
    one_hot = [1.0 if model == m else 0.0 for m in modele]
    return np.concatenate([(np.array([an, km, motor]) - medie) / abatere, one_hot])

X = np.array([intrare(r["model"], float(r["an"]), float(r["km"]), float(r["motor"])) for r in date])
y = np.log([float(r["pret"]) for r in date]).reshape(-1, 1)
y_medie = y.mean()
y = y - y_medie
n = len(date)

# Punem deoparte 20% din date: reteaua nu le vede la antrenare
ordine = rng.permutation(n)
taietura = int(0.8 * n)
antrenare, test = ordine[:taietura], ordine[taietura:]
X_test, y_test = X[test], y[test]
X, y = X[antrenare], y[antrenare]
n = len(antrenare)
CATE = 200

X, y = X[:CATE], y[:CATE]
n = CATE

W1, b1 = rng.normal(size=(X.shape[1], 64)) * 0.4, np.zeros((1, 64))
W2, b2 = rng.normal(size=(64, 1)) * 0.25, np.zeros((1, 1))
rata = 0.05

for epoca in range(10001):
    a1 = np.tanh(X @ W1 + b1)
    out = a1 @ W2 + b2
    d2 = (out - y) / n
    d1 = (d2 @ W2.T) * (1 - a1 ** 2)
    W2 -= rata * a1.T @ d2
    b2 -= rata * d2.sum(axis=0, keepdims=True)
    W1 -= rata * X.T @ d1
    b1 -= rata * d1.sum(axis=0, keepdims=True)
    if epoca % 2000 == 0:
        print(f"epoca {epoca}: eroare {np.mean((out - y) ** 2):.4f}")

# Verificam reteaua pe datele pe care nu le-a vazut
out_test = np.tanh(X_test @ W1 + b1) @ W2 + b2
print(f"\nEroare la antrenare ({n} masini): {np.mean((np.tanh(X @ W1 + b1) @ W2 + b2 - y) ** 2):.4f}")
print(f"Eroare la test ({len(test)} masini): {np.mean((out_test - y_test) ** 2):.4f}")

def estimeaza(model, an, km, motor):
    if model not in modele:
        raise ValueError(f"Model necunoscut. Alege din: {modele}")
    x = intrare(model, an, km, motor).reshape(1, -1)
    return np.exp((np.tanh(x @ W1 + b1) @ W2 + b2)[0, 0] + y_medie)

print("\nModele:", ", ".join(modele))
model = input("Model: ").strip()
an = int(input("An: "))
km = int(input("Kilometri: "))
motor = int(input("Motor (cm3): "))

print(f"Pret estimat: {estimeaza(model, an, km, motor):.0f} euro")
