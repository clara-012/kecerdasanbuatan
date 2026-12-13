"""Membuat dataset simulasi ulasan pembelajaran (Positif / Netral / Negatif).

Kalimat dirangkai dari pola (template) bahasa Indonesia sehari-hari, ditambah noise
(kata acak dihilangkan, sebagian label tertukar) agar tidak terlalu sempurna.
Dataset HANYA untuk prototipe pembelajaran, bukan ulasan asli.
Jalankan: python generate_data.py
"""
import random
import pandas as pd

random.seed(2026)

ASPEK = [
    "materi", "penjelasan guru", "tugas", "aplikasi belajar", "koneksi internet",
    "jadwal pelajaran", "video pembelajaran", "ujian online", "diskusi kelas", "modul",
    "praktikum", "kuis harian", "forum tanya jawab", "slide presentasi",
]
POSITIF = [
    "sangat jelas dan mudah dipahami", "menarik dan membantu saya belajar", "keren, saya jadi paham",
    "bagus sekali dan interaktif", "menyenangkan dan tidak membosankan", "sangat membantu pemahaman saya",
    "rapi dan mudah diikuti", "luar biasa, terima kasih", "seru banget dan bermanfaat",
    "jelas, tidak ribet, dan lancar", "memotivasi saya untuk belajar lebih giat", "mantap, saya suka",
    "tidak membosankan sama sekali", "sudah sangat baik dan memuaskan", "gampang dimengerti",
]
NEGATIF = [
    "membingungkan dan sulit dipahami", "terlalu cepat sehingga saya tertinggal", "sering error dan menyebalkan",
    "membosankan sekali", "mengecewakan dan tidak membantu", "terlalu banyak dan melelahkan",
    "lambat dan sering terputus", "berantakan dan tidak jelas", "tidak jelas dan bikin pusing",
    "buruk banget, saya kesulitan", "tidak membantu sama sekali", "gak nyambung dan bikin bingung",
    "bikin stres dan tidak nyaman", "sangat mengecewakan", "susah dimengerti dan ribet",
]
NETRAL = [
    "biasa saja", "cukup standar", "lumayan, tidak ada yang istimewa",
    "tidak terlalu bagus dan tidak terlalu buruk", "seperti pada umumnya", "cukup memadai",
    "ya begitulah, biasa saja", "datar saja menurut saya", "tidak ada perubahan berarti",
    "sedang-sedang saja", "cukup oke tapi tidak spesial", "lumayan lah",
]
POLA = [
    "{a} {p}.", "Menurut saya {a} {p}.", "Jujur, {a} {p}.", "{a} minggu ini {p}.",
    "Saya merasa {a} {p}.", "Untuk pertemuan kemarin, {a} {p}.", "Kalau boleh jujur {a} {p}",
    "{a} di kelas kami {p}.", "Pendapat saya, {a} itu {p}.", "{a} semester ini {p} banget.",
]
INT = ["", "", "", "sangat ", "agak ", "benar-benar "]

def kalimat(label):
    a = random.choice(ASPEK)
    if label == "Campuran":
        a2 = random.choice([x for x in ASPEK if x != a])
        return f"{a.capitalize()} {random.choice(POSITIF)}, tetapi {a2} {random.choice(NEGATIF)}."
    kamus = {"Positif": POSITIF, "Negatif": NEGATIF, "Netral": NETRAL}
    p = random.choice(kamus[label])
    return random.choice(POLA).format(a=a, p=p).replace("  ", " ")

def noise(teks):
    kata = teks.split()
    if len(kata) > 5 and random.random() < 0.25:
        del kata[random.randrange(len(kata))]
    return " ".join(kata)

baris = []
for label, n in [("Positif", 640), ("Negatif", 640), ("Netral", 480)]:
    for _ in range(n):
        baris.append((noise(kalimat(label)), label))
for _ in range(160):               # ulasan campuran dianggap Netral
    baris.append((noise(kalimat("Campuran")), "Netral"))

random.shuffle(baris)
df = pd.DataFrame(baris, columns=["ulasan", "sentimen"]).drop_duplicates("ulasan")
# 4% label noise agar akurasi realistis
idx = df.sample(frac=0.04, random_state=1).index
lab = ["Positif", "Netral", "Negatif"]
df.loc[idx, "sentimen"] = [random.choice([l for l in lab if l != s]) for s in df.loc[idx, "sentimen"]]
df.to_csv("data/dataset_ulasan.csv", index=False)
print(df.shape, df["sentimen"].value_counts().to_dict())
