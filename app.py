import streamlit as st
import torch
import torch.nn as nn

# ==========================================
# 1. TAMPILAN HALAMAN WEBSITE
# ==========================================
st.set_page_config(page_title="Mini Gemini AI", page_icon="🤖")
st.title("🤖 Mini Gemini Website")
st.write("Selamat datang! Ini adalah AI buatan saya yang bisa mengetik otomatis.")

# ==========================================
# 2. OTAK AI (Sama seperti di Colab tadi)
# ==========================================
teks_belajar = """
halo dunia ai. saya adalah kecerdasan buatan yang sedang belajar. 
saya bisa membaca teks dan mencoba menebak kata berikutnya. 
teknologi ini sangat luar biasa dan masa depan ada di tangan kecerdasan buatan. 
mari kita belajar membuat kode pemrograman bersama-sama di sini.
"""

kata_kata = teks_belajar.lower().split()
kata_unik = sorted(list(set(kata_kata)))
kata_ke_angka = {kata: i for i, kata in enumerate(kata_unik)}
angka_ke_kata = {i: kata for i, kata in enumerate(kata_unik)}
ukuran_kosakata = len(kata_unik)
panjang_konteks = 3

class MiniGemini(nn.Module):
    def __init__(self, ukuran_kosakata, dimensi_kembar):
        super(MiniGemini, self).__init__()
        self.embedding = nn.Embedding(ukuran_kosakata, dimensi_kembar)
        self.lstm = nn.LSTM(dimensi_kembar, 64, batch_first=True)
        self.linear = nn.Linear(64, ukuran_kosakata)
        
    def forward(self, x):
        out = self.embedding(x)
        out, _ = self.lstm(out)
        out = self.linear(out[:, -1, :])
        return out

# Melatih AI secara instan saat web dibuka
@st.cache_resource
def latih_ai():
    data_angka = [kata_ke_angka[k] for k in kata_kata]
    X, y = [], []
    for i in range(len(data_angka) - panjang_konteks):
        X.append(data_angka[i:i+panjang_konteks])
        y.append(data_angka[i+panjang_konteks])
    X = torch.tensor(X, dtype=torch.long)
    y = torch.tensor(y, dtype=torch.long)
    
    model = MiniGemini(ukuran_kosakata, dimensi_kembar=32)
    kriteria_error = nn.CrossEntropyLoss()
    pengoptimasi = torch.optim.Adam(model.parameters(), lr=0.01)
    
    for epoch in range(200):
        pengoptimasi.zero_grad()
        loss = kriteria_error(model(X), y)
        loss.backward()
        pengoptimasi.step()
    return model

model = latih_ai()

# ==========================================
# 3. INTERAKSI USER DI WEBSITE
# ==========================================
# Kolom tempat orang mengetik prompt di web
user_input = st.text_input("Ketik 3 kata pancingan (Contoh: saya adalah kecerdasan):", "saya adalah kecerdasan")

# Tombol untuk menyuruh AI berpikir
if st.button("Generate Teks"):
    kata_input = user_input.lower().split()
    
    # Validasi apakah kata yang diketik ada di memori AI
    terjadi_error = False
    for k in kata_input[-panjang_konteks:]:
        if k not in kata_ke_angka:
            st.error(f"Kata '{k}' tidak ada dalam memori bacaan AI. Coba kata lain!")
            terjadi_error = True
            break
            
    if not terjadi_error:
        hasil_teks = list(kata_input)
        with torch.no_grad():
            for _ in range(5):
                angka_input = [kata_ke_angka[k] for k in kata_input[-panjang_konteks:]]
                tensor_input = torch.tensor([angka_input], dtype=torch.long)
                output = model(tensor_input)
                id_kata_terpilih = torch.argmax(output, dim=1).item()
                kata_terpilih = angka_ke_kata[id_kata_terpilih]
                hasil_teks.append(kata_terpilih)
                kata_input.append(kata_terpilih)
        
        # Tampilkan hasil ketikan AI di layar website
        st.success(" ".join(hasil_teks))
