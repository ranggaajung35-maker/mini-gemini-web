import streamlit as st
from google import genai

# ==========================================
# 1. KONFIGURASI HALAMAN WEBSITE
# ==========================================
st.set_page_config(page_title="Rangga Chat AI", page_icon="💬", layout="centered")

st.title("💬 Rangga Chat AI")
st.write("Website AI ini tersambung langsung dengan otak Google Gemini asli. Tanyakan apa saja!")

# ==========================================
# 2. KONFIGURASI API KEY (KUNCI AKSES)
# ==========================================
# Taruh API Key panjang milikmu di dalam tanda kutip di bawah ini!
GEMINI_API_KEY = "AQ.Ab8RN6IIHAmRUFkOJleewa17t3sUC75tQXqqetyKeq219EqTsQ"

# Inisialisasi Client Gemini
try:
    client = genai.Client(api_key=GEMINI_API_KEY)
except Exception as e:
    st.error("Gagal menyambungkan ke Google AI. Pastikan API Key sudah benar.")

# ==========================================
# 3. FITUR CHAT/INTERAKSI USER
# ==========================================
user_input = st.text_area("Ketik pertanyaan kamu di sini:", placeholder="Contoh: Buatkan puisi tentang senja, atau Jelaskan teori relativitas...")

if st.button("Kirim ke AI"):
    if user_input.strip() == "":
        st.warning("Silakan ketik pertanyaan terlebih dahulu!")
    else:
        with st.spinner("AI sedang berpikir... Mohon tunggu..."):
            try:
                # Mengirim pertanyaan ke model Gemini paling pintar dan responsif
                response = client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=user_input,
                )
                
                # Menampilkan hasil jawaban ChatGPT/Gemini di layar website
                st.subheader("🤖 Jawaban AI:")
                st.write(response.text)
                
            except Exception as e:
                st.error(f"Terjadi kesalahan saat memproses jawaban: {e}")
