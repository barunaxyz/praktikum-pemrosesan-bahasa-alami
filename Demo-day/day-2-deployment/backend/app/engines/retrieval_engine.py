"""Engine inferensi berbasis Retrieval (TF-IDF) sebagai alternatif cepat."""
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.app.config import CHATBOT_ROOT
from backend.app.engines.base import ChatEngine


class RetrievalChatEngine(ChatEngine):
    name = "retrieval"

    def __init__(self):
        self.dataset_path = CHATBOT_ROOT / "Demo-day" / "day-1-development" / "data" / "dialog_transformer.txt"
        self.vectorizer = TfidfVectorizer()
        self.questions = []
        self.answers = []
        self.tfidf_matrix = None

    def load(self) -> None:
        if not self.dataset_path.is_file():
            # Coba path alternatif jika dijalankan dari tempat berbeda
            alt_path = Path("../../Demo-day/day-1-development/data/dialog_transformer.txt").resolve()
            if alt_path.is_file():
                self.dataset_path = alt_path
            else:
                raise FileNotFoundError(f"Dataset tidak ditemukan di {self.dataset_path} atau {alt_path}")

        with open(self.dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                if "|" in line:
                    q, a = line.strip().split("|", 1)
                    if q and a:
                        self.questions.append(q)
                        self.answers.append(a)

        if not self.questions:
            raise ValueError("Dataset kosong atau format tidak valid (butuh pertanyaan|jawaban).")

        self.tfidf_matrix = self.vectorizer.fit_transform(self.questions)

    def reply(self, message: str, **kwargs) -> str:
        text = message.strip()
        if not text:
            return "Silakan kirim pesan yang tidak kosong."

        # Ubah input pengguna ke vektor TF-IDF
        user_vec = self.vectorizer.transform([text])
        
        # Hitung cosine similarity dengan semua pertanyaan di dataset
        similarities = cosine_similarity(user_vec, self.tfidf_matrix).flatten()
        
        # Cari indeks dengan kemiripan tertinggi
        best_idx = similarities.argmax()
        best_score = similarities[best_idx]

        # Jika kemiripan terlalu rendah, berikan jawaban default
        if best_score < 0.2:
            return "Maaf, saya kurang mengerti. Bisa diperjelas pertanyaannya?"

        return self.answers[best_idx]
