import os
from datasets import load_dataset
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def main():
    print("--- Step 1: Memuat & Memotong Dataset ---")
    # Load dataset
    dataset = load_dataset("ronnieaban/alquran", split="train")

    raw_documents = []
    for row in dataset:
        # Menggunakan metode .get() yang sesuai dengan kolom asli dataset 'ronnieaban/alquran'
        surah_name = row.get('surah_latin', 'Tidak Diketahui')
        verse_num = str(row.get('ayah', '-'))
        arabic_text = row.get('arabic', '')
        translation = row.get('translation', '')
        tafsir = row.get('tafsir_wajiz', row.get('tafsir_tahlili', 'Tidak ada tafsir.'))

        # Gabungkan konten menjadi satu kesatuan konteks ayat
        page_content = (
            f"Surah: {surah_name} (Ayat {verse_num})\n"
            f"Teks Arab: {arabic_text}\n"
            f"Terjemahan: {translation}\n"
            f"Tafsir: {tafsir}"
        )

        metadata = {"surah": surah_name, "ayat": verse_num}
        raw_documents.append(Document(page_content=page_content, metadata=metadata))

    # Lakukan chunking berbasis karakter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )

    docs = text_splitter.split_documents(raw_documents)
    print(f"Selesai! Total dokumen mentah: {len(raw_documents)} ayat.")
    print(f"Total chunk setelah di-split: {len(docs)}")

    print("\n--- Step 2: Proses Embedding & Pembuatan Indeks FAISS ---")
    # Menggunakan model embedding multibahasa/Indonesia yang efisien
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    # Membangun Vector Store lokal dengan FAISS
    vector_store = FAISS.from_documents(docs, embedding_model)
    
    # Simpan index FAISS ke disk lokal
    save_path = "faiss_index"
    vector_store.save_local(save_path)
    
    print(f"Selesai! Indeks FAISS berhasil dibuat dan disimpan di folder '{save_path}'.")

if __name__ == "__main__":
    main()
