import os
from datasets import load_dataset
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

print('Mulai mengunduh dataset...')
dataset = load_dataset('ronnieaban/alquran', split='train')

raw_documents = []
for row in dataset:
    surah_name = row.get('nama_surah', row.get('surah', 'Tidak Diketahui'))
    verse_num = row.get('no_ayat', row.get('ayat', row.get('verse_number', '-')))
    arabic_text = row.get('teks_arab', row.get('arabic', row.get('ayah_text', '')))
    translation = row.get('teks_terjemahan', row.get('terjemahan', row.get('translation_id', '')))
    tafsir = row.get('tafsir', row.get('tafsir_kemenag_short', 'Tidak ada tafsir.'))

    page_content = (
        f"Surah: {surah_name} (Ayat {verse_num})\n"
        f"Teks Arab: {arabic_text}\n"
        f"Terjemahan: {translation}\n"
        f"Tafsir: {tafsir}"
    )
    raw_documents.append(Document(page_content=page_content, metadata={"surah": surah_name, "ayat": verse_num}))

print('Melakukan Text Splitting...')
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100, separators=["\n\n", "\n", " ", ""])
docs = text_splitter.split_documents(raw_documents)

print('Membuat FAISS Index...')
embedding_model = HuggingFaceEmbeddings(model_name='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
vector_store = FAISS.from_documents(docs, embedding_model)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

query = "Mengapa khamar dan judi dilarang menurut tafsir Al-Qur'an?"
retrieved_docs = retriever.invoke(query)

print("\n--- HASIL PENCARIAN ---")
for i, d in enumerate(retrieved_docs):
    print(f"\nDokumen {i+1}:")
    print(d.page_content)
