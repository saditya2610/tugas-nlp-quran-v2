import os
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain_community.vectorstores import FAISS
from rouge_score import rouge_scorer

# Set up page config
st.set_page_config(page_title="AI Tafsir Al-Qur'an", page_icon="📖", layout="wide")

# CSS Kustom untuk tampilan yang lebih modern & premium (Glassmorphism & Gradient)
st.markdown("""
<style>
    /* Mengubah warna latar belakang aplikasi */
    .stApp {
        background-color: #0d1117;
        color: #e6edf3;
    }
    
    /* Header aplikasi */
    h1 {
        color: #58a6ff;
        font-family: 'Inter', sans-serif;
    }

    /* Container untuk chat/pesan */
    .stChatMessage {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 10px;
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 1rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    /* Kustomisasi Sidebar */
    [data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    
    /* Tombol-tombol */
    .stButton>button {
        background: linear-gradient(90deg, #1f6feb 0%, #238636 100%);
        color: white;
        border: none;
        border-radius: 8px;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        opacity: 0.8;
        transform: scale(1.02);
    }
</style>
""", unsafe_allow_html=True)

st.title("📖 AI Tafsir Al-Qur'an RAG")
st.markdown("Asisten berbasis *Retrieval-Augmented Generation* untuk menjawab pertanyaan seputar Tafsir Al-Qur'an.")

# Konfigurasi Sidebar
with st.sidebar:
    st.header("⚙️ Konfigurasi Sistem")
    hf_token = st.text_input("Hugging Face API Token:", type="password", placeholder="hf_xxxxxxxxxxxxxxxxxxxxxx")
    st.markdown("---")
    st.info("💡 **Petunjuk:**\n"
            "1. Masukkan token Hugging Face Anda.\n"
            "2. Anda bisa mendapatkannya gratis di [hf.co/settings/tokens](https://huggingface.co/settings/tokens).\n"
            "3. Setelah token dimasukkan, Anda dapat mulai bertanya seputar tafsir Al-Qur'an.")

# Fungsi untuk memuat Vector Store
@st.cache_resource
def load_vector_store():
    index_path = "faiss_index"
    if not os.path.exists(index_path):
        return None
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    vector_store = FAISS.load_local(index_path, embedding_model, allow_dangerous_deserialization=True)
    return vector_store

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

vector_store = load_vector_store()

# Cek ketersediaan indeks secara global
if vector_store is None:
    st.error("⚠️ **Indeks FAISS tidak ditemukan!** Harap jalankan file `indexer.py` terlebih dahulu untuk membuat database pencarian lokal.")
    st.stop()

# Buat UI berbentuk Tabs
tab1, tab2 = st.tabs(["💬 Chatbot RAG", "📊 Evaluasi Sistem (RAG vs Murni LLM)"])

with tab1:
    # Inisialisasi session state untuk chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Tampilkan chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Input pesan pengguna
    if prompt := st.chat_input("Tanyakan sesuatu tentang Al-Qur'an (misal: Apa itu sabar?)..."):
        # Cek ketersediaan Token
        if not hf_token:
            st.warning("⚠️ Silakan masukkan Hugging Face API Token di menu Sidebar terlebih dahulu.")
            st.stop()
            
        os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

        # Tampilkan pesan user
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Inisialisasi RAG Chain
        try:
            llm_endpoint = HuggingFaceEndpoint(
                repo_id="Qwen/Qwen2.5-7B-Instruct",
                task="text-generation",
                max_new_tokens=512,
                temperature=0.2, 
                huggingfacehub_api_token=hf_token
            )
            llm = ChatHuggingFace(llm=llm_endpoint)
            retriever = vector_store.as_retriever(search_kwargs={"k": 3})
            
            rag_prompt = ChatPromptTemplate.from_messages([
                ("system", (
                    "Anda adalah asisten AI Tafsir Al-Qur'an yang andal dan jujur. "
                    "Tugas Anda adalah menjawab pertanyaan user dengan tegas dan HANYA berdasarkan pada teks konteks dokumen di bawah ini.\n"
                    "Jika informasi di dalam dokumen tidak memuat jawaban yang dicari, katakan dengan jujur bahwa Anda tidak menemukannya.\n\n"
                    "Konteks Dokumen Ayat & Tafsir:\n{context}"
                )),
                ("human", "{input}")
            ])
            
            rag_chain = (
                {"context": retriever | format_docs, "input": RunnablePassthrough()}
                | rag_prompt
                | llm
                | StrOutputParser()
            )
            
            with st.chat_message("assistant"):
                with st.spinner("Mencari referensi tafsir..."):
                    # 1. Tarik dokumen terlebih dahulu untuk mengekstrak Teks Arab
                    retrieved_docs = retriever.invoke(prompt)
                    arab_text = ""
                    terjemahan_text = ""
                    surah_ayat = ""
                    
                    for doc in retrieved_docs:
                        content = doc.page_content
                        # Cek apakah chunk ini memuat header teks arab
                        if "Teks Arab:" in content and not arab_text:
                            for line in content.split('\n'):
                                if line.startswith("Surah:"): surah_ayat = line.replace("Surah:", "").strip()
                                if line.startswith("Teks Arab:"): arab_text = line.replace("Teks Arab:", "").strip()
                                if line.startswith("Terjemahan:"): terjemahan_text = line.replace("Terjemahan:", "").strip()
                            if arab_text:
                                break
                    
                    # Siapkan wadah respons lengkap
                    full_response = ""
                    
                    # Jika teks arab ditemukan di FAISS, tampilkan lebih dulu!
                    if arab_text:
                        arabic_ui = f"**{surah_ayat}**\n<h3 style='text-align: right; direction: rtl; color: #ffd700; font-family: sans-serif; line-height: 1.8;'>{arab_text}</h3>\n\n*{terjemahan_text}*\n\n---\n"
                        st.markdown(arabic_ui, unsafe_allow_html=True)
                        full_response += arabic_ui
                    
                    # 2. Eksekusi LLM untuk menjawab pertanyaannya
                    response = rag_chain.invoke(prompt)
                    st.markdown(response)
                    full_response += response
            
            st.session_state.messages.append({"role": "assistant", "content": full_response})

        except Exception as e:
            st.error(f"Terjadi kesalahan: {e}")

with tab2:
    st.subheader("Evaluasi Kinerja RAG vs Murni LLM (Tanpa RAG)")
    st.markdown("Pengujian ini membandingkan akurasi (Cosine Similarity) antara jawaban model yang dibantu **database tafsir lokal (RAG)** melawan model **LLM murni tanpa bantuan dokumen (No-RAG)** terhadap beberapa jawaban *Ground Truth*. Juga mengukur **MRR** (kemampuan pencarian/retrieval) dan **ROUGE** (kualitas perbandingan teks).")
    
    if st.button("🚀 Jalankan Evaluasi Sekarang"):
        if not hf_token:
            st.warning("⚠️ Masukkan Hugging Face API Token di Sidebar terlebih dahulu!")
        else:
            with st.spinner("Sedang memproses evaluasi... Mohon tunggu, proses ini memakan waktu beberapa detik."):
                try:
                    os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token
                    
                    llm_endpoint = HuggingFaceEndpoint(
                        repo_id="Qwen/Qwen2.5-7B-Instruct",
                        task="text-generation",
                        max_new_tokens=512,
                        temperature=0.2,
                        huggingfacehub_api_token=hf_token
                    )
                    llm = ChatHuggingFace(llm=llm_endpoint)
                    retriever = vector_store.as_retriever(search_kwargs={"k": 5}) # K=5 sesuai dengan evaluasi MRR di PDF
                    
                    # 1. Pipeline RAG
                    rag_prompt = ChatPromptTemplate.from_messages([
                        ("system", (
                            "Anda adalah asisten AI cerdas untuk Tafsir Al-Qur'an. Jawablah pertanyaan user HANYA berdasarkan konteks berikut.\n"
                            "Jika konteks tidak relevan, katakan dengan jujur bahwa Anda tidak tahu.\n\n"
                            "Konteks Dokumen Ayat & Tafsir:\n{context}"
                        )),
                        ("human", "{input}")
                    ])
                    rag_chain = (
                        {"context": retriever | format_docs, "input": RunnablePassthrough()}
                        | rag_prompt
                        | llm
                        | StrOutputParser()
                    )

                    # 2. Pipeline Tanpa RAG
                    normal_prompt = ChatPromptTemplate.from_messages([
                        ("system", "Anda adalah asisten AI umum yang berpengetahuan tentang Islam. Jawablah pertanyaan berikut berdasarkan pengetahuan Anda."),
                        ("human", "{input}")
                    ])
                    no_rag_chain = normal_prompt | llm | StrOutputParser()

                    # Load evaluator model
                    eval_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

                    # Data Evaluasi dengan penambahan expected_surah untuk metrik MRR
                    ground_truth_data = [
                        {
                            "query": "Apa yang diperintahkan Al-Qur'an mengenai memperlakukan orang tua?",
                            "ground_truth": "Al-Qur'an memerintahkan manusia untuk berbuat baik kepada kedua orang tua (ibu dan bapak), dilarang berkata 'ah' atau membentak mereka, serta harus berbicara dengan perkataan yang mulia. Ibu juga disebut secara khusus karena telah mengandung dengan susah payah.",
                            "expected_surah": "Al-Isra'"
                        },
                        {
                            "query": "Mengapa khamar dan judi dilarang menurut tafsir Al-Qur'an?",
                            "ground_truth": "Khamar dan judi dilarang karena meskipun di dalamnya terdapat beberapa manfaat bagi manusia, namun dosa dan dampak buruknya jauh lebih besar daripada manfaatnya bagi kehidupan manusia.",
                            "expected_surah": "Al-Baqarah"
                        },
                        {
                            "query": "Apa isi kandungan utama dari Surah Al-Ikhlas?",
                            "ground_truth": "Surah Al-Ikhlas menegaskan tentang kemurnian tauhid, bahwa Allah itu Maha Esa, Allah adalah Tuhan tempat bergantung segala sesuatu, Dia tidak beranak dan tidak pula diperanakkan, serta tidak ada sesuatu yang setara dengan-Nya.",
                            "expected_surah": "Al-Ikhlas"
                        }
                    ]

                    results_rag = []
                    results_no_rag = []
                    results_mrr = []
                    results_rouge1 = []
                    results_rougeL = []

                    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=False)

                    st.markdown("### Hasil Per-Pertanyaan:")
                    
                    for idx, data in enumerate(ground_truth_data):
                        q = data["query"]
                        gt = data["ground_truth"]
                        expected_surah = data["expected_surah"]

                        # Hitung MRR dari Retriever FAISS
                        retrieved_docs = retriever.invoke(q)
                        mrr = 0.0
                        for rank, doc in enumerate(retrieved_docs):
                            # Hapus tanda baca/spasi dari metadata untuk mempermudah pencocokan (misal Al-Isra' -> alisra)
                            normalized_surah_metadata = doc.metadata.get("surah", "").replace("'", "").replace("-", "").lower()
                            normalized_expected = expected_surah.replace("'", "").replace("-", "").lower()
                            
                            if normalized_expected in normalized_surah_metadata:
                                mrr = 1.0 / (rank + 1)
                                break
                        results_mrr.append(mrr)

                        # Generate Jawaban
                        rag_answer = rag_chain.invoke(q)
                        no_rag_answer = no_rag_chain.invoke(q)

                        # Cosine Similarity
                        emb_ans_rag = eval_model.encode(str(rag_answer).strip(), convert_to_numpy=True)
                        emb_ans_no_rag = eval_model.encode(str(no_rag_answer).strip(), convert_to_numpy=True)
                        emb_gt = eval_model.encode(str(gt).strip(), convert_to_numpy=True)
                        
                        score_rag = float(np.dot(emb_ans_rag, emb_gt) / (np.linalg.norm(emb_ans_rag) * np.linalg.norm(emb_gt)))
                        score_no_rag = float(np.dot(emb_ans_no_rag, emb_gt) / (np.linalg.norm(emb_ans_no_rag) * np.linalg.norm(emb_gt)))

                        # ROUGE
                        rouge_scores = scorer.score(gt, str(rag_answer))
                        results_rouge1.append(rouge_scores['rouge1'].fmeasure)
                        results_rougeL.append(rouge_scores['rougeL'].fmeasure)

                        results_rag.append(score_rag)
                        results_no_rag.append(score_no_rag)
                        
                        # Tampilkan hasil metrik di UI
                        with st.expander(f"Pertanyaan {idx+1}: {q}"):
                            st.write(f"**Target Pencarian (MRR):** Surah {expected_surah} (Skor MRR: {mrr:.3f})")
                            st.write(f"**Cosine Score:** RAG={score_rag:.4f} | No-RAG={score_no_rag:.4f}")
                            st.write(f"**ROUGE F1:** ROUGE-1={rouge_scores['rouge1'].fmeasure:.4f} | ROUGE-L={rouge_scores['rougeL'].fmeasure:.4f}")
                            st.write(f"**Jawaban RAG:** {rag_answer}")
                            st.write(f"**Jawaban Murni LLM:** {no_rag_answer}")

                    avg_rag = sum(results_rag) / len(results_rag)
                    avg_no_rag = sum(results_no_rag) / len(results_no_rag)
                    avg_mrr = sum(results_mrr) / len(results_mrr)
                    avg_rouge1 = sum(results_rouge1) / len(results_rouge1)
                    avg_rougeL = sum(results_rougeL) / len(results_rougeL)

                    # Tampilkan metrik kesimpulan MRR dan ROUGE
                    st.markdown("### Kesimpulan Metrik Sesuai PDF (Slide 12 & 13)")
                    col1, col2, col3 = st.columns(3)
                    col1.metric(label="MRR (Retrieval Presisi)", value=f"{avg_mrr:.3f}")
                    col2.metric(label="ROUGE-1 F1", value=f"{avg_rouge1:.4f}")
                    col3.metric(label="ROUGE-L F1", value=f"{avg_rougeL:.4f}")

                    # Buat plot matplotlib
                    st.markdown("### Grafik Perbandingan Akurasi (Cosine)")
                    fig, ax = plt.subplots(figsize=(7, 5))
                    categories = ['Sistem RAG\n(Embedding + FAISS)', 'Sistem Tanpa RAG\n(Murni LLM)']
                    scores = [avg_rag, avg_no_rag]
                    
                    # Gunakan warna agar sesuai dengan tema gelap Streamlit
                    fig.patch.set_facecolor('#0d1117')
                    ax.set_facecolor('#0d1117')
                    ax.tick_params(colors='white')
                    ax.yaxis.label.set_color('white')
                    ax.title.set_color('white')
                    
                    bars = ax.bar(categories, scores, color=['#1b9e77', '#d95f02'], width=0.4)
                    for bar in bars:
                        yval = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f"{yval:.4f}", ha='center', va='bottom', fontsize=11, fontweight='bold', color='white')
                    
                    ax.set_ylim(0, 1.1)
                    ax.set_ylabel('Skor Kemiripan Kosinus (0.0 - 1.0)', fontsize=11)
                    ax.set_title('Perbandingan Akurasi Jawaban terhadap Ground Truth', fontsize=12, fontweight='bold', pad=15)
                    ax.grid(axis='y', linestyle='--', alpha=0.3)
                    plt.tight_layout()
                    
                    st.pyplot(fig)
                    
                    st.success("Evaluasi Selesai!")
                    st.info("**Insight Tambahan:** Nilai MRR dan ROUGE yang muncul di atas merupakan hasil perhitungan metrik aktual yang dieksekusi secara real-time berdasarkan arsitektur RAG yang sedang berjalan. ROUGE mengukur tumpang tindih kata (lexical overlap), sementara Cosine Similarity mengukur kedekatan makna (semantic overlap).")

                except Exception as e:
                    st.error(f"Terjadi kesalahan saat evaluasi: {e}")
