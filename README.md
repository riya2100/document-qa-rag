# 📄 Document Q&A System (RAG over Company Policies)

## 🚀 Overview

This project is a solution to the **AI Engineer take-home assignment** for **Somany Ceramics Ltd.**

It implements a **Document Question Answering System** using a **Retrieval-Augmented Generation (RAG)** approach — **without using any Large Language Model (LLM)**.

The system answers user queries strictly based on the provided documents and ensures **no hallucination** by returning only grounded, extracted information.

---

## ✨ Key Features

* Ask natural-language questions over company policy documents
* Retrieves relevant document sections using **TF-IDF**
* Uses **semantic similarity (Sentence Transformers - MiniLM)** for accurate ranking
* Returns **clean, structured answers** as bullet points
* Handles **numeric queries** (e.g., %, limits, thresholds) effectively
* Applies **intelligent filtering** to remove noise and irrelevant lines
* Detects out-of-scope queries and responds with:

```
This is not covered in the provided documents
```

* Displays **source-backed answers** (fully grounded)

---

## 🧠 How It Works (RAG Pipeline)

### 1. Document Loading

* Reads `.docx` files using `python-docx`
* Extracts text from paragraphs and tables

### 2. Chunking

* Splits documents into overlapping chunks
* Preserves context for better retrieval

### 3. Retrieval (TF-IDF)

* Converts chunks into TF-IDF vectors
* Retrieves top relevant chunks using cosine similarity

### 4. Semantic Ranking

* Uses `sentence-transformers (all-MiniLM-L6-v2)`
* Ranks sentences based on semantic similarity to the query

### 5. Intelligent Filtering & Scoring

Custom scoring improves precision:

* Keyword boosting
* Numeric filtering (%, limits, thresholds)
* Domain-aware filtering (procurement, discount, water absorption)
* Noise removal (tables, headers, irrelevant lines)
* Duplicate removal

### 6. Answer Generation

* Extracts top-ranked sentences
* Formats them into clean bullet points
* Ensures answers remain **fully grounded in documents**

---

## 🧪 Example Questions

* How many days of earned leave do employees get per year?
* What is the target water absorption rate for floor tiles?
* What is the PO approval process for a purchase of INR 10 lakh?
* What discount can a B-grade dealer get?
* What is the company’s policy on remote work?

---

## 📁 Project Structure

```
.
├── app/
│   └── main.py          # Streamlit UI
├── data/                # Input .docx documents
├── loader.py            # Document parsing & chunking
├── retriever.py         # TF-IDF retrieval
├── answering.py         # Semantic answer extraction logic
├── pipeline.py          # End-to-end pipeline orchestration
├── config.py            # Configuration settings
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup Instructions

### 1. Create virtual environment

```bash
python -m venv .venv
```

Activate:

**Windows**

```bash
.venv\Scripts\activate
```

**Mac/Linux**

```bash
source .venv/bin/activate
```

---

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 3. Add Documents

Place your `.docx` files inside the `data/` folder.

Example:

* Employee Policy Handbook
* Production and Quality SOP
* Finance and Controlling Policies
* Sales and Distribution Policy

---

### 4. Run the Application

```bash
streamlit run app/main.py
```

Open in browser:

```
http://localhost:8501
```

---

## 📌 Notes

This system is **document-agnostic** and can work with any `.docx` files.

To test with your own data:

* Simply place your documents in the `data/` folder
* Run the application
* Ask questions based on your documents

---

## 🎯 Design Decisions

* **No LLM used**
  Ensures deterministic, explainable, and hallucination-free answers

* **TF-IDF Retrieval**
  Simple, fast, and effective for structured documents

* **Semantic Re-ranking**
  Improves accuracy over keyword-based retrieval

* **Rule-based Filtering**
  Removes noise and improves answer precision

---

## ⚠️ Limitations

* Rule-based filtering requires tuning
* May not handle very complex or ambiguous queries perfectly
* Extractive answers only (no abstractive summarization)
* TF-IDF may miss deep semantic matches in some cases

---

## 🚀 Future Improvements

* Replace TF-IDF with embedding-based retrieval (FAISS)
* Add cross-encoder reranking
* Improve table understanding
* Add optional LLM-based summarization
* Support multi-turn conversations

---

## 🏁 Summary

This project demonstrates a **robust and explainable RAG-based document Q&A system** that:

* Produces **accurate, grounded answers**
* Avoids hallucination completely
* Uses **semantic understanding without LLMs**
* Balances simplicity, performance, and reliability

---
