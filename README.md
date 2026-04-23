# Document Q&A System (RAG over Company Policies)

This project is a solution to the **AI Engineer take-home assignment** for **Somany Ceramics Ltd.**

It is a simple Streamlit-based application that allows users to ask natural-language questions over internal company policy documents and receive accurate, grounded answers using a **Retrieval-Augmented Generation (RAG)** pipeline.

---

## Features

* Ask questions in natural language about company documents

* Retrieves relevant document sections before generating answers

* Answers are strictly grounded in document content (no hallucination)

* Clearly responds when information is not available:

  ```
  This is not covered in the provided documents
  ```

* Displays source citations (document + section)

---

## Project Structure

```
.
├── app/
│   └── main.py          # Streamlit entry point
├── data/                # Place .docx files here (empty by default)
├── loader.py            # Document parsing and chunking
├── retriever.py         # TF-IDF + cosine similarity retrieval
├── answering.py         # LLM-based answer generation
├── pipeline.py          # Orchestrates full RAG pipeline
├── config.py            # Configuration and parameters
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup Instructions

### 1. Create Virtual Environment

```bash
python -m venv .venv
```

Activate:

* Windows:

```bash
.venv\Scripts\activate
```

* Mac/Linux:

```bash
source .venv/bin/activate
```

---

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 3. Configure Environment Variables

Create a `.env` file in the root directory:

```env
GEMINI_API_KEY=your_api_key_here
```

You can obtain a free API key from:
https://aistudio.google.com/apikey

Optional:

```env
GEMINI_MODEL=gemini-2.0-flash
```

---

### 4. Add Documents

Place the provided `.docx` files inside the `data/` folder:

* Employee Policy Handbook
* Production and Quality SOP
* Finance and Controlling Policies
* Sales and Distribution Policy

---

### 5. Run the Application

```bash
streamlit run app/main.py
```

Open in browser:

```
http://localhost:8501
```

---

## How It Works (RAG Pipeline)

1. **Document Loading**

   * Uses `python-docx` to read `.docx` files
   * Extracts headings and paragraphs
   * Converts tables into text

2. **Chunking**

   * Groups text under headings
   * Splits into manageable chunks with overlap

3. **Retrieval**

   * TF-IDF vectorization
   * Cosine similarity to find relevant chunks

4. **Answer Generation**

   * Relevant chunks passed to Gemini
   * Prompt enforces strict grounding

5. **Response**

   * Returns answer + source citations
   * Returns “not covered” if no relevant data

---

## Example Questions

* How many days of earned leave do I get per year?
* What PPE is required in the kiln area?
* What is the PO approval process for INR 10 lakh?
* What discount can a B-grade dealer get?
* What is the company’s policy on remote work?

---

## Design Choices

* **TF-IDF retrieval**: simple, fast, and explainable
* **Streamlit UI**: quick and effective for prototyping
* **Gemini API**: free-tier friendly and easy to integrate
* **Heading-aware chunking**: improves retrieval accuracy
* **Strict grounding prompt**: prevents hallucination

---

## Limitations

* TF-IDF may miss semantic matches (paraphrasing issues)
* No reranking of retrieved results
* Only supports `.docx` files
* No multi-turn conversation support
* No automated faithfulness verification

---

## Future Improvements

* Replace TF-IDF with embedding-based retrieval
* Add reranking (cross-encoder)
* Support PDF and other document formats
* Add evaluation metrics for retrieval quality
* Improve chunking using semantic boundaries

---

## Note

The sample documents are **not included in this repository** as per assignment instructions.
Please place the required `.docx` files in the `data/` folder before running the application.

---

## Summary

This project demonstrates a clean and practical implementation of a **RAG-based document Q&A system**, focusing on:

* Simplicity
* Accuracy
* Explainability
* Grounded responses

---
