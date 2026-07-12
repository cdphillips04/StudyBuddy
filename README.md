# Study Buddy

A local study tool that turns any PDF textbook into multiple-choice quiz questions. Users can specify a topic or get a random question. Built with a Retrieval-Augmented Generation (RAG) pipeline and a locally-hosted LLM with a Streamlit interface.

## Purpose

This project was created to see whether a small, locally-run LLM could generate accurate, relevant, college-level study questions from real course material. It was tested with a 260-page excerpt from *Computer Networking: A Top-Down Approach* (Kurose & Ross), used for a Network Systems and Design class, but the tool works with any PDF.

## Tech Stack

- **LLM**: [Llama 3 8B](https://ollama.com/library/llama3), run locally via [Ollama](https://ollama.com)
- **RAG framework**: [LangChain](https://www.langchain.com/) (`langchain-community`, `langchain-core`, `langchain-huggingface`, `langchain-ollama`, `langchain-text-splitters`)
- **PDF parsing**: [PyMuPDF](https://pymupdf.readthedocs.io/)
- **Embeddings**: [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) via `sentence-transformers`
- **Vector search**: [FAISS](https://docs.langchain.com/oss/python/integrations/vectorstores/faiss)
- **Interface**: [Streamlit](https://streamlit.io/)

## How It Works

**1. Building the knowledge base** (`read_pdf.py`)

The source PDF is loaded using PyMuPDFLoader and split into overlapping text chunks using a RecursiveCharacterTextSplitter object from LangChain. The chunk size is 1000 characters with 150 characters of overlap between chunks, so these chunks easily fit within the context window of the llama3:8b model. 

The all-MiniLM-L6-v2 model from HuggingFace Sentence Transformers embeds the text chunks. These embeddings are stored in a FAISS index for efficient similarity search. A copy of the index is saved locally so embeddings are not regenerated on every run.

![Embedding pipeline](studybuddy_readme/pipeline-embeddings.png)

**2. Generating a question** (`streamlit_model.py`)

Depending on the study mode selected, the app either grabs a random chunk of text or retrieves the most relevant chunks for a user-given topic, then prompts the LLM to generate a question, answer, and explanation.

If the user chooses the topic-specific mode, the top 6 most similar chunks to the topic are retrieved from the FAISS index.

The prompt template describes the model's role as a quiz generator and instructs it to create one multiple choice question appropriate for a college level to test understanding. The prompt also details rules for wording questions, answer choices, and explanations.



![Generation pipeline](studybuddy_readme/pipeline-generation.png)

## Features

- **Random mode** — generates a question from a randomly selected chunk of the source text
- **Topic-specific mode** — retrieves the most relevant passages for a user-entered topic and generates a question from them
- **Hidden answers** — answers and explanations are tucked behind a dropdown so you can quiz yourself before revealing them
- **Fully local** — everything runs on your own machine and is free to use

## Screenshots

**Random mode**

| Question hidden | Answer revealed |
|---|---|
| ![Random mode, answer hidden](studybuddy_readme/screenshot-random-hidden.png) | ![Random mode, answer shown](studybuddy_readme/screenshot-random-shown.png) |

**Topic-specific mode**

![Topic-specific mode](studybuddy_readme/screenshot-topic.png)

## Setup

**1. Install [Ollama](https://ollama.com) and pull the model:**
```bash
ollama pull llama3:8b
```

**2. Clone the repo and set up your environment:**
```bash
git clone https://github.com/cdphillips04/StudyBuddy.git
cd StudyBuddy
conda create -n studybuddy python=3.11
conda activate studybuddy
pip install faiss-cpu langchain langchain-community langchain-core \
  langchain-huggingface langchain-ollama langchain-text-splitters \
  pymupdf sentence-transformers streamlit
```

**3. Build the index from your PDF:**
```bash
python read_pdf.py
```

**4. Launch the app:**
```bash
streamlit run streamlit_model.py
```

**Make sure Ollama is running in the background before generating questions.**

## Prompt Engineering Notes

Getting a smaller model like Llama 3 8B to reliably follow instructions took some iteration. Early versions of the prompt led to the model mixing up answer labels and definitions, defaulting to the same answer choice, or quoting the source text directly instead of explaining. Adding explicit rules helped, but too many rules caused the model to ignore some instructions. The fix was to keep the prompt simple and short using a few direct bullet points.

## Limitations

- Only reads text from the PDF — images, figures, and diagrams are ignored, so any content that depends on them is lost
- No way within the app to verify that generated questions and answers are actually correct
- Very narrow topics may not have enough matching content in the source PDF to generate a fully accurate question and explanation (the model is limited by the content of the passage)

## Future improvements

- Support for multiple source PDFs at once 
- Incorporating figures, diagrams, and tables from the PDF into question generation
- Using a larger model for higher-accuracy output

## References

- Kurose, J. F. & Ross, K. W. *Computer Networking: A Top-Down Approach*, 8th Edition.
- [Ollama Llama 3 model library](https://ollama.com/library/llama3)
- [PyMuPDF RAG documentation](https://pymupdf.readthedocs.io/en/latest/rag.html)
- [LangChain FAISS integration](https://docs.langchain.com/oss/python/integrations/vectorstores/faiss)
- [Sentence Transformers: all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
