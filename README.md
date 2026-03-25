# ResearchMate

**ResearchMate** is a local, privacy-first research assistant that transforms academic PDFs into an interactive question-answering workspace. It combines document ingestion, semantic search, and local LLM generation (via Ollama) to let you summarize, compare, and synthesize insights from your papers.


## Live Demo

**Try it now**: [Research Mate on Hugging Face](https://huggingface.co/spaces/Roufa-HF/research-mate)
   
![ResearchMate UI](demo_images/09_docker_researchmate_app.png)

*Upload PDFs → Ask questions → Get answers from Multi-agents*

## Key Features

- **PDF ingestion + chunking** — Auto-split documents into embeddings-friendly segments
- **Semantic retrieval + RAG** — Search over vector embeddings with FAISS
- **Multi-agent workflows** — Summary, QA, comparison, synthesis, smart routing
- **Local LLM integration** — Uses Ollama (no data leaves your machine)
- **Export results** — Save answers to Markdown for sharing or note-taking
- **Gradio UI** — Friendly, web-based interface
- **Docker-ready** — Containers for app + Ollama model server


## Why ResearchMate?

| Feature | ChatGPT/DeepSeek | ResearchMate |
|---------|------------------|--------------|
| **Privacy** | Data sent to cloud | 100% local, offline |
| **Cost** | $20-200/month | $0 (free, open-source) |
| **Accuracy on PDFs** | Hallucinates citations | Fact-checked retrieval |
| **Multi-document analysis** | Limited context | Specialized agents |
| **Customization** | Closed-source | Fully customizable |
| **Long documents** | Token limits | Semantic chunking |

**ResearchMate excels at:**
- Reading 100+ page research papers with tables/figures
- Comparing multiple documents side-by-side
- Synthesizing insights across 5+ papers
- Privacy-sensitive research (medical, legal, proprietary)


## How It Works (High Level)

1. **Upload PDFs** (via the UI)
2. **Extract text & chunk** with `PyMuPDF` + smart chunking
3. **Create embeddings** using `sentence-transformers`
4. **Index vectors** in a FAISS vector store
5. **Query the knowledge base** through a retrieval pipeline
6. **Generate answers** using local LLMs via Ollama (prompting + context)

## Prerequisites

- **Python 3.11+** ([Download](https://www.python.org/downloads/))
- **Docker Desktop** (for containerized deployment) ([Download](https://www.docker.com/products/docker-desktop))
- **Ollama** (for local LLM inference) ([Download](https://ollama.com))
- **8GB RAM minimum** (16GB recommended)
- **10GB disk space** (for models and data)


## Quick Start (Local)

### 1. Clone the repo

```bash
git clone https://github.com/roufa-cloud/research-mate.git
cd research-mate
```

### 2. Create a Python environment

```bash
# Create virtual environment
python -m venv .venv

# Activate environment
# Windows:
.\.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4️. Install Ollama and download model

```bash
# Install Ollama from https://ollama.com
# Then pull the model:
ollama pull llama3.2:3b
```

### 5. (Optional) Configure environment

```bash
# Windows:
copy .env.example .env
# macOS/Linux:
cp .env.example .env
```

> Most defaults work out of the box. Key settings include `OLLAMA_HOST`, `OLLAMA_MODEL`, and `APP_PORT`.

### 6. Run the app

```bash
python run_app.py
```


Open in browser: [http://localhost:7860](http://localhost:7860)

## Quick Start (Docker)

### 1. Setup & Start

```bash
docker-compose up -d
```

### 2. Open the app

```
http://localhost:7860
```

### 3. (Optional) Pull a model manually

```bash
docker-compose exec ollama ollama pull llama3.2:3b
``` 

### 4. Stop services

```bash
docker-compose down
```


 

## Project Structure

```
research-mate/
├── app/                        # Gradio UI layer
│   └── gradio_app.py           # Web interface
├── config/                     # Configuration
│   ├── settings.py             # App settings
│   └── prompts.py              # LLM prompts
├── src/                        # Core modules
│   ├── agents/                 # Multi-agent system
│   │   ├── query_router.py     # Route queries to agents
│   │   ├── summary_agent.py    # Document summarization
│   │   ├── compare_agent.py    # Multi-doc comparison
│   │   ├── synthesis_agent.py  # Insight synthesis
│   │   └── question_agent.py   # Q&A
│   ├── document_processing/    # PDF parsing & chunking
│   ├── retrieval/              # Vector search & embeddings
│   ├── llm/                    # Ollama client
│   ├── orchestrator/           # Workflow coordination
│   └── utils/                  # Logging, file handling
├── data/                       # Data storage
│   ├── uploads/                # Uploaded PDFs
│   └── vector_db/              # FAISS index
├── outputs/                    # Exported results
│   └── exports/                # Markdown exports
├── tests/                      # Unit tests
├── demo_images/                # Demo images of app
├── run_app.py                  # Entry point
├── docker-compose.yml          # Container orchestration
├── Dockerfile                  # App container
├── requirements.txt            # Python dependencies
└── .env.example                # Config template
```



## Tech Stack

- **Backend:** Python 3.11  
- **LLM:** Ollama (Llama 3.2)  
- **Embeddings:** SentenceTransformers  
- **Vector DB:** FAISS  
- **Metadata DB:** SQLite  
- **PDF Parsing:** PyMuPDF  
- **Web Framework:** Gradio  
- **Containerization:** Docker, Docker Compose  
- **Testing:** Pytest  
- **Logging:** Loguru

## License
 This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.



Happy researching! 
