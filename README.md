# Course Support Chatbot

A RAG (Retrieval-Augmented Generation) based chatbot that provides intelligent Q&A functionality for course materials stored in PDF documents. The chatbot features automatic suggested question generation to enhance the learning experience.

## Features

- **Multi-PDF Document Support**: Load and process multiple PDF files from a directory
- **Vector Search**: Uses FAISS for efficient semantic search across documents
- **Smart Question Answering**: Leverages OpenAI's GPT-4o-mini for accurate, context-aware responses
- **Automatic Question Suggestions**: Generates 4 relevant follow-up questions after each answer
- **Persistent Vector Index**: Saves and loads vector embeddings to speed up subsequent launches
- **Interactive Web Interface**: Built with Gradio for an intuitive user experience
- **Conversation History**: Maintains chat history throughout the session
- **Example Questions**: Pre-loaded example questions for quick start

## Architecture

The diagrams below describe `multi_pdf_chatbot_local.py`, the local-first variant that runs entirely on Ollama by default (embeddings and chat) with an optional one-line switch to Claude for the chat step. See [Local vs. Claude](#local-vs-claude) for the original OpenAI-based `multi_pdf_chatbot.py`. An interactive version of these diagrams (with a local/cloud comparison) is published at https://claude.ai/code/artifact/c5d34480-34f3-4eb4-8a3b-1aafc6db5913.

### Indexing — building the knowledge base

Runs once per PDF set, before any question is asked. Every step is local.

```mermaid
flowchart LR
    A[PDF files] -->|read| B[Extract text<br/>PyMuPDF]
    B -->|raw text| C[Split chunks<br/>1000 / 150 overlap]
    C -->|chunks| D[Embed chunks<br/>nomic-embed-text]
    D -->|vectors| E[(FAISS index<br/>faiss_index_local/)]
```

### Answering a question

Runs on every message. `LLM_BACKEND` decides which LLM answers — everything else in the path is identical either way. Embeddings always stay on Ollama since Anthropic has no embeddings API.

```mermaid
flowchart LR
    subgraph MAC["This Mac — M5 Pro (offline-capable)"]
        Q[User question<br/>Gradio · :7860]
        EMB[Embed question<br/>nomic-embed-text]
        SIM[Similarity search<br/>FAISS · top-5]
        PROMPT[Build prompt<br/>context + question]
        OLLAMA[Ollama<br/>qwen3:32b · local]
        ANSWER[Answer<br/>+ 4 follow-ups]
    end
    CLAUDE[Claude<br/>Anthropic API]

    Q -->|question text| EMB
    EMB -->|query vector| SIM
    SIM -->|top-5 chunks| PROMPT
    PROMPT -->|default| OLLAMA
    PROMPT -.->|LLM_BACKEND=claude| CLAUDE
    OLLAMA -->|answer text| ANSWER
    CLAUDE -.->|answer text| ANSWER
    ANSWER -->|renders| Q
```

### Local vs. Claude

| | Ollama (default) | Claude (`LLM_BACKEND=claude`) |
|---|---|---|
| Runs | on this Mac | Anthropic's servers |
| Network | not required | required |
| Cost | $0 / question | per-token, metered |
| Needs | — | `ANTHROPIC_API_KEY` |
| Measured speed | 12.9 tok/s (qwen3:32b) | — |

### Core Components

1. **Document Processing**
   - Extracts text from PDF files using PyMuPDF (fitz)
   - Splits documents into manageable chunks using RecursiveCharacterTextSplitter
   - Maintains source attribution with file names and page numbers

2. **Vector Store**
   - Uses OpenAI's text-embedding-3-small model for embeddings
   - FAISS vector database for similarity search
   - Retrieves top 5 most relevant chunks for each query

3. **Question Answering Chain**
   - LangChain-based retrieval chain
   - GPT-4o-mini model for generating responses
   - Context-aware answers with source attribution

4. **Suggestion Generation**
   - Separate LLM chain for generating follow-up questions
   - Automatically cleans and formats suggestions
   - Provides fallback default questions if generation fails

## Requirements

```
gradio>=4.0.0
langchain
langchain-openai
langchain-community
faiss-cpu
PyMuPDF
python-dotenv
packaging
openai
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd <repository-name>
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root and add your OpenAI API key:
```
OPENAI_API_KEY=your_api_key_here
```

4. Create a `pdf` directory and add your PDF course materials:
```bash
mkdir pdf
# Copy your PDF files into the pdf directory
```

## Usage

### Running the Chatbot

```bash
python chatbot_english.py
```

On first run, the application will:
1. Load all PDF files from the `pdf` directory
2. Process and chunk the documents
3. Create vector embeddings
4. Save the index to `faiss_index` directory for future use

On subsequent runs, it will load the existing index for faster startup.

### Using the Interface

1. **Ask Questions**: Type your question in the text box and click "Send" or press Enter
2. **Suggested Questions**: After receiving an answer, click any of the 4 suggested follow-up questions
3. **Example Questions**: Use the example buttons for quick testing
4. **Clear Conversation**: Click "Clear Conversation" to reset the chat history

### Accessing the Interface

- Local access: http://localhost:7860
- Public sharing: A public URL will be generated when `share=True` is enabled

## Project Structure

```
.
├── chatbot_english.py      # Main application file
├── .env                     # Environment variables (API keys)
├── pdf/                     # Directory for PDF course materials
│   ├── document1.pdf
│   ├── document2.pdf
│   └── ...
├── faiss_index/            # Saved vector index (auto-generated)
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Configuration

### Customizable Parameters

In the `MultiPDFChatbot` class:

- `pdf_directory`: Directory containing PDF files (default: "pdf")
- `chunk_size`: Size of text chunks for processing (default: 1000)
- `chunk_overlap`: Overlap between chunks (default: 150)
- `k`: Number of relevant chunks to retrieve (default: 5)

In the LLM setup:

- `model`: OpenAI model for answers (default: "gpt-4o-mini")
- `temperature`: Response randomness for answers (default: 0)
- `suggestion_temperature`: Response randomness for suggestions (default: 0.7)

### Gradio Interface

- `server_port`: Port number (default: 7860)
- `server_name`: Host address (default: "0.0.0.0")
- `share`: Create public URL (default: True)

## Advanced Features

### Index Management

Save index manually:
```python
bot = MultiPDFChatbot()
bot.save_index("custom_index_path")
```

Load from custom index:
```python
bot = MultiPDFChatbot.load_from_index(
    pdf_dir="pdf",
    index="custom_index_path"
)
```

### Version Compatibility

The chatbot automatically detects the Gradio version and uses the appropriate message format:
- Gradio >= 4.0.0: Uses new messages format
- Gradio < 4.0.0: Uses legacy tuple format

## Troubleshooting

### Common Issues

1. **No PDF files found**
   - Ensure PDF files are in the `pdf` directory
   - Check file permissions

2. **OpenAI API errors**
   - Verify your API key in `.env` file
   - Check your OpenAI account has available credits

3. **Index loading errors**
   - Delete the `faiss_index` directory to regenerate
   - Ensure embeddings model matches the saved index

4. **Gradio interface issues**
   - Check if port 7860 is already in use
   - Try changing the `server_port` parameter

### Debug Mode

The application provides detailed logging in the terminal:
- Document loading progress
- Chunk creation statistics
- Question processing steps
- Suggestion generation details
- UI update confirmations

## Performance Optimization

- **First Run**: May take several minutes depending on PDF size and quantity
- **Subsequent Runs**: Loads in seconds using saved index
- **Memory Usage**: Approximately 100-500MB depending on document corpus size

## Security Considerations

- Keep your `.env` file secure and never commit it to version control
- Add `.env` to your `.gitignore` file
- FAISS deserialization is enabled - only load indexes from trusted sources

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

[Specify your license here]

## Acknowledgments

- Built with [LangChain](https://github.com/langchain-ai/langchain)
- Powered by [OpenAI](https://openai.com/)
- UI created with [Gradio](https://gradio.app/)
- Vector search by [FAISS](https://github.com/facebookresearch/faiss)

## Contact

[Your contact information]

---

**Note**: This chatbot is designed for educational purposes. Ensure you have the rights to use the PDF materials you upload.