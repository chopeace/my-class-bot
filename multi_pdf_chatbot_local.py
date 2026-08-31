"""
Course Support Chatbot - Local LLM (Ollama) or Claude backend variant.

Same architecture as multi_pdf_chatbot.py, but does not require an OpenAI key:
  - Embeddings: always local via Ollama (nomic-embed-text) — Anthropic has no
    embeddings API, so this stays local regardless of LLM_BACKEND.
  - Chat: Ollama (qwen3:32b) by default, or Claude via Anthropic if
    LLM_BACKEND=claude (needs ANTHROPIC_API_KEY in the environment).

Usage:
  python multi_pdf_chatbot_local.py                  # Ollama, fully local
  LLM_BACKEND=claude python multi_pdf_chatbot_local.py  # Claude for chat
"""
import os
from typing import List
from pathlib import Path
import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import gradio as gr
from dotenv import load_dotenv
from packaging import version

load_dotenv()

LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen3:32b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5")
GRADIO_SHARE = os.getenv("GRADIO_SHARE", "false").lower() == "true"

GRADIO_VERSION = version.parse(gr.__version__)
USE_MESSAGES_FORMAT = GRADIO_VERSION >= version.parse("4.0.0")

print(f"Gradio Version: {gr.__version__}")
print(f"LLM backend: {LLM_BACKEND}")


def get_llm(temperature: float = 0):
    if LLM_BACKEND == "claude":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=CLAUDE_MODEL, temperature=temperature)
    return ChatOllama(model=OLLAMA_CHAT_MODEL, base_url=OLLAMA_BASE_URL, temperature=temperature)


class MultiPDFChatbot:
    def __init__(self, pdf_directory: str = "pdf"):
        self.pdf_directory = pdf_directory
        self.vectorstore = None
        self.chain = None
        self.suggestion_chain = None

        self._load_documents()
        self._setup_chain()
        self._setup_suggestion_chain()

    def _load_documents(self):
        print("Loading documents...")
        pdf_files = sorted(Path(self.pdf_directory).glob("*.pdf"))
        if not pdf_files:
            raise ValueError("No PDF files found in the directory")

        print(f"Found {len(pdf_files)} PDF files")
        all_text = ""
        for pdf_file in pdf_files:
            doc = fitz.open(pdf_file)
            text = "".join([f"\n[{pdf_file.name} page {i+1}]\n{page.get_text()}" for i, page in enumerate(doc)])
            doc.close()
            all_text += f"\n\n{'='*80}\n{text}"

        print("Splitting documents into chunks...")
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = splitter.split_text(all_text)
        print(f"Created {len(chunks)} chunks")

        print("Creating vector index...")
        embeddings = OllamaEmbeddings(model=OLLAMA_EMBED_MODEL, base_url=OLLAMA_BASE_URL)
        self.vectorstore = FAISS.from_texts(chunks, embeddings)
        print("Vector index created successfully")

    def _setup_chain(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Provide answers based on the document content. Mention sources when applicable."),
            ("human", "[Document]\n{context}\n\n[Question]\n{question}")
        ])
        llm = get_llm(temperature=0)
        self.chain = (
            {"context": lambda x: "\n\n".join([d.page_content for d in self.vectorstore.similarity_search(x["question"], k=5)]),
             "question": lambda x: x["question"]}
            | prompt | llm | StrOutputParser()
        )

    def _setup_suggestion_chain(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Generate 4 follow-up questions. Keep each under 15 words. Separate by newlines. No numbering."),
            ("human", "Q: {question}\nA: {answer}\n\nFollow-up questions:")
        ])
        llm = get_llm(temperature=0.7)
        self.suggestion_chain = prompt | llm | StrOutputParser()

    def query(self, question: str) -> str:
        try:
            return self.chain.invoke({"question": question})
        except Exception as e:
            return f"Error: {e}"

    def generate_suggestions(self, question: str, answer: str) -> List[str]:
        print(f"\nGenerating suggested questions...")
        try:
            raw = self.suggestion_chain.invoke({"question": question, "answer": answer})
            print(f"Raw output:\n{raw}\n")

            lines = [s.strip() for s in raw.split('\n') if s.strip()]
            cleaned = []
            for line in lines:
                for prefix in ['1.', '2.', '3.', '4.', '1)', '2)', '3)', '4)', '-', '•', '*']:
                    if line.startswith(prefix):
                        line = line[len(prefix):].strip()
                if line and len(line) > 2:
                    cleaned.append(line[:50])

            defaults = ["Learn more", "Related examples", "Practical applications", "Additional questions"]
            while len(cleaned) < 4:
                cleaned.append(defaults[len(cleaned)])

            result = cleaned[:4]
            print(f"Final suggestions: {result}\n")
            return result
        except Exception as e:
            print(f"Error generating suggestions: {e}")
            import traceback
            traceback.print_exc()
            return ["Question 1", "Question 2", "Question 3", "Question 4"]

    def save_index(self, path: str = "faiss_index_local"):
        self.vectorstore.save_local(path)

    @classmethod
    def load_from_index(cls, pdf_dir: str = "pdf", index: str = "faiss_index_local"):
        instance = cls.__new__(cls)
        instance.pdf_directory = pdf_dir
        embeddings = OllamaEmbeddings(model=OLLAMA_EMBED_MODEL, base_url=OLLAMA_BASE_URL)
        instance.vectorstore = FAISS.load_local(index, embeddings, allow_dangerous_deserialization=True)
        instance._setup_chain()
        instance._setup_suggestion_chain()
        return instance


def create_gradio_interface(chatbot: MultiPDFChatbot):
    with gr.Blocks(title="Course Support Chatbot (Local)") as demo:
        gr.Markdown("# Course Support Chatbot (Local)\n\nAutomatically generates suggested questions after each response")

        chat = gr.Chatbot(label="Conversation", height=350)

        with gr.Row():
            msg = gr.Textbox(label="Your Question", placeholder="Enter your question...", scale=9)
            send = gr.Button("Send", scale=1, variant="primary")

        gr.Markdown("### Suggested Questions")
        with gr.Row():
            btn1 = gr.Button("Suggestions will appear after you ask a question", variant="secondary", scale=1, interactive=False)
            btn2 = gr.Button("", visible=False, variant="secondary", scale=1)
        with gr.Row():
            btn3 = gr.Button("", visible=False, variant="secondary", scale=1)
            btn4 = gr.Button("", visible=False, variant="secondary", scale=1)

        clear = gr.Button("Clear Conversation")

        with gr.Accordion("Example Questions", open=True):
            with gr.Row():
                ex1 = gr.Button("What is Python?", scale=1)
                ex2 = gr.Button("ML concepts", scale=1)
                ex3 = gr.Button("What is Langchain?", scale=1)
                ex4 = gr.Button("Explain RAG", scale=1)

        def respond(text, hist):
            print(f"\n{'='*70}")
            print(f"Question received: '{text}'")
            print(f"{'='*70}")

            if not text or not text.strip():
                print("Warning: Empty question received")
                return (
                    hist,
                    gr.Button(value="Suggestions will appear after you ask a question", interactive=False),
                    gr.Button(visible=False),
                    gr.Button(visible=False),
                    gr.Button(visible=False)
                )

            print("Generating answer...")
            ans = chatbot.query(text)
            print(f"Answer generated: {len(ans)} characters")

            if USE_MESSAGES_FORMAT:
                hist.append({"role": "user", "content": text})
                hist.append({"role": "assistant", "content": ans})
            else:
                hist.append((text, ans))
            print(f"History updated: {len(hist)} entries")

            print("\nGenerating suggested questions...")
            sugg = chatbot.generate_suggestions(text, ans)

            print(f"\nUpdating UI:")
            print(f"  Button 1: '{sugg[0]}' (visible=True)")
            print(f"  Button 2: '{sugg[1]}' (visible=True)")
            print(f"  Button 3: '{sugg[2]}' (visible=True)")
            print(f"  Button 4: '{sugg[3]}' (visible=True)")
            print(f"{'='*70}\n")

            return (
                hist,
                gr.Button(value=sugg[0], visible=True, variant="primary", interactive=True),
                gr.Button(value=sugg[1], visible=True, variant="primary", interactive=True),
                gr.Button(value=sugg[2], visible=True, variant="primary", interactive=True),
                gr.Button(value=sugg[3], visible=True, variant="primary", interactive=True)
            )

        outputs = [chat, btn1, btn2, btn3, btn4]

        send.click(respond, [msg, chat], outputs).then(lambda: "", None, msg)
        msg.submit(respond, [msg, chat], outputs).then(lambda: "", None, msg)

        btn1.click(respond, [btn1, chat], outputs)
        btn2.click(respond, [btn2, chat], outputs)
        btn3.click(respond, [btn3, chat], outputs)
        btn4.click(respond, [btn4, chat], outputs)

        ex1.click(respond, [ex1, chat], outputs)
        ex2.click(respond, [ex2, chat], outputs)
        ex3.click(respond, [ex3, chat], outputs)
        ex4.click(respond, [ex4, chat], outputs)

        clear.click(
            lambda: (
                [],
                gr.Button(value="Suggestions will appear after you ask a question", interactive=False),
                gr.Button(visible=False),
                gr.Button(visible=False),
                gr.Button(visible=False)
            ),
            None,
            outputs
        )

    return demo


if __name__ == "__main__":
    print("="*80)
    print("Course Support Chatbot (Local) Starting")
    print("="*80)

    if os.path.exists("faiss_index_local"):
        try:
            bot = MultiPDFChatbot.load_from_index()
            print("Successfully loaded existing index")
        except Exception as e:
            print(f"Failed to load index: {e}")
            bot = MultiPDFChatbot()
            bot.save_index()
    else:
        bot = MultiPDFChatbot()
        bot.save_index()

    print("\nChatbot ready")
    print("="*80)
    print("\nCheck the terminal for detailed logs!\n")

    demo = create_gradio_interface(bot)
    demo.launch(share=GRADIO_SHARE, server_name="0.0.0.0", server_port=7860)
