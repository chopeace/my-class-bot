"""
수업지원 챗봇 - 추천 질문 확실히 표시 (디버깅 강화)
"""
import os
from typing import List
from pathlib import Path
import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import gradio as gr
from dotenv import load_dotenv
from packaging import version

load_dotenv()

GRADIO_VERSION = version.parse(gr.__version__)
USE_MESSAGES_FORMAT = GRADIO_VERSION >= version.parse("4.0.0")

print(f"🔍 Gradio: {gr.__version__}")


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
        print("📚 로딩...")
        pdf_files = sorted(Path(self.pdf_directory).glob("*.pdf"))
        if not pdf_files:
            raise ValueError("❌ PDF 없음")
        
        print(f"📄 {len(pdf_files)}개")
        all_text = ""
        for pdf_file in pdf_files:
            doc = fitz.open(pdf_file)
            text = "".join([f"\n[{pdf_file.name} p{i+1}]\n{page.get_text()}" for i, page in enumerate(doc)])
            doc.close()
            all_text += f"\n\n{'='*80}\n{text}"
        
        print("✂️  분할...")
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = splitter.split_text(all_text)
        print(f"✅ {len(chunks)}개")
        
        print("🔍 인덱싱...")
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.vectorstore = FAISS.from_texts(chunks, embeddings)
        print("✅ 완료")
    
    def _setup_chain(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system", "문서 기반 답변. 출처 언급."),
            ("human", "[문서]\n{context}\n\n[질문]\n{question}")
        ])
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.chain = (
            {"context": lambda x: "\n\n".join([d.page_content for d in self.vectorstore.similarity_search(x["question"], k=5)]),
             "question": lambda x: x["question"]}
            | prompt | llm | StrOutputParser()
        )
    
    def _setup_suggestion_chain(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system", "후속 질문 4개 생성. 15자 이내. 줄바꿈 구분. 번호 없이."),
            ("human", "Q: {question}\nA: {answer}\n\n후속:")
        ])
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
        self.suggestion_chain = prompt | llm | StrOutputParser()
    
    def query(self, question: str) -> str:
        try:
            return self.chain.invoke({"question": question})
        except Exception as e:
            return f"❌ {e}"
    
    def generate_suggestions(self, question: str, answer: str) -> List[str]:
        print(f"\n🤖 추천 생성 시작")
        try:
            raw = self.suggestion_chain.invoke({"question": question, "answer": answer})
            print(f"📄 원본 결과:\n{raw}\n")
            
            lines = [s.strip() for s in raw.split('\n') if s.strip()]
            cleaned = []
            for line in lines:
                for prefix in ['1.', '2.', '3.', '4.', '1)', '2)', '3)', '4)', '-', '•', '*']:
                    if line.startswith(prefix):
                        line = line[len(prefix):].strip()
                if line and len(line) > 2:
                    cleaned.append(line[:50])
            
            defaults = ["더 알아보기", "관련 예시", "실제 활용", "추가 질문"]
            while len(cleaned) < 4:
                cleaned.append(defaults[len(cleaned)])
            
            result = cleaned[:4]
            print(f"✅ 최종 추천: {result}\n")
            return result
        except Exception as e:
            print(f"❌ 에러: {e}")
            import traceback
            traceback.print_exc()
            return ["질문1", "질문2", "질문3", "질문4"]
    
    def save_index(self, path: str = "faiss_index"):
        self.vectorstore.save_local(path)
    
    @classmethod
    def load_from_index(cls, pdf_dir: str = "pdf", index: str = "faiss_index"):
        instance = cls.__new__(cls)
        instance.pdf_directory = pdf_dir
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        instance.vectorstore = FAISS.load_local(index, embeddings, allow_dangerous_deserialization=True)
        instance._setup_chain()
        instance._setup_suggestion_chain()
        return instance


def create_gradio_interface(chatbot: MultiPDFChatbot):
    with gr.Blocks(title="📚 챗봇") as demo:
        gr.Markdown("# 📚 수업 챗봇\n\n답변 후 추천 질문 자동 생성 ✨")
        
        chat = gr.Chatbot(label="대화", height=350)
        
        with gr.Row():
            msg = gr.Textbox(label="질문", placeholder="질문 입력...", scale=9)
            send = gr.Button("전송", scale=1, variant="primary")
        
        # 추천 질문 항상 표시 (처음에는 안내 텍스트)
        gr.Markdown("### 💡 추천 질문")
        with gr.Row():
            btn1 = gr.Button("질문하면 추천이 나타납니다", variant="secondary", scale=1, interactive=False)
            btn2 = gr.Button("", visible=False, variant="secondary", scale=1)
        with gr.Row():
            btn3 = gr.Button("", visible=False, variant="secondary", scale=1)
            btn4 = gr.Button("", visible=False, variant="secondary", scale=1)
        
        clear = gr.Button("🗑️ 초기화")
        
        with gr.Accordion("📋 예시", open=True):
            with gr.Row():
                ex1 = gr.Button("Python이란?", scale=1)
                ex2 = gr.Button("ML 개념", scale=1)
                ex3 = gr.Button("Langchain?", scale=1)
                ex4 = gr.Button("RAG 설명", scale=1)
        
        def respond(text, hist):
            """질문에 답변하고 추천 질문 생성"""
            print(f"\n{'='*70}")
            print(f"📩 질문: '{text}'")
            print(f"{'='*70}")
            
            if not text or not text.strip():
                print("⚠️ 빈 질문")
                return (
                    hist,
                    gr.Button(value="질문하면 추천이 나타납니다", interactive=False),
                    gr.Button(visible=False),
                    gr.Button(visible=False),
                    gr.Button(visible=False)
                )
            
            # 답변
            print("📤 답변 생성 중...")
            ans = chatbot.query(text)
            print(f"✅ 답변 완료: {len(ans)}자")
            
            # 히스토리
            if USE_MESSAGES_FORMAT:
                hist.append({"role": "user", "content": text})
                hist.append({"role": "assistant", "content": ans})
            else:
                hist.append((text, ans))
            print(f"✅ 히스토리 업데이트: {len(hist)}개")
            
            # 추천
            print("\n🎯 추천 질문 생성 중...")
            sugg = chatbot.generate_suggestions(text, ans)
            
            print(f"\n📊 UI 업데이트:")
            print(f"  버튼1: '{sugg[0]}' (visible=True)")
            print(f"  버튼2: '{sugg[1]}' (visible=True)")
            print(f"  버튼3: '{sugg[2]}' (visible=True)")
            print(f"  버튼4: '{sugg[3]}' (visible=True)")
            print(f"{'='*70}\n")
            
            # 버튼 업데이트 (명시적으로 gr.Button.update 사용)
            return (
                hist,
                gr.Button(value=sugg[0], visible=True, variant="primary", interactive=True),
                gr.Button(value=sugg[1], visible=True, variant="primary", interactive=True),
                gr.Button(value=sugg[2], visible=True, variant="primary", interactive=True),
                gr.Button(value=sugg[3], visible=True, variant="primary", interactive=True)
            )
        
        # 출력: chat + 4개 버튼
        outputs = [chat, btn1, btn2, btn3, btn4]
        
        # 메인 전송
        send.click(respond, [msg, chat], outputs).then(lambda: "", None, msg)
        msg.submit(respond, [msg, chat], outputs).then(lambda: "", None, msg)
        
        # 추천 질문 버튼 클릭 → 해당 질문으로 다시 respond 호출
        btn1.click(respond, [btn1, chat], outputs)
        btn2.click(respond, [btn2, chat], outputs)
        btn3.click(respond, [btn3, chat], outputs)
        btn4.click(respond, [btn4, chat], outputs)
        
        # 예시 버튼
        ex1.click(respond, [ex1, chat], outputs)
        ex2.click(respond, [ex2, chat], outputs)
        ex3.click(respond, [ex3, chat], outputs)
        ex4.click(respond, [ex4, chat], outputs)
        
        # 초기화
        clear.click(
            lambda: (
                [],
                gr.Button(value="질문하면 추천이 나타납니다", interactive=False),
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
    print("📚 챗봇 시작")
    print("="*80)
    
    if os.path.exists("faiss_index"):
        try:
            bot = MultiPDFChatbot.load_from_index()
            print("✅ 인덱스 로드")
        except Exception as e:
            print(f"⚠️ 로드 실패: {e}")
            bot = MultiPDFChatbot()
            bot.save_index()
    else:
        bot = MultiPDFChatbot()
        bot.save_index()
    
    print("\n✅ 준비 완료")
    print("="*80)
    print("\n💡 터미널에서 로그를 확인하세요!\n")
    
    demo = create_gradio_interface(bot)
    demo.launch(share=True, server_name="0.0.0.0", server_port=7860)