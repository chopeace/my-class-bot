"""
수업지원 챗봇 - 5개 무료 API 통합 (출처 링크 포함) - Gradio 6.0 호환
"""
import os
from typing import List, Dict, Optional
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
import requests
import time

load_dotenv()

GRADIO_VERSION = version.parse(gr.__version__)
USE_MESSAGES_FORMAT = GRADIO_VERSION >= version.parse("4.0.0")

print(f"🔍 Gradio 버전: {gr.__version__}")


class ExternalAPIManager:
    """외부 API 관리자 - 5개 무료 API 통합"""
    
    def __init__(self):
        self.wikipedia_base = "https://ko.wikipedia.org/api/rest_v1"
        self.wikipedia_base_en = "https://en.wikipedia.org/api/rest_v1"
        self.github_base = "https://api.github.com"
        self.arxiv_base = "http://export.arxiv.org/api/query"
        self.stackoverflow_base = "https://api.stackexchange.com/2.3"
        self.youtube_api_key = os.getenv("YOUTUBE_API_KEY", "")
        self.youtube_base = "https://www.googleapis.com/youtube/v3"
        self.github_token = os.getenv("GITHUB_TOKEN", "")
        
    def search_wikipedia(self, query: str, lang: str = "ko") -> Optional[Dict]:
        """위키백과 검색 - 일반 지식과 개념 설명
        
        용도: "~란 무엇인가?", "~의 정의", "~의 역사"
        예시: "머신러닝이란?", "Python 언어 설명"
        """
        try:
            base = self.wikipedia_base if lang == "ko" else self.wikipedia_base_en
            search_url = f"{base}/page/summary/{query.replace(' ', '_')}"
            response = requests.get(search_url, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                return {
                    "title": data.get("title", ""),
                    "summary": data.get("extract", "")[:500] + "...",
                    "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""),
                    "source": "Wikipedia"
                }
            elif lang == "ko":
                # 한글 검색 실패시 영문 시도
                return self.search_wikipedia(query, lang="en")
        except Exception as e:
            print(f"❌ Wikipedia API 오류: {e}")
        return None
    
    def search_arxiv(self, query: str, max_results: int = 3) -> List[Dict]:
        """arXiv 학술 논문 검색 - 연구 논문과 학술 자료
        
        용도: "~에 대한 논문", "최신 연구", "학술 자료"
        예시: "Transformer 모델 논문", "강화학습 연구"
        """
        try:
            # Rate limiting: arXiv는 3초당 1개 요청 제한
            time.sleep(3)
            
            params = {
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": max_results,
                "sortBy": "relevance",
                "sortOrder": "descending"
            }
            response = requests.get(self.arxiv_base, params=params, timeout=10)
            
            if response.status_code == 200:
                import xml.etree.ElementTree as ET
                root = ET.fromstring(response.content)
                
                papers = []
                for entry in root.findall('{http://www.w3.org/2005/Atom}entry'):
                    title_elem = entry.find('{http://www.w3.org/2005/Atom}title')
                    summary_elem = entry.find('{http://www.w3.org/2005/Atom}summary')
                    link_elem = entry.find('{http://www.w3.org/2005/Atom}id')
                    published_elem = entry.find('{http://www.w3.org/2005/Atom}published')
                    
                    if title_elem is not None and summary_elem is not None:
                        papers.append({
                            "title": title_elem.text.strip(),
                            "summary": summary_elem.text.strip()[:300] + "...",
                            "url": link_elem.text if link_elem is not None else "",
                            "published": published_elem.text[:10] if published_elem is not None else "",
                            "source": "arXiv"
                        })
                
                return papers
        except Exception as e:
            print(f"❌ arXiv API 오류: {e}")
        return []
    
    def search_github_repos(self, query: str, max_results: int = 3) -> List[Dict]:
        """GitHub 저장소 검색 - 코드 예제와 라이브러리
        
        용도: "~코드 예제", "~라이브러리", "~구현"
        예시: "Python 웹스크래핑 예제", "React 프로젝트"
        """
        try:
            headers = {}
            if self.github_token:
                headers["Authorization"] = f"token {self.github_token}"
            
            params = {
                "q": query,
                "sort": "stars",
                "order": "desc",
                "per_page": max_results
            }
            
            response = requests.get(
                f"{self.github_base}/search/repositories",
                params=params,
                headers=headers,
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                repos = []
                
                for item in data.get("items", [])[:max_results]:
                    repos.append({
                        "name": item.get("full_name", ""),
                        "description": item.get("description", "설명 없음")[:200],
                        "url": item.get("html_url", ""),
                        "stars": item.get("stargazers_count", 0),
                        "language": item.get("language", "Unknown"),
                        "source": "GitHub"
                    })
                
                return repos
            elif response.status_code == 403:
                print("⚠️ GitHub API 제한 초과. GITHUB_TOKEN을 .env에 추가하세요.")
        except Exception as e:
            print(f"❌ GitHub API 오류: {e}")
        return []
    
    def search_stackoverflow(self, query: str, max_results: int = 3) -> List[Dict]:
        """Stack Overflow 검색 - 프로그래밍 Q&A
        
        용도: "~오류 해결", "~하는 방법", "코딩 문제"
        예시: "Python ImportError 해결", "React Hook 사용법"
        """
        try:
            params = {
                "order": "desc",
                "sort": "votes",
                "intitle": query,
                "site": "stackoverflow",
                "pagesize": max_results,
                "filter": "withbody"
            }
            
            response = requests.get(
                f"{self.stackoverflow_base}/search/advanced",
                params=params,
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                questions = []
                
                for item in data.get("items", [])[:max_results]:
                    questions.append({
                        "title": item.get("title", ""),
                        "url": item.get("link", ""),
                        "score": item.get("score", 0),
                        "answered": item.get("is_answered", False),
                        "tags": ", ".join(item.get("tags", [])[:3]),
                        "source": "Stack Overflow"
                    })
                
                return questions
        except Exception as e:
            print(f"❌ Stack Overflow API 오류: {e}")
        return []
    
    def search_youtube_videos(self, query: str, max_results: int = 3) -> List[Dict]:
        """YouTube 비디오 검색 - 동영상 튜토리얼
        
        용도: "~튜토리얼", "~강의", "~배우기"
        예시: "Python 기초 강의", "React 입문"
        """
        if not self.youtube_api_key:
            print("⚠️ YOUTUBE_API_KEY가 설정되지 않았습니다.")
            return []
        
        try:
            params = {
                "part": "snippet",
                "q": query,
                "type": "video",
                "maxResults": max_results,
                "key": self.youtube_api_key,
                "order": "relevance",
                "videoDefinition": "high"
            }
            
            response = requests.get(
                f"{self.youtube_base}/search",
                params=params,
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                videos = []
                
                for item in data.get("items", []):
                    snippet = item.get("snippet", {})
                    video_id = item.get("id", {}).get("videoId", "")
                    
                    videos.append({
                        "title": snippet.get("title", ""),
                        "description": snippet.get("description", "")[:200] + "...",
                        "url": f"https://www.youtube.com/watch?v={video_id}",
                        "channel": snippet.get("channelTitle", ""),
                        "published": snippet.get("publishedAt", "")[:10],
                        "source": "YouTube"
                    })
                
                return videos
            elif response.status_code == 403:
                print("⚠️ YouTube API 할당량 초과 또는 키가 유효하지 않습니다.")
        except Exception as e:
            print(f"❌ YouTube API 오류: {e}")
        return []


class MultiPDFChatbot:
    def __init__(self, pdf_directory: str = "pdf"):
        self.pdf_directory = pdf_directory
        self.vectorstore = None
        self.chain = None
        self.suggestion_chain = None
        self.api_manager = ExternalAPIManager()
        
        self._load_documents()
        self._setup_chain()
        self._setup_suggestion_chain()
    
    def _load_documents(self):
        print("📚 문서 로딩 중...")
        pdf_files = sorted(Path(self.pdf_directory).glob("*.pdf"))
        if not pdf_files:
            print("⚠️  PDF 파일 없음 - 외부 API만 사용합니다.")
            # PDF 없이도 작동하도록 빈 벡터스토어 생성
            embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
            self.vectorstore = FAISS.from_texts(["초기 문서"], embeddings)
            return
        
        print(f"📄 {len(pdf_files)}개 PDF 파일 발견")
        all_text = ""
        for pdf_file in pdf_files:
            doc = fitz.open(pdf_file)
            text = "".join([f"\n[{pdf_file.name} p{i+1}]\n{page.get_text()}" for i, page in enumerate(doc)])
            doc.close()
            all_text += f"\n\n{'='*80}\n{text}"
        
        print("✂️  문서 분할 중...")
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = splitter.split_text(all_text)
        print(f"✅ {len(chunks)}개 청크 생성")
        
        print("🔍 벡터 인덱스 생성 중...")
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.vectorstore = FAISS.from_texts(chunks, embeddings)
        print("✅ 인덱싱 완료")
    
    def _setup_chain(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system", """당신은 학습을 돕는 전문 교육 어시스턴트입니다. 

답변 규칙:
1. PDF 문서의 내용을 기반으로 답변하되, 외부 자료로 보완하세요.
2. 외부 자료(Wikipedia, arXiv, GitHub, Stack Overflow, YouTube)를 사용했다면 반드시 출처와 링크를 포함하세요.
3. 링크는 Markdown 형식으로 제공하세요: [제목](URL)
4. 각 출처는 다음 형식으로 표시하세요:
   
   **출처: [제목](URL)** - 간단한 설명
   
5. 답변은 명확하고 교육적으로 작성하세요."""),
            ("human", """[PDF 문서 내용]
{context}

[외부 참고 자료]
{external}

[질문]
{question}

위 자료들을 참고하여 답변해주세요. 외부 자료를 사용했다면 각 출처의 제목과 링크를 Markdown 형식으로 명확히 표시하세요.""")
        ])
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.chain = (
            {"context": lambda x: self._get_context(x["question"]),
             "external": lambda x: x.get("external", "외부 자료 없음"),
             "question": lambda x: x["question"]}
            | prompt | llm | StrOutputParser()
        )
    
    def _get_context(self, question: str) -> str:
        """PDF 문서에서 관련 컨텍스트 검색"""
        try:
            docs = self.vectorstore.similarity_search(question, k=5)
            return "\n\n".join([d.page_content for d in docs])
        except:
            return "PDF 문서 없음"
    
    def _setup_suggestion_chain(self):
        prompt = ChatPromptTemplate.from_messages([
            ("system", "후속 질문 4개 생성. 각 15자 이내. 줄바꿈으로 구분. 번호나 기호 없이 질문만."),
            ("human", "질문: {question}\n답변: {answer}\n\n후속 질문:")
        ])
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
        self.suggestion_chain = prompt | llm | StrOutputParser()
    
    def _fetch_external_resources(self, question: str, use_apis: Dict[str, bool]) -> str:
        """질문에 따라 적절한 외부 API 호출"""
        resources = []
        question_lower = question.lower()
        
        # 1. Wikipedia - 일반 지식과 개념
        if use_apis.get("wikipedia", False):
            if any(kw in question_lower for kw in ['무엇', '설명', '정의', '개념', '이란', '뭐']):
                print("🔍 Wikipedia 검색 중...")
                wiki = self.api_manager.search_wikipedia(question)
                if wiki:
                    resources.append(f"""
**📚 Wikipedia**
- [{wiki['title']}]({wiki['url']})
  {wiki['summary']}
""")
        
        # 2. arXiv - 학술 논문
        if use_apis.get("arxiv", False):
            if any(kw in question_lower for kw in ['논문', '연구', '학술', '알고리즘', '이론', 'paper']):
                print("🔍 arXiv 검색 중...")
                papers = self.api_manager.search_arxiv(question, max_results=2)
                if papers:
                    resources.append("\n**📄 학술 논문 (arXiv)**")
                    for paper in papers:
                        resources.append(f"- [{paper['title']}]({paper['url']}) ({paper['published']})\n  {paper['summary']}")
        
        # 3. GitHub - 코드 예제
        if use_apis.get("github", False):
            if any(kw in question_lower for kw in ['코드', '예제', '구현', '라이브러리', '프로젝트', 'code', 'example']):
                print("🔍 GitHub 검색 중...")
                repos = self.api_manager.search_github_repos(question, max_results=3)
                if repos:
                    resources.append("\n**💻 GitHub 저장소**")
                    for repo in repos:
                        resources.append(f"- [{repo['name']}]({repo['url']}) ⭐{repo['stars']}\n  언어: {repo['language']} | {repo['description']}")
        
        # 4. Stack Overflow - 프로그래밍 Q&A
        if use_apis.get("stackoverflow", False):
            if any(kw in question_lower for kw in ['오류', '에러', '해결', '방법', '어떻게', 'error', 'how']):
                print("🔍 Stack Overflow 검색 중...")
                questions = self.api_manager.search_stackoverflow(question, max_results=2)
                if questions:
                    resources.append("\n**💬 Stack Overflow**")
                    for q in questions:
                        answered = "✅" if q['answered'] else "❓"
                        resources.append(f"- {answered} [{q['title']}]({q['url']}) (추천 {q['score']})\n  태그: {q['tags']}")
        
        # 5. YouTube - 동영상 튜토리얼
        if use_apis.get("youtube", False):
            if any(kw in question_lower for kw in ['튜토리얼', '강의', '배우', '영상', 'tutorial', 'video']):
                print("🔍 YouTube 검색 중...")
                videos = self.api_manager.search_youtube_videos(question, max_results=2)
                if videos:
                    resources.append("\n**🎥 YouTube 동영상**")
                    for video in videos:
                        resources.append(f"- [{video['title']}]({video['url']})\n  채널: {video['channel']} | {video['published']}")
        
        return "\n".join(resources) if resources else "외부 자료를 찾지 못했습니다."
    
    def query(self, question: str, use_apis: Dict[str, bool] = None) -> str:
        """질문에 답변 (외부 API 선택적 사용)"""
        try:
            if use_apis is None:
                use_apis = {"wikipedia": False, "arxiv": False, "github": False, 
                           "stackoverflow": False, "youtube": False}
            
            external_resources = ""
            if any(use_apis.values()):
                print("\n" + "="*70)
                print("🌐 외부 API 검색 시작...")
                external_resources = self._fetch_external_resources(question, use_apis)
                print("✅ 외부 자료 수집 완료")
                print("="*70 + "\n")
            
            answer = self.chain.invoke({
                "question": question,
                "external": external_resources
            })
            
            return answer
            
        except Exception as e:
            return f"❌ 오류 발생: {e}"
    
    def generate_suggestions(self, question: str, answer: str) -> List[str]:
        """후속 질문 추천 생성"""
        print(f"\n🤖 추천 질문 생성 시작")
        try:
            raw = self.suggestion_chain.invoke({"question": question, "answer": answer})
            print(f"📄 원본 결과:\n{raw}\n")
            
            lines = [s.strip() for s in raw.split('\n') if s.strip()]
            cleaned = []
            for line in lines:
                # 번호나 기호 제거
                for prefix in ['1.', '2.', '3.', '4.', '1)', '2)', '3)', '4)', '-', '•', '*', '- ']:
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
            return ["더 알아보기", "관련 예시", "실제 활용", "추가 질문"]
    
    def save_index(self, path: str = "faiss_index"):
        """벡터 인덱스 저장"""
        if self.vectorstore:
            self.vectorstore.save_local(path)
    
    @classmethod
    def load_from_index(cls, pdf_dir: str = "pdf", index: str = "faiss_index"):
        """저장된 인덱스에서 로드"""
        instance = cls.__new__(cls)
        instance.pdf_directory = pdf_dir
        instance.api_manager = ExternalAPIManager()
        
        try:
            embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
            instance.vectorstore = FAISS.load_local(index, embeddings, allow_dangerous_deserialization=True)
        except:
            print("⚠️ 인덱스 로드 실패 - 새로 생성합니다.")
            embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
            instance.vectorstore = FAISS.from_texts(["초기 문서"], embeddings)
        
        instance._setup_chain()
        instance._setup_suggestion_chain()
        return instance


def create_gradio_interface(chatbot: MultiPDFChatbot):
    # Gradio 6.0 호환: theme를 제거하고 launch()에서 설정
    with gr.Blocks(title="📚 수업 지원 챗봇") as demo:
        gr.Markdown("""
        # 📚 수업 지원 챗봇 (5개 무료 API 통합)
        
        PDF 문서 + 외부 API를 활용한 종합 학습 도우미
        - 📖 Wikipedia: 일반 지식
        - 📄 arXiv: 학술 논문
        - 💻 GitHub: 코드 예제
        - 💬 Stack Overflow: 프로그래밍 Q&A
        - 🎥 YouTube: 동영상 튜토리얼
        """)
        
        # Gradio 6.0 호환: show_copy_button 제거
        chat = gr.Chatbot(label="대화", height=400)
        
        with gr.Row():
            msg = gr.Textbox(
                label="질문", 
                placeholder="질문을 입력하세요...", 
                scale=8,
                lines=2
            )
            send = gr.Button("전송 📤", scale=1, variant="primary")
        
        # API 선택 체크박스
        gr.Markdown("### 🌐 사용할 외부 API 선택")
        with gr.Row():
            use_wiki = gr.Checkbox(label="📖 Wikipedia (개념/정의)", value=True)
            use_arxiv = gr.Checkbox(label="📄 arXiv (학술논문)", value=True)
            use_github = gr.Checkbox(label="💻 GitHub (코드)", value=True)
        with gr.Row():
            use_so = gr.Checkbox(label="💬 Stack Overflow (Q&A)", value=True)
            use_yt = gr.Checkbox(label="🎥 YouTube (동영상)", value=False)
        
        # API 상태 표시
        with gr.Accordion("ℹ️ API 정보", open=False):
            gr.Markdown("""
            ### 설정된 API 상태
            - ✅ Wikipedia: API 키 불필요 (즉시 사용 가능)
            - ✅ arXiv: API 키 불필요 (즉시 사용 가능)
            - ⚠️ GitHub: 토큰 권장 (없어도 동작, 시간당 60회 제한)
            - ✅ Stack Overflow: API 키 불필요 (일 300회 제한)
            - ⚠️ YouTube: API 키 필요 (.env 파일에 YOUTUBE_API_KEY 설정)
            
            ### 용도별 API 활용 예시
            **Wikipedia**: "머신러닝이란?", "Python 언어 설명"
            **arXiv**: "Transformer 논문", "강화학습 연구"
            **GitHub**: "웹스크래핑 코드", "React 프로젝트"
            **Stack Overflow**: "ImportError 해결", "리스트 사용법"
            **YouTube**: "Python 튜토리얼", "딥러닝 강의"
            """)
        
        # 추천 질문
        gr.Markdown("### 💡 추천 질문")
        with gr.Row():
            btn1 = gr.Button("질문하면 추천이 나타납니다", variant="secondary", scale=1, interactive=False)
            btn2 = gr.Button("", visible=False, variant="secondary", scale=1)
        with gr.Row():
            btn3 = gr.Button("", visible=False, variant="secondary", scale=1)
            btn4 = gr.Button("", visible=False, variant="secondary", scale=1)
        
        clear = gr.Button("🗑️ 대화 초기화")
        
        # 예시 질문
        with gr.Accordion("📋 예시 질문", open=True):
            gr.Markdown("**개념 이해 (Wikipedia)**")
            with gr.Row():
                ex1 = gr.Button("머신러닝이란?", scale=1)
                ex2 = gr.Button("Python 언어 설명", scale=1)
            
            gr.Markdown("**학술 자료 (arXiv)**")
            with gr.Row():
                ex3 = gr.Button("Transformer 논문 찾기", scale=1)
                ex4 = gr.Button("RAG 연구 자료", scale=1)
            
            gr.Markdown("**코드 예제 (GitHub)**")
            with gr.Row():
                ex5 = gr.Button("Python 웹스크래핑 코드", scale=1)
                ex6 = gr.Button("React 프로젝트 예제", scale=1)
        
        def respond(text, hist, wiki, arxiv, github, so, yt):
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
            
            # API 사용 설정
            use_apis = {
                "wikipedia": wiki,
                "arxiv": arxiv,
                "github": github,
                "stackoverflow": so,
                "youtube": yt
            }
            
            # 답변 생성
            print("📤 답변 생성 중...")
            ans = chatbot.query(text, use_apis=use_apis)
            print(f"✅ 답변 완료: {len(ans)}자")
            
            # 히스토리 업데이트
            if USE_MESSAGES_FORMAT:
                hist.append({"role": "user", "content": text})
                hist.append({"role": "assistant", "content": ans})
            else:
                hist.append((text, ans))
            print(f"✅ 히스토리 업데이트: {len(hist)}개")
            
            # 추천 질문 생성
            print("\n🎯 추천 질문 생성 중...")
            sugg = chatbot.generate_suggestions(text, ans)
            
            print(f"\n📊 UI 업데이트:")
            for i, s in enumerate(sugg, 1):
                print(f"  버튼{i}: '{s}' (visible=True)")
            print(f"{'='*70}\n")
            
            return (
                hist,
                gr.Button(value=sugg[0], visible=True, variant="primary", interactive=True),
                gr.Button(value=sugg[1], visible=True, variant="primary", interactive=True),
                gr.Button(value=sugg[2], visible=True, variant="primary", interactive=True),
                gr.Button(value=sugg[3], visible=True, variant="primary", interactive=True)
            )
        
        # 출력 컴포넌트
        outputs = [chat, btn1, btn2, btn3, btn4]
        api_inputs = [msg, chat, use_wiki, use_arxiv, use_github, use_so, use_yt]
        
        # 이벤트 핸들러
        send.click(respond, api_inputs, outputs).then(lambda: "", None, msg)
        msg.submit(respond, api_inputs, outputs).then(lambda: "", None, msg)
        
        # 추천 질문 버튼
        def handle_suggestion(btn_value, hist, wiki, arxiv, github, so, yt):
            return respond(btn_value, hist, wiki, arxiv, github, so, yt)
        
        btn1.click(handle_suggestion, [btn1, chat, use_wiki, use_arxiv, use_github, use_so, use_yt], outputs)
        btn2.click(handle_suggestion, [btn2, chat, use_wiki, use_arxiv, use_github, use_so, use_yt], outputs)
        btn3.click(handle_suggestion, [btn3, chat, use_wiki, use_arxiv, use_github, use_so, use_yt], outputs)
        btn4.click(handle_suggestion, [btn4, chat, use_wiki, use_arxiv, use_github, use_so, use_yt], outputs)
        
        # 예시 버튼
        ex1.click(handle_suggestion, [ex1, chat, use_wiki, use_arxiv, use_github, use_so, use_yt], outputs)
        ex2.click(handle_suggestion, [ex2, chat, use_wiki, use_arxiv, use_github, use_so, use_yt], outputs)
        ex3.click(handle_suggestion, [ex3, chat, use_wiki, use_arxiv, use_github, use_so, use_yt], outputs)
        ex4.click(handle_suggestion, [ex4, chat, use_wiki, use_arxiv, use_github, use_so, use_yt], outputs)
        ex5.click(handle_suggestion, [ex5, chat, use_wiki, use_arxiv, use_github, use_so, use_yt], outputs)
        ex6.click(handle_suggestion, [ex6, chat, use_wiki, use_arxiv, use_github, use_so, use_yt], outputs)
        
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
    print("📚 수업 지원 챗봇 시작 (5개 무료 API 통합)")
    print("="*80)
    
    # 인덱스 로드 또는 생성
    if os.path.exists("faiss_index"):
        try:
            bot = MultiPDFChatbot.load_from_index()
            print("✅ 기존 인덱스 로드 완료")
        except Exception as e:
            print(f"⚠️ 인덱스 로드 실패: {e}")
            bot = MultiPDFChatbot()
            bot.save_index()
            print("✅ 새 인덱스 생성 완료")
    else:
        bot = MultiPDFChatbot()
        bot.save_index()
        print("✅ 인덱스 생성 완료")
    
    print("\n" + "="*80)
    print("✅ 챗봇 준비 완료!")
    print("="*80)
    print("\n🌐 사용 가능한 API:")
    print("  ✅ Wikipedia (키 불필요)")
    print("  ✅ arXiv (키 불필요)")
    print("  ⚠️  GitHub (토큰 권장)")
    print("  ✅ Stack Overflow (키 불필요)")
    print("  ⚠️  YouTube (키 필요)" if not os.getenv("YOUTUBE_API_KEY") else "  ✅ YouTube (키 설정됨)")
    print("\n💡 터미널에서 로그를 확인하세요!\n")
    
    demo = create_gradio_interface(bot)
    # Gradio 6.0 호환: theme를 launch()로 이동
    demo.launch(share=True, server_name="0.0.0.0", server_port=7860)