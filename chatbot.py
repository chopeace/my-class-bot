"""
Educational Chatbot - Streamlit Version
완전한 기능을 갖춘 교육용 챗봇 (Supabase + External APIs)
"""

import os
import time
from datetime import datetime
from typing import List, Dict, Optional
import streamlit as st
from dotenv import load_dotenv

# OpenAI & LangChain
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Supabase
from supabase import create_client, Client

# External APIs
import requests
import json

# 환경변수 로드
load_dotenv()

# ============================================================================
# Supabase Manager
# ============================================================================
class SupabaseManager:
    """Supabase 데이터베이스 관리자"""
    
    def __init__(self):
        self.url = os.getenv("SUPABASE_URL")
        self.key = os.getenv("SUPABASE_KEY")
        self.client: Optional[Client] = None
        self.enabled = False
        
        if self.url and self.key:
            try:
                self.client = create_client(self.url, self.key)
                self.enabled = True
                # print를 제거하거나 logging으로 변경
            except Exception as e:
                pass  # 조용히 실패
    
    # User Management
    def create_or_get_user(self, email: str, name: str = None) -> int:
        """사용자 생성 또는 조회"""
        if not self.client:
            return None
        
        try:
            result = self.client.table('users').select('*').eq('email', email).execute()
            
            if result.data:
                return result.data[0]['id']
            else:
                result = self.client.table('users').insert({
                    'email': email,
                    'name': name or email.split('@')[0]
                }).execute()
                return result.data[0]['id']
        except Exception as e:
            # print(f"❌ 사용자 생성 실패: {e}")
            pass
            return None
    
    # Projects
    def create_project(self, user_id: int, name: str, description: str = None) -> int:
        """프로젝트 생성"""
        if not self.client:
            return None
        
        try:
            result = self.client.table('projects').insert({
                'user_id': user_id,
                'name': name,
                'description': description
            }).execute()
            return result.data[0]['id']
        except Exception as e:
            # print(f"❌ 프로젝트 생성 실패: {e}")
            pass
            return None
    
    def get_projects(self, user_id: int) -> List[Dict]:
        """프로젝트 목록 조회"""
        if not self.client:
            return []
        
        try:
            result = self.client.table('projects')\
                .select('*')\
                .eq('user_id', user_id)\
                .order('updated_at', desc=True)\
                .execute()
            
            return result.data if result.data else []
        except Exception as e:
            # print(f"❌ 프로젝트 조회 실패: {e}")
            pass
            return []
    
    # Chat Sessions
    def create_chat_session(self, user_id: int, project_id: int = None, title: str = "New Chat") -> int:
        """채팅 세션 생성"""
        if not self.client:
            return None
        
        try:
            result = self.client.table('chat_sessions').insert({
                'user_id': user_id,
                'project_id': project_id,
                'title': title
            }).execute()
            return result.data[0]['id']
        except Exception as e:
            # print(f"❌ 채팅 세션 생성 실패: {e}")
            pass
            return None
    
    def get_chat_sessions(self, user_id: int, project_id: int = None) -> List[Dict]:
        """채팅 세션 목록 조회"""
        if not self.client:
            return []
        
        try:
            query = self.client.table('chat_sessions').select('*').eq('user_id', user_id)
            
            if project_id is not None:
                query = query.eq('project_id', project_id)
            else:
                query = query.is_('project_id', 'null')
            
            result = query.order('updated_at', desc=True).execute()
            
            return result.data if result.data else []
        except Exception as e:
            # print(f"❌ 채팅 세션 조회 실패: {e}")
            pass
            return []
    
    def get_chat_messages(self, session_id: int) -> List[Dict]:
        """채팅 메시지 조회"""
        if not self.client:
            return []
        
        try:
            result = self.client.table('conversations')\
                .select('*')\
                .eq('chat_session_id', session_id)\
                .order('created_at', desc=False)\
                .execute()
            
            return result.data if result.data else []
        except Exception as e:
            # print(f"❌ 메시지 조회 실패: {e}")
            pass
            return []
    
    def get_recent_conversations(self, user_id: int, limit: int = 20) -> List[Dict]:
        """최근 대화 조회"""
        if not self.client:
            return []
        
        try:
            result = self.client.table('conversations')\
                .select('*')\
                .eq('user_id', user_id)\
                .order('created_at', desc=True)\
                .limit(limit)\
                .execute()
            
            return result.data if result.data else []
        except Exception as e:
            # print(f"❌ 대화 조회 실패: {e}")
            pass
            return []
    
    def save_conversation(self, user_id: int, question: str, answer: str,
                         chat_session_id: int = None, apis_used: List[str] = None,
                         response_time: float = 0, embedding: List[float] = None):
        """대화 저장"""
        if not self.client:
            return
        
        try:
            conv_data = {
                'user_id': user_id,
                'chat_session_id': chat_session_id,
                'question': question,
                'answer': answer,
                'apis_used': apis_used,
                'response_time': response_time
            }
            
            if embedding:
                conv_data['embedding'] = embedding
            
            self.client.table('conversations').insert(conv_data).execute()
            
            # 채팅 세션 업데이트
            if chat_session_id:
                result = self.client.table('conversations')\
                    .select('id', count='exact')\
                    .eq('chat_session_id', chat_session_id)\
                    .execute()
                
                count = result.count if hasattr(result, 'count') else 1
                
                self.client.table('chat_sessions').update({
                    'updated_at': datetime.utcnow().isoformat(),
                    'message_count': count
                }).eq('id', chat_session_id).execute()
                
                if count == 1:
                    self.client.table('chat_sessions').update({
                        'title': question[:50]
                    }).eq('id', chat_session_id).execute()
                    
        except Exception as e:
            # print(f"❌ 대화 저장 실패: {e}")
            pass
    
    # Learning Notes
    def save_learning_note(self, user_id: int, topic: str, content: str, related_questions: List[str]):
        """학습 노트 저장"""
        if not self.client:
            return
        
        try:
            self.client.table('learning_notes').insert({
                'user_id': user_id,
                'topic': topic,
                'content': content,
                'related_questions': related_questions
            }).execute()
        except Exception as e:
            # print(f"❌ 노트 저장 실패: {e}")
            pass    
    def get_learning_notes(self, user_id: int, limit: int = 10) -> List[Dict]:
        """학습 노트 조회"""
        if not self.client:
            return []
        
        try:
            result = self.client.table('learning_notes')\
                .select('*')\
                .eq('user_id', user_id)\
                .order('created_at', desc=True)\
                .limit(limit)\
                .execute()
            
            return result.data if result.data else []
        except Exception as e:
            # print(f"❌ 노트 조회 실패: {e}")
            pass
            return []


# ============================================================================
# External API Manager
# ============================================================================
class ExternalAPIManager:
    """외부 API 통합 관리자"""
    
    def __init__(self):
        self.youtube_api_key = os.getenv("YOUTUBE_API_KEY")
        self.github_token = os.getenv("GITHUB_TOKEN")
    
    def search_wikipedia(self, query: str, lang: str = "en") -> Dict:
        """Wikipedia 검색"""
        try:
            url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{query}"
            response = requests.get(url, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                return {
                    "title": data.get("title", ""),
                    "summary": data.get("extract", ""),
                    "url": data.get("content_urls", {}).get("desktop", {}).get("page", "")
                }
        except Exception as e:
            print(f"Wikipedia 검색 실패: {e}")
        
        return None
    
    def search_arxiv(self, query: str, max_results: int = 3) -> List[Dict]:
        """arXiv 논문 검색"""
        try:
            import urllib.parse
            import xml.etree.ElementTree as ET
            
            encoded_query = urllib.parse.quote(query)
            url = f"http://export.arxiv.org/api/query?search_query=all:{encoded_query}&max_results={max_results}"
            
            response = requests.get(url, timeout=10)
            root = ET.fromstring(response.content)
            
            papers = []
            for entry in root.findall('{http://www.w3.org/2005/Atom}entry'):
                papers.append({
                    "title": entry.find('{http://www.w3.org/2005/Atom}title').text.strip(),
                    "summary": entry.find('{http://www.w3.org/2005/Atom}summary').text.strip()[:300],
                    "url": entry.find('{http://www.w3.org/2005/Atom}id').text,
                    "published": entry.find('{http://www.w3.org/2005/Atom}published').text[:10]
                })
            
            return papers
        except Exception as e:
            print(f"arXiv 검색 실패: {e}")
            return []
    
    def search_github(self, query: str, max_results: int = 3) -> List[Dict]:
        """GitHub 저장소 검색"""
        try:
            headers = {}
            if self.github_token:
                headers['Authorization'] = f'token {self.github_token}'
            
            url = f"https://api.github.com/search/repositories?q={query}&sort=stars&per_page={max_results}"
            response = requests.get(url, headers=headers, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                repos = []
                for item in data.get('items', []):
                    repos.append({
                        "name": item['full_name'],
                        "description": item.get('description', ''),
                        "stars": item['stargazers_count'],
                        "url": item['html_url']
                    })
                return repos
        except Exception as e:
            print(f"GitHub 검색 실패: {e}")
        
        return []


# ============================================================================
# External API Manager
# ============================================================================
class ExternalAPIManager:
    """외부 API 관리자 - 5개 무료 API"""
    
    def __init__(self):
        self.youtube_api_key = os.getenv("YOUTUBE_API_KEY", "")
        self.github_token = os.getenv("GITHUB_TOKEN", "")
    
    def search_wikipedia(self, query: str, lang: str = "ko") -> Optional[Dict]:
        """Wikipedia 검색"""
        try:
            base_ko = "https://ko.wikipedia.org/api/rest_v1"
            base_en = "https://en.wikipedia.org/api/rest_v1"
            base = base_ko if lang == "ko" else base_en
            
            url = f"{base}/page/summary/{query.replace(' ', '_')}"
            response = requests.get(url, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                return {
                    "title": data.get("title", ""),
                    "summary": data.get("extract", "")[:500] + "...",
                    "url": data.get("content_urls", {}).get("desktop", {}).get("page", "")
                }
            elif lang == "ko":
                return self.search_wikipedia(query, lang="en")
        except Exception as e:
            print(f"❌ Wikipedia API 오류: {e}")
        return None
    
    def search_arxiv(self, query: str, max_results: int = 3) -> List[Dict]:
        """arXiv 학술 논문 검색"""
        try:
            import xml.etree.ElementTree as ET
            import urllib.parse
            
            encoded_query = urllib.parse.quote(query)
            url = f"http://export.arxiv.org/api/query?search_query=all:{encoded_query}&max_results={max_results}"
            
            response = requests.get(url, timeout=10)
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
                        "published": published_elem.text[:10] if published_elem is not None else ""
                    })
            
            return papers
        except Exception as e:
            print(f"❌ arXiv API 오류: {e}")
        return []
    
    def search_github_repos(self, query: str, max_results: int = 3) -> List[Dict]:
        """GitHub 저장소 검색"""
        try:
            headers = {}
            if self.github_token:
                headers["Authorization"] = f"token {self.github_token}"
            
            url = "https://api.github.com/search/repositories"
            params = {
                "q": query,
                "sort": "stars",
                "order": "desc",
                "per_page": max_results
            }
            
            response = requests.get(url, params=params, headers=headers, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                repos = []
                
                for item in data.get("items", [])[:max_results]:
                    repos.append({
                        "name": item.get("full_name", ""),
                        "description": item.get("description", "")[:200],
                        "url": item.get("html_url", ""),
                        "stars": item.get("stargazers_count", 0),
                        "language": item.get("language", "Unknown")
                    })
                
                return repos
        except Exception as e:
            print(f"❌ GitHub API 오류: {e}")
        return []
    
    def search_stackoverflow(self, query: str, max_results: int = 3) -> List[Dict]:
        """Stack Overflow 검색"""
        try:
            url = "https://api.stackexchange.com/2.3/search/advanced"
            params = {
                "order": "desc",
                "sort": "votes",
                "intitle": query,
                "site": "stackoverflow",
                "pagesize": max_results
            }
            
            response = requests.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                questions = []
                
                for item in data.get("items", [])[:max_results]:
                    questions.append({
                        "title": item.get("title", ""),
                        "url": item.get("link", ""),
                        "score": item.get("score", 0),
                        "answered": item.get("is_answered", False),
                        "tags": ", ".join(item.get("tags", [])[:3])
                    })
                
                return questions
        except Exception as e:
            print(f"❌ Stack Overflow API 오류: {e}")
        return []
    
    def search_youtube_videos(self, query: str, max_results: int = 3) -> List[Dict]:
        """YouTube 비디오 검색"""
        if not self.youtube_api_key:
            print("⚠️ YouTube API 키 없음")
            return []
        
        try:
            url = "https://www.googleapis.com/youtube/v3/search"
            params = {
                "part": "snippet",
                "q": query,
                "type": "video",
                "maxResults": max_results * 2,
                "key": self.youtube_api_key,
                "order": "relevance"
            }
            
            response = requests.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                videos = []
                
                for item in data.get("items", []):
                    snippet = item.get("snippet", {})
                    video_id = item.get("id", {}).get("videoId", "")
                    
                    if video_id:
                        videos.append({
                            "title": snippet.get("title", ""),
                            "description": snippet.get("description", "")[:200] + "...",
                            "url": f"https://www.youtube.com/watch?v={video_id}",
                            "channel": snippet.get("channelTitle", ""),
                            "published": snippet.get("publishedAt", "")[:10]
                        })
                
                return videos[:max_results]
        except Exception as e:
            print(f"❌ YouTube API 오류: {e}")
        return []


# ============================================================================
# Enhanced Chatbot
# ============================================================================
class EnhancedChatbot:
    """고급 교육 챗봇 - Supabase 통합"""
    
    def __init__(self):
        self.db = SupabaseManager()
        self.api_manager = ExternalAPIManager()
        self.embeddings = OpenAIEmbeddings()
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    
    def query(self, question: str, use_apis: Dict[str, bool] = None,
              user_id: int = None) -> str:
        """질문 처리"""
        import time
        start_time = time.time()
        
        if use_apis is None:
            use_apis = {}
        
        # 외부 API 호출
        external_resources = self._fetch_external_resources(question, use_apis)
        
        # 프롬프트 생성
        prompt = f"""질문: {question}

외부 참고 자료:
{external_resources if external_resources else '참고 자료 없음'}

위 정보를 바탕으로 답변해주세요. 외부 링크가 있으면 반드시 포함하세요."""
        
        # 답변 생성
        try:
            answer = self.llm.invoke(prompt).content
        except Exception as e:
            answer = f"❌ 오류 발생: {e}"
        
        response_time = time.time() - start_time
        
        # 저장
        apis_used = [api for api, enabled in use_apis.items() if enabled]
        if user_id and self.db.enabled:
            self.db.save_conversation(
                user_id, question, answer, apis_used, response_time, None
            )
        
        return answer
    
    def _fetch_external_resources(self, question: str, use_apis: Dict[str, bool]) -> str:
        """외부 API 호출"""
        resources = []
        
        if use_apis.get("wikipedia", False):
            wiki = self.api_manager.search_wikipedia(question)
            if wiki:
                resources.append(f"**📚 Wikipedia**: [{wiki['title']}]({wiki['url']})\n{wiki['summary']}")
        
        if use_apis.get("arxiv", False):
            papers = self.api_manager.search_arxiv(question)
            if papers:
                resources.append("\n**📄 arXiv Papers**:")
                for paper in papers:
                    resources.append(f"- [{paper['title']}]({paper['url']}) ({paper['published']})")
        
        if use_apis.get("github", False):
            repos = self.api_manager.search_github_repos(question)
            if repos:
                resources.append("\n**💻 GitHub Repositories**:")
                for repo in repos:
                    resources.append(f"- [{repo['name']}]({repo['url']}) ⭐{repo['stars']} | {repo['language']}")
        
        if use_apis.get("stackoverflow", False):
            questions = self.api_manager.search_stackoverflow(question)
            if questions:
                resources.append("\n**💬 Stack Overflow**:")
                for q in questions:
                    answered = "✅" if q['answered'] else "❓"
                    resources.append(f"- {answered} [{q['title']}]({q['url']}) (Score: {q['score']})")
        
        if use_apis.get("youtube", False):
            videos = self.api_manager.search_youtube_videos(question)
            if videos:
                resources.append("\n**🎥 YouTube Videos**:")
                for video in videos:
                    resources.append(f"- [{video['title']}]({video['url']})\n  Channel: {video['channel']} | {video['published']}")
        
        return "\n".join(resources) if resources else ""
    
    def generate_suggestions(self, question: str, answer: str) -> List[str]:
        """추천 질문 생성"""
        try:
            from langchain_core.prompts import ChatPromptTemplate
            from langchain_core.output_parsers import StrOutputParser
            
            suggestion_prompt = ChatPromptTemplate.from_messages([
                ("system", "후속 질문 4개 생성. 각 15자 이내. 줄바꿈으로 구분. 번호 없이."),
                ("human", "질문: {question}\n답변: {answer}\n\n후속 질문:")
            ])
            
            chain = suggestion_prompt | self.llm | StrOutputParser()
            raw = chain.invoke({"question": question, "answer": answer})
            
            lines = [s.strip() for s in raw.split('\n') if s.strip()]
            cleaned = []
            
            for line in lines:
                for prefix in ['1.', '2.', '3.', '4.', '-', '•', '*']:
                    if line.startswith(prefix):
                        line = line[len(prefix):].strip()
                if line and len(line) > 2:
                    cleaned.append(line[:50])
            
            defaults = ["더 알아보기", "관련 예시", "실제 활용", "추가 질문"]
            while len(cleaned) < 4:
                cleaned.append(defaults[len(cleaned)])
            
            return cleaned[:4]
        except Exception as e:
            print(f"❌ 추천 질문 생성 실패: {e}")
            return ["더 알아보기", "관련 예시", "실제 활용", "추가 질문"]
    
    def generate_learning_note(self, user_id: int, topic: str, 
                              recent_conversations: List[Dict]) -> str:
        """학습 노트 생성"""
        try:
            conv_summary = "\n\n".join([
                f"Q: {conv['question']}\nA: {conv['answer'][:300]}..."
                for conv in recent_conversations[:5]
            ])
            
            prompt = f"""다음 대화를 바탕으로 '{topic}'에 대한 학습 노트를 작성하세요.

대화 내용:
{conv_summary}

학습 노트 형식:
# {topic}

## 📌 핵심 개념

## 📝 주요 내용

## 💡 학습 팁

## 📚 다음 학습 주제
"""
            
            note = self.llm.invoke(prompt).content
            
            # 저장
            questions = [conv['question'] for conv in recent_conversations[:5]]
            self.db.save_learning_note(user_id, topic, note, questions)
            
            return note
        except Exception as e:
            return f"❌ 학습 노트 생성 실패: {e}"
    """강화된 챗봇 (LangChain + Supabase + External APIs)"""
    
    def __init__(self):
        self.db = SupabaseManager()
        self.api_manager = ExternalAPIManager()
        self.embeddings = OpenAIEmbeddings()
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    
    def query(self, question: str, use_apis: List[str] = None, 
              user_id: int = None, chat_session_id: int = None) -> str:
        """질문에 답변"""
        start_time = time.time()
        
        # 외부 리소스 가져오기
        external_resources = ""
        if use_apis:
            external_resources = self._fetch_external_resources(question, use_apis)
        
        # 답변 생성
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful educational assistant."),
            ("user", "{question}\n\n{resources}")
        ])
        
        chain = prompt | self.llm | StrOutputParser()
        
        answer = chain.invoke({
            "question": question,
            "resources": external_resources
        })
        
        response_time = time.time() - start_time
        
        # 저장
        if user_id and self.db.enabled:
            embedding = self.embeddings.embed_query(question)
            self.db.save_conversation(
                user_id, question, answer, chat_session_id,
                use_apis, response_time, embedding
            )
        
        return answer
    
    def generate_suggestions(self, question: str, answer: str) -> List[str]:
        """추천 질문 생성"""
        try:
            suggestion_prompt = ChatPromptTemplate.from_messages([
                ("system", "후속 질문 4개 생성. 각 15자 이내. 줄바꿈으로 구분. 번호 없이."),
                ("human", "질문: {question}\n답변: {answer}\n\n후속 질문:")
            ])
            
            llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
            suggestion_chain = suggestion_prompt | llm | StrOutputParser()
            
            raw = suggestion_chain.invoke({"question": question, "answer": answer})
            lines = [s.strip() for s in raw.split('\n') if s.strip()]
            cleaned = []
            
            for line in lines:
                for prefix in ['1.', '2.', '3.', '4.', '-', '•', '*']:
                    if line.startswith(prefix):
                        line = line[len(prefix):].strip()
                if line and len(line) > 2:
                    cleaned.append(line[:50])
            
            defaults = ["더 알아보기", "관련 예시", "실제 활용", "추가 질문"]
            while len(cleaned) < 4:
                cleaned.append(defaults[len(cleaned)])
            
            return cleaned[:4]
        except Exception as e:
            print(f"❌ 추천 질문 생성 실패: {e}")
            return ["더 알아보기", "관련 예시", "실제 활용", "추가 질문"]
        """외부 API에서 리소스 가져오기"""
        resources = []
        
        if "Wikipedia" in use_apis:
            wiki = self.api_manager.search_wikipedia(question)
            if wiki:
                resources.append(f"**Wikipedia**: {wiki['summary'][:300]}...")
        
        if "arXiv" in use_apis:
            papers = self.api_manager.search_arxiv(question, max_results=2)
            if papers:
                resources.append(f"**arXiv Papers**: {len(papers)} papers found")
                for p in papers:
                    resources.append(f"- {p['title']} ({p['published']})")
        
        if "GitHub" in use_apis:
            repos = self.api_manager.search_github(question, max_results=2)
            if repos:
                resources.append(f"**GitHub Repos**: {len(repos)} repositories found")
                for r in repos:
                    resources.append(f"- {r['name']} (⭐ {r['stars']})")
        
        return "\n".join(resources) if resources else "No external resources found."
    
    def generate_learning_note(self, user_id: int, topic: str, recent_conversations: List[Dict]) -> str:
        """학습 노트 생성"""
        try:
            conv_summary = "\n\n".join([
                f"Q: {conv['question']}\nA: {conv['answer'][:300]}..."
                for conv in recent_conversations[:5]
            ])
            
            prompt = f"""다음 대화를 바탕으로 '{topic}'에 대한 학습 노트를 작성하세요.

대화 내용:
{conv_summary}

학습 노트 형식:
# {topic}

## 📌 핵심 개념
- 개념 1
- 개념 2

## 📝 주요 내용
상세 설명...

## 💡 학습 팁
- 팁 1
- 팁 2
"""
            
            note = self.llm.invoke(prompt).content
            
            # 저장
            questions = [conv['question'] for conv in recent_conversations[:5]]
            self.db.save_learning_note(user_id, topic, note, questions)
            
            return note
        except Exception as e:
            return f"❌ 노트 생성 실패: {e}"


# ============================================================================
# Streamlit App
# ============================================================================
def main():
    st.set_page_config(
        page_title="🎓 Educational Chatbot",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS
    st.markdown("""
    <style>
    .stApp {
        max-width: 100%;
    }
    .main .block-container {
        padding-top: 2rem;
    }
    h1 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # 초기화 (session_state 사용 전에 먼저 초기화)
    def initialize_session_state():
        """세션 상태 초기화"""
        if 'initialized' not in st.session_state:
            st.session_state.initialized = True
            # EnhancedChatbot 초기화를 여기서 지연
            try:
                st.session_state.chatbot = EnhancedChatbot()
            except Exception as e:
                st.error(f"❌ 초기화 실패: {e}")
                st.session_state.chatbot = None
            
            st.session_state.user_id = None
            st.session_state.session_id = None
            st.session_state.project_id = None
            st.session_state.messages = []
            st.session_state.suggestions = ["더 알아보기", "관련 예시", "실제 활용", "추가 질문"]
    
    # 초기화 실행
    initialize_session_state()
    
    # chatbot이 초기화되지 않았으면 오류 표시
    if st.session_state.chatbot is None:
        st.error("❌ Chatbot 초기화 실패. 환경변수를 확인하세요.")
        st.stop()
    
    # 연결 상태 확인 (사이드바 하단에 표시)
    def check_connections():
        """연결 상태 확인"""
        status = {
            'supabase': st.session_state.chatbot.db.enabled,
            'openai': os.getenv('OPENAI_API_KEY') is not None
        }
        return status
    
    # 헤더
    st.title("🎓 Educational Chatbot")
    
    # ========================================================================
    # 사이드바
    # ========================================================================
    with st.sidebar:
        st.header("📋 Menu")
        
        # 로그인
        with st.expander("🔐 Login", expanded=False):
            email = st.text_input("Email", placeholder="your@email.com", key="email_input")
            name = st.text_input("Name", placeholder="Your Name", key="name_input")
            
            if st.button("Login", key="login_btn"):
                if email:
                    user_id = st.session_state.chatbot.db.create_or_get_user(email, name)
                    if user_id:
                        st.session_state.user_id = user_id
                        st.success(f"✅ Logged in as {email}")
                        st.rerun()
                    else:
                        st.error("❌ Login failed")
                else:
                    st.warning("⚠️ Please enter email")
        
        if st.session_state.user_id:
            st.success(f"👤 User ID: {st.session_state.user_id}")
        
        st.markdown("---")
        
        # 새 채팅
        col1, col2 = st.columns(2)
        with col1:
            if st.button("💬 New Chat", use_container_width=True):
                if st.session_state.user_id:
                    session_id = st.session_state.chatbot.db.create_chat_session(
                        st.session_state.user_id,
                        st.session_state.project_id,
                        "New Chat"
                    )
                    st.session_state.session_id = session_id
                    st.session_state.messages = []
                    st.success("✅ New chat created")
                    st.rerun()
                else:
                    st.warning("⚠️ Please login first")
        
        with col2:
            if st.button("🔓 Quick Chat", use_container_width=True):
                if st.session_state.user_id:
                    session_id = st.session_state.chatbot.db.create_chat_session(
                        st.session_state.user_id,
                        None,
                        "Quick Chat"
                    )
                    st.session_state.session_id = session_id
                    st.session_state.project_id = None
                    st.session_state.messages = []
                    st.success("✅ Quick chat created")
                    st.rerun()
                else:
                    st.warning("⚠️ Please login first")
        
        st.markdown("---")
        
        # 프로젝트 & 채팅
        st.subheader("📁 Projects & Chats")
        
        if st.session_state.user_id:
            # 프로젝트 생성
            with st.expander("➕ New Project"):
                project_name = st.text_input("Project Name", key="new_project_name")
                project_desc = st.text_area("Description", key="new_project_desc")
                if st.button("Create", key="create_project_btn"):
                    if project_name:
                        project_id = st.session_state.chatbot.db.create_project(
                            st.session_state.user_id,
                            project_name,
                            project_desc
                        )
                        if project_id:
                            st.success("✅ Project created")
                            st.rerun()
            
            # 프로젝트 목록
            projects = st.session_state.chatbot.db.get_projects(st.session_state.user_id)
            
            if projects:
                project_options = ["(No Project)"] + [f"[{p['id']}] {p['name']}" for p in projects]
                selected_project = st.selectbox(
                    "Select Project",
                    project_options,
                    key="project_select"
                )
                
                if selected_project != "(No Project)":
                    st.session_state.project_id = int(selected_project.split("]")[0][1:])
                else:
                    st.session_state.project_id = None
            
            if st.button("✖️ Clear Project", use_container_width=True):
                st.session_state.project_id = None
                st.rerun()
            
            st.markdown("---")
            
            # 채팅 목록
            st.markdown("**💬 Recent Chats**")
            sessions = st.session_state.chatbot.db.get_chat_sessions(
                st.session_state.user_id,
                st.session_state.project_id
            )
            
            if sessions:
                for session in sessions[:10]:
                    if st.button(
                        f"{session['title'][:30]} ({session.get('message_count', 0)} msgs)",
                        key=f"chat_{session['id']}",
                        use_container_width=True
                    ):
                        st.session_state.session_id = session['id']
                        # 메시지 로드
                        messages = st.session_state.chatbot.db.get_chat_messages(session['id'])
                        st.session_state.messages = []
                        for msg in messages:
                            st.session_state.messages.append({"role": "user", "content": msg['question']})
                            st.session_state.messages.append({"role": "assistant", "content": msg['answer']})
                        st.rerun()
            else:
                st.info("No chats yet")
        
        # 연결 상태 (사이드바 하단)
        st.markdown("---")
        status = check_connections()
        
        with st.expander("🔌 Connection Status", expanded=False):
            if status['supabase']:
                st.success("✅ Supabase Connected")
            else:
                st.error("❌ Supabase Not Connected")
            
            if status['openai']:
                st.success("✅ OpenAI API Ready")
            else:
                st.error("❌ OpenAI API Key Missing")
    
    # ========================================================================
    # 메인 콘텐츠
    # ========================================================================
    tabs = st.tabs(["💬 Chat", "📓 Notes", "📊 Stats"])
    
    # Chat 탭
    with tabs[0]:
        st.header("💬 Conversation")
        
        if st.session_state.session_id:
            st.info(f"📝 Chat Session ID: {st.session_state.session_id}")
        
        # 메시지 표시
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # 입력
        col1, col2 = st.columns([3, 1])
        
        with col1:
            user_input = st.chat_input("Type your message...")
        
        with col2:
            with st.expander("🌐 APIs", expanded=True):
                use_wiki = st.checkbox("📖 Wikipedia", value=False, key="api_wiki")
                use_arxiv = st.checkbox("📄 arXiv", value=False, key="api_arxiv")
                use_github = st.checkbox("💻 GitHub", value=False, key="api_github")
                use_stackoverflow = st.checkbox("💬 Stack Overflow", value=False, key="api_so")
                use_youtube = st.checkbox("🎥 YouTube", value=False, key="api_yt")
        
        if user_input:
            if not st.session_state.user_id:
                st.warning("⚠️ Please login first")
            else:
                # 사용자 메시지 추가
                st.session_state.messages.append({"role": "user", "content": user_input})
                
                # API 설정
                use_apis_dict = {
                    "wikipedia": use_wiki,
                    "arxiv": use_arxiv,
                    "github": use_github,
                    "stackoverflow": use_stackoverflow,
                    "youtube": use_youtube
                }
                
                # 답변 생성
                with st.spinner("🤖 Thinking..."):
                    # query 메서드가 있다고 가정하고 호출
                    if hasattr(st.session_state.chatbot, 'query'):
                        answer = st.session_state.chatbot.query(
                            user_input,
                            use_apis_dict,
                            st.session_state.user_id
                        )
                    else:
                        # 간단한 답변 생성
                        apis_text = ", ".join([k for k, v in use_apis_dict.items() if v])
                        answer = f"답변: {user_input}\n\n사용된 APIs: {apis_text if apis_text else 'None'}"
                
                # 답변 추가
                st.session_state.messages.append({"role": "assistant", "content": answer})
                
                # 추천 질문 생성
                if hasattr(st.session_state.chatbot, 'generate_suggestions'):
                    st.session_state.suggestions = st.session_state.chatbot.generate_suggestions(
                        user_input, answer
                    )
                
                st.rerun()
        
        # 추천 질문 버튼들
        if st.session_state.messages:
            st.markdown("### 💡 Suggested Questions")
            cols = st.columns(2)
            for idx, suggestion in enumerate(st.session_state.suggestions[:4]):
                col_idx = idx % 2
                with cols[col_idx]:
                    if st.button(f"💬 {suggestion}", key=f"suggest_{idx}", use_container_width=True):
                        # 버튼 클릭 시 해당 질문으로 다시 질문
                        st.session_state.messages.append({"role": "user", "content": suggestion})
                        
                        use_apis_dict = {
                            "wikipedia": use_wiki,
                            "arxiv": use_arxiv,
                            "github": use_github,
                            "stackoverflow": use_stackoverflow,
                            "youtube": use_youtube
                        }
                        
                        with st.spinner("🤖 Thinking..."):
                            if hasattr(st.session_state.chatbot, 'query'):
                                answer = st.session_state.chatbot.query(
                                    suggestion,
                                    use_apis_dict,
                                    st.session_state.user_id
                                )
                            else:
                                answer = f"답변: {suggestion}"
                        
                        st.session_state.messages.append({"role": "assistant", "content": answer})
                        
                        if hasattr(st.session_state.chatbot, 'generate_suggestions'):
                            st.session_state.suggestions = st.session_state.chatbot.generate_suggestions(
                                suggestion, answer
                            )
                        
                        st.rerun()
    
    # Notes 탭
    with tabs[1]:
        st.header("📓 Learning Notes")
        
        if st.session_state.user_id:
            col1, col2 = st.columns([2, 1])
            
            with col1:
                topic = st.text_input("Topic", placeholder="Enter topic...")
            
            with col2:
                st.write("")  # 정렬용
                if st.button("🎯 Generate Note", use_container_width=True):
                    if topic:
                        with st.spinner("📝 Generating note..."):
                            recent_convs = st.session_state.chatbot.db.get_recent_conversations(
                                st.session_state.user_id,
                                limit=20
                            )
                            
                            if recent_convs:
                                note = st.session_state.chatbot.generate_learning_note(
                                    st.session_state.user_id,
                                    topic,
                                    recent_convs
                                )
                                st.markdown(note)
                            else:
                                st.warning("⚠️ No conversations found")
                    else:
                        st.warning("⚠️ Please enter a topic")
            
            st.markdown("---")
            
            # 저장된 노트
            st.subheader("📚 Saved Notes")
            notes = st.session_state.chatbot.db.get_learning_notes(st.session_state.user_id)
            
            if notes:
                for note in notes:
                    with st.expander(f"{note['topic']} - {note['created_at'][:10]}"):
                        st.markdown(note['content'])
            else:
                st.info("No notes yet")
        else:
            st.warning("⚠️ Please login to use notes")
    
    # Stats 탭
    with tabs[2]:
        st.header("📊 Statistics")
        
        if st.session_state.user_id:
            recent_convs = st.session_state.chatbot.db.get_recent_conversations(
                st.session_state.user_id,
                limit=50
            )
            
            st.metric("Total Conversations", len(recent_convs))
            
            if recent_convs:
                st.subheader("Recent Questions")
                for conv in recent_convs[:10]:
                    st.write(f"**Q:** {conv['question']}")
                    st.write(f"**A:** {conv['answer'][:200]}...")
                    st.markdown("---")
        else:
            st.warning("⚠️ Please login to view stats")


if __name__ == "__main__":
    # Streamlit이 이 스크립트를 실행하는지 확인
    import sys
    
    # streamlit run으로 실행되었는지 확인
    if 'streamlit' in sys.modules:
        main()
    else:
        print("⚠️  이 앱은 다음 명령어로 실행해야 합니다:")
        print("   streamlit run chatbot_streamlit.py")
        print("\n또는 자동 설치 스크립트를 사용하세요:")
        print("   ./install_uv.sh (Mac/Linux)")
        print("   install_uv.bat (Windows)")