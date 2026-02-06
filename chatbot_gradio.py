"""
Educational Chatbot - ChatGPT Style UI
🎓 완전한 학습 플랫폼: 프로젝트 관리 + 채팅 세션 + 벡터 검색 + 이미지 분석
"""

import os
import re
import time
import json
import base64
import hashlib
from typing import List, Dict, Optional
from datetime import datetime
from pathlib import Path

# LangChain & OpenAI
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Gradio
import gradio as gr
from dotenv import load_dotenv
import requests

# Supabase
try:
    from supabase import create_client, Client
    SUPABASE_AVAILABLE = True
except ImportError:
    SUPABASE_AVAILABLE = False
    print("⚠️ Supabase not installed: pip install supabase==2.3.0")

load_dotenv()

# Gradio 버전 확인
GRADIO_VERSION = gr.__version__
print(f"📊 Supabase: {'✅' if SUPABASE_AVAILABLE else '❌'}")
print(f"🎨 Gradio: {GRADIO_VERSION}")


# ============================================================================
# Utility Functions
# ============================================================================

def convert_to_gradio_format(history):
    """
    Gradio 6.0 메시지 형식으로 변환
    튜플 [(user, bot), ...] → 딕셔너리 [{"role": "user", "content": ...}, ...]
    """
    if not history:
        return []
    
    # 이미 딕셔너리 형식이면 그대로 반환
    if history and isinstance(history[0], dict):
        return history
    
    # 튜플 형식이면 딕셔너리로 변환
    messages = []
    for user_msg, bot_msg in history:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": bot_msg})
    
    return messages

def preprocess_query(query: str, remove_youtube_keywords: bool = False) -> str:
    """쿼리 전처리 - YouTube 키워드 제거"""
    processed = query.strip()
    
    if remove_youtube_keywords:
        keywords = ['유튜브', 'youtube', 'yt', '영상', '동영상', '비디오', 
                   'video', '뷰', 'view', '조회수', '채널', 'channel']
        
        for kw in keywords:
            pattern = rf'\b{re.escape(kw)}\b'
            processed = re.sub(pattern, '', processed, flags=re.IGNORECASE)
        
        processed = ' '.join(processed.split()).strip()
    
    return processed


# ============================================================================
# Supabase Manager
# ============================================================================

class SupabaseManager:
    """Supabase 데이터베이스 관리"""
    
    def __init__(self):
        self.client: Optional[Client] = None
        self.enabled = SUPABASE_AVAILABLE
        
        if not self.enabled:
            return
        
        url = os.getenv("SUPABASE_URL", "")
        key = os.getenv("SUPABASE_KEY", "")
        
        if not url or not key:
            print("❌ Supabase 환경 변수 없음")
            self.enabled = False
            return
        
        try:
            self.client = create_client(url, key)
            print("✅ Supabase 연결 성공")
        except Exception as e:
            print(f"❌ Supabase 연결 실패: {e}")
            self.enabled = False
    
    # ========================================================================
    # User Management
    # ========================================================================
    
    def create_or_get_user(self, email: str, name: str = None) -> Optional[int]:
        """사용자 생성 또는 조회"""
        if not self.client:
            return None
        
        try:
            # 기존 사용자 조회
            result = self.client.table('users').select('id').eq('email', email).execute()
            
            if result.data:
                user_id = result.data[0]['id']
                self.client.table('users').update({
                    'last_login': datetime.utcnow().isoformat()
                }).eq('id', user_id).execute()
                return user_id
            
            # 새 사용자 생성
            if not name:
                name = email.split('@')[0]
            
            result = self.client.table('users').insert({
                'email': email,
                'name': name,
                'last_login': datetime.utcnow().isoformat()
            }).execute()
            
            return result.data[0]['id'] if result.data else None
            
        except Exception as e:
            print(f"❌ 사용자 생성 실패: {e}")
            return None
    
    # ========================================================================
    # Project Management
    # ========================================================================
    
    def create_project(self, user_id: int, name: str, description: str = None) -> Optional[int]:
        """프로젝트 생성"""
        if not self.client:
            return None
        
        try:
            result = self.client.table('projects').insert({
                'user_id': user_id,
                'name': name,
                'description': description
            }).execute()
            
            return result.data[0]['id'] if result.data else None
        except Exception as e:
            print(f"❌ 프로젝트 생성 실패: {e}")
            return None
    
    def get_projects(self, user_id: int) -> List[Dict]:
        """프로젝트 목록"""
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
            print(f"❌ 프로젝트 조회 실패: {e}")
            return []
    
    # ========================================================================
    # Chat Session Management
    # ========================================================================
    
    def create_chat_session(self, user_id: int, project_id: int = None, 
                           title: str = "New Chat") -> Optional[int]:
        """채팅 세션 생성"""
        if not self.client:
            return None
        
        try:
            result = self.client.table('chat_sessions').insert({
                'user_id': user_id,
                'project_id': project_id,
                'title': title
            }).execute()
            
            return result.data[0]['id'] if result.data else None
        except Exception as e:
            print(f"❌ 채팅 세션 생성 실패: {e}")
            return None
    
    def get_chat_sessions(self, user_id: int, project_id: int = None) -> List[Dict]:
        """채팅 세션 목록"""
        if not self.client:
            return []
        
        try:
            query = self.client.table('chat_sessions')\
                .select('*')\
                .eq('user_id', user_id)
            
            if project_id:
                query = query.eq('project_id', project_id)
            else:
                query = query.is_('project_id', 'null')
            
            result = query.order('updated_at', desc=True).execute()
            return result.data if result.data else []
        except Exception as e:
            print(f"❌ 채팅 세션 조회 실패: {e}")
            return []
    
    def search_chat_sessions(self, user_id: int, keyword: str) -> List[Dict]:
        """채팅 검색"""
        if not self.client:
            return []
        
        try:
            result = self.client.table('chat_sessions')\
                .select('*')\
                .eq('user_id', user_id)\
                .ilike('title', f'%{keyword}%')\
                .order('updated_at', desc=True)\
                .execute()
            
            return result.data if result.data else []
        except Exception as e:
            print(f"❌ 채팅 검색 실패: {e}")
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
            print(f"❌ 메시지 조회 실패: {e}")
            return []
    
    def get_recent_conversations(self, user_id: int, limit: int = 20) -> List[Dict]:
        """최근 대화 조회 (세션 상관없이)"""
        if not self.client:
            return []
        
        try:
            result = self.client.table('conversations')\
                .select('*')\
                .eq('user_id', user_id)\
                .order('created_at', desc=True)\
                .limit(limit)\
                .execute()
            
            print(f"📊 총 {len(result.data) if result.data else 0}개 대화 조회됨")
            return result.data if result.data else []
        except Exception as e:
            print(f"❌ 대화 조회 실패: {e}")
            return []
    
    # ========================================================================
    # Conversation Management
    # ========================================================================
    
    def save_conversation(self, user_id: int, question: str, answer: str,
                         chat_session_id: int = None, apis_used: List[str] = None,
                         response_time: float = 0, embedding: List[float] = None):
        """대화 저장"""
        if not self.client:
            return
        
        try:
            # 대화 저장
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
            
            result = self.client.table('conversations').insert(conv_data).execute()
            
            print(f"✅ 대화 저장 완료 (user_id={user_id}, session_id={chat_session_id})")
            
            # 채팅 세션 업데이트
            if chat_session_id:
                # 메시지 카운트 증가
                result = self.client.table('conversations')\
                    .select('id', count='exact')\
                    .eq('chat_session_id', chat_session_id)\
                    .execute()
                
                count = result.count if hasattr(result, 'count') else 1
                
                self.client.table('chat_sessions').update({
                    'updated_at': datetime.utcnow().isoformat(),
                    'message_count': count
                }).eq('id', chat_session_id).execute()
                
                # 첫 메시지면 제목 자동 생성
                if count == 1:
                    self.client.table('chat_sessions').update({
                        'title': question[:50]
                    }).eq('id', chat_session_id).execute()
            
            # 질문 통계 업데이트
            self._update_question_stats(question, response_time)
            
            # API 사용 통계
            if apis_used:
                self._update_api_stats(user_id, apis_used)
                
        except Exception as e:
            print(f"❌ 대화 저장 실패: {e}")
    
    def search_conversations(self, user_id: int, query_embedding: List[float],
                           limit: int = 5, threshold: float = 0.7) -> List[Dict]:
        """벡터 유사도 기반 과거 대화 검색"""
        if not self.client or not query_embedding:
            return []
        
        try:
            result = self.client.rpc('search_conversations', {
                'query_embedding': query_embedding,
                'user_id_param': user_id,
                'match_threshold': threshold,
                'match_count': limit
            }).execute()
            
            return result.data if result.data else []
        except Exception as e:
            print(f"❌ 벡터 검색 실패: {e}")
            return []
    
    # ========================================================================
    # Learning Notes
    # ========================================================================
    
    def save_learning_note(self, user_id: int, topic: str, content: str,
                          related_questions: List[str] = None):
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
            print(f"❌ 노트 저장 실패: {e}")
    
    def get_learning_notes(self, user_id: int, limit: int = 20) -> List[Dict]:
        """학습 노트 목록"""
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
            print(f"❌ 노트 조회 실패: {e}")
            return []
    
    def search_learning_notes(self, user_id: int, keyword: str) -> List[Dict]:
        """노트 검색"""
        if not self.client:
            return []
        
        try:
            result = self.client.table('learning_notes')\
                .select('*')\
                .eq('user_id', user_id)\
                .ilike('topic', f'%{keyword}%')\
                .order('created_at', desc=True)\
                .execute()
            
            return result.data if result.data else []
        except Exception as e:
            print(f"❌ 노트 검색 실패: {e}")
            return []
    
    def get_learning_note_by_id(self, note_id: int) -> Optional[Dict]:
        """노트 상세 조회"""
        if not self.client:
            return None
        
        try:
            result = self.client.table('learning_notes')\
                .select('*')\
                .eq('id', note_id)\
                .single()\
                .execute()
            
            return result.data if result.data else None
        except Exception as e:
            print(f"❌ 노트 조회 실패: {e}")
            return None
    
    # ========================================================================
    # Statistics
    # ========================================================================
    
    def get_popular_questions(self, limit: int = 10) -> List[Dict]:
        """인기 질문"""
        if not self.client:
            return []
        
        try:
            result = self.client.table('question_stats')\
                .select('id, question_text, count, last_asked')\
                .order('count', desc=True)\
                .limit(limit)\
                .execute()
            
            return result.data if result.data else []
        except Exception as e:
            print(f"❌ 인기 질문 조회 실패: {e}")
            return []
    
    def get_question_answers(self, question_text: str, limit: int = 5) -> List[Dict]:
        """특정 질문의 답변들"""
        if not self.client:
            return []
        
        try:
            result = self.client.table('conversations')\
                .select('*')\
                .eq('question', question_text)\
                .order('created_at', desc=True)\
                .limit(limit)\
                .execute()
            
            return result.data if result.data else []
        except Exception as e:
            print(f"❌ 답변 조회 실패: {e}")
            return []
    
    def get_system_stats(self) -> Dict:
        """시스템 통계"""
        if not self.client:
            return {}
        
        try:
            result = self.client.rpc('get_system_stats').execute()
            return result.data[0] if result.data else {}
        except Exception as e:
            print(f"❌ 통계 조회 실패: {e}")
            return {}
    
    # ========================================================================
    # Private Helper Methods
    # ========================================================================
    
    def _update_question_stats(self, question: str, response_time: float):
        """질문 통계 업데이트"""
        try:
            question_hash = hashlib.sha256(question.encode()).hexdigest()
            
            result = self.client.table('question_stats')\
                .select('*')\
                .eq('question_hash', question_hash)\
                .execute()
            
            if result.data:
                stats = result.data[0]
                new_count = stats['count'] + 1
                new_avg = (stats['avg_response_time'] * stats['count'] + response_time) / new_count
                
                self.client.table('question_stats').update({
                    'count': new_count,
                    'avg_response_time': new_avg,
                    'last_asked': datetime.utcnow().isoformat()
                }).eq('question_hash', question_hash).execute()
            else:
                self.client.table('question_stats').insert({
                    'question_hash': question_hash,
                    'question_text': question,
                    'count': 1,
                    'avg_response_time': response_time
                }).execute()
        except Exception as e:
            print(f"⚠️ 질문 통계 업데이트 실패: {e}")
    
    def _update_api_stats(self, user_id: int, apis_used: List[str]):
        """API 사용 통계 업데이트"""
        try:
            for api in apis_used:
                result = self.client.table('api_usage_stats')\
                    .select('*')\
                    .eq('user_id', user_id)\
                    .eq('api_name', api)\
                    .execute()
                
                if result.data:
                    new_count = result.data[0]['usage_count'] + 1
                    self.client.table('api_usage_stats').update({
                        'usage_count': new_count,
                        'last_used': datetime.utcnow().isoformat()
                    }).eq('user_id', user_id).eq('api_name', api).execute()
                else:
                    self.client.table('api_usage_stats').insert({
                        'user_id': user_id,
                        'api_name': api,
                        'usage_count': 1
                    }).execute()
        except Exception as e:
            print(f"⚠️ API 통계 업데이트 실패: {e}")


# ============================================================================
# External API Manager
# ============================================================================

class ExternalAPIManager:
    """외부 API 통합 관리"""
    
    def __init__(self):
        self.youtube_api_key = os.getenv("YOUTUBE_API_KEY", "")
        self.github_token = os.getenv("GITHUB_TOKEN", "")
    
    def search_wikipedia(self, query: str, lang: str = "ko") -> Optional[Dict]:
        """Wikipedia 검색"""
        try:
            base = "https://ko.wikipedia.org/api/rest_v1" if lang == "ko" else "https://en.wikipedia.org/api/rest_v1"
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
            print(f"⚠️ Wikipedia 오류: {e}")
        return None
    
    def search_arxiv(self, query: str, max_results: int = 3) -> List[Dict]:
        """arXiv 논문 검색"""
        try:
            time.sleep(3)  # Rate limit
            
            params = {
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": max_results,
                "sortBy": "relevance",
                "sortOrder": "descending"
            }
            
            response = requests.get("http://export.arxiv.org/api/query", params=params, timeout=10)
            
            if response.status_code == 200:
                import xml.etree.ElementTree as ET
                root = ET.fromstring(response.content)
                
                papers = []
                for entry in root.findall('{http://www.w3.org/2005/Atom}entry'):
                    title = entry.find('{http://www.w3.org/2005/Atom}title')
                    summary = entry.find('{http://www.w3.org/2005/Atom}summary')
                    link = entry.find('{http://www.w3.org/2005/Atom}id')
                    published = entry.find('{http://www.w3.org/2005/Atom}published')
                    
                    if title is not None and summary is not None:
                        papers.append({
                            "title": title.text.strip(),
                            "summary": summary.text.strip()[:300] + "...",
                            "url": link.text if link is not None else "",
                            "published": published.text[:10] if published is not None else ""
                        })
                
                return papers
        except Exception as e:
            print(f"⚠️ arXiv 오류: {e}")
        return []
    
    def search_github(self, query: str, max_results: int = 3) -> List[Dict]:
        """GitHub 저장소 검색"""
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
                "https://api.github.com/search/repositories",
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
                        "language": item.get("language", "Unknown")
                    })
                
                return repos
        except Exception as e:
            print(f"⚠️ GitHub 오류: {e}")
        return []
    
    def search_stackoverflow(self, query: str, max_results: int = 3) -> List[Dict]:
        """Stack Overflow 검색"""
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
                "https://api.stackexchange.com/2.3/search/advanced",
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
                        "tags": ", ".join(item.get("tags", [])[:3])
                    })
                
                return questions
        except Exception as e:
            print(f"⚠️ Stack Overflow 오류: {e}")
        return []
    
    def search_youtube(self, query: str, max_results: int = 3) -> List[Dict]:
        """YouTube 비디오 검색"""
        if not self.youtube_api_key:
            return []
        
        try:
            params = {
                "part": "snippet",
                "q": query,
                "type": "video",
                "maxResults": max_results * 3,
                "key": self.youtube_api_key,
                "order": "date",
                "publishedAfter": "2023-01-01T00:00:00Z",
                "videoEmbeddable": "true",
                "relevanceLanguage": "ko",
                "regionCode": "KR"
            }
            
            response = requests.get(
                "https://www.googleapis.com/youtube/v3/search",
                params=params,
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                videos = []
                
                for item in data.get("items", []):
                    snippet = item.get("snippet", {})
                    video_id = item.get("id", {}).get("videoId", "")
                    
                    if not video_id or len(video_id) != 11:
                        continue
                    
                    videos.append({
                        "title": snippet.get("title", ""),
                        "description": snippet.get("description", "")[:200] + "...",
                        "url": f"https://www.youtube.com/watch?v={video_id}",
                        "channel": snippet.get("channelTitle", ""),
                        "published": snippet.get("publishedAt", "")[:10]
                    })
                    
                    if len(videos) >= max_results:
                        break
                
                return videos[:max_results]
        except Exception as e:
            print(f"⚠️ YouTube 오류: {e}")
        return []


# ============================================================================
# Enhanced Chatbot
# ============================================================================

class EnhancedChatbot:
    """고급 교육 챗봇"""
    
    def __init__(self):
        self.db = SupabaseManager()
        self.api_manager = ExternalAPIManager()
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self._setup_chains()
    
    def _setup_chains(self):
        """LLM 체인 설정"""
        # 답변 체인
        answer_prompt = ChatPromptTemplate.from_messages([
            ("system", """당신은 학습을 돕는 전문 교육 어시스턴트입니다.

답변 규칙:
1. [과거 대화]가 있으면 참고하여 맥락있는 답변을 제공하세요.
2. [외부 참고 자료]에 링크가 제공되면 반드시 답변에 모두 포함하세요.
3. YouTube 동영상 링크가 있으면 "📺 YouTube 동영상" 섹션을 만드세요.
4. 제공되지 않은 외부 소스를 임의로 언급하지 마세요."""),
            ("human", """[과거 대화]
{history}

[외부 참고 자료]
{external}

[질문]
{question}""")
        ])
        
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.chain = answer_prompt | llm | StrOutputParser()
        
        # 추천 질문 체인
        suggestion_prompt = ChatPromptTemplate.from_messages([
            ("system", "후속 질문 4개 생성. 각 15자 이내. 줄바꿈으로 구분. 번호 없이."),
            ("human", "질문: {question}\n답변: {answer}\n\n후속 질문:")
        ])
        
        self.suggestion_chain = suggestion_prompt | llm | StrOutputParser()
        
        # 이미지 분석 체인
        image_prompt = ChatPromptTemplate.from_messages([
            ("system", "이미지를 분석하고 교육적 설명을 제공하세요."),
            ("human", [
                {"type": "text", "text": "{question}"},
                {"type": "image_url", "image_url": "{image_url}"}
            ])
        ])
        
        vision_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.image_chain = image_prompt | vision_llm | StrOutputParser()
    
    def query(self, question: str, use_apis: Dict[str, bool] = None,
              user_id: int = None, chat_session_id: int = None,
              image_data: str = None) -> str:
        """질문 처리"""
        start_time = time.time()
        
        if use_apis is None:
            use_apis = {}
        
        # 이미지 분석
        if image_data:
            return self._analyze_image(question, image_data, user_id, chat_session_id)
        
        # 질문 임베딩
        question_embedding = None
        if self.db.enabled and user_id:
            try:
                question_embedding = self.embeddings.embed_query(question)
            except:
                pass
        
        # 과거 대화 검색
        history_text = ""
        if question_embedding and user_id:
            past_convs = self.db.search_conversations(user_id, question_embedding, limit=3)
            if past_convs:
                print(f"\n🔍 유사한 과거 대화 {len(past_convs)}개 발견")
                history_text = "\n".join([
                    f"- Q: {conv['question']}\n  A: {conv['answer'][:200]}..."
                    for conv in past_convs
                ])
        
        # 외부 API 검색
        external_resources = ""
        apis_used = []
        
        if any(use_apis.values()):
            external_resources = self._fetch_external_resources(question, use_apis)
            apis_used = [api for api, used in use_apis.items() if used]
        
        # 답변 생성
        try:
            print("\n🤖 GPT 응답 생성 중...")
            
            answer = self.chain.invoke({
                "question": question,
                "history": history_text or "관련 과거 대화 없음",
                "external": external_resources or "외부 자료 없음"
            })
            
            print("✅ 응답 완료\n")
            
        except Exception as e:
            answer = f"❌ 오류 발생: {e}"
        
        response_time = time.time() - start_time
        
        # Supabase에 저장
        if user_id and self.db.enabled:
            self.db.save_conversation(
                user_id=user_id,
                question=question,
                answer=answer,
                chat_session_id=chat_session_id,
                apis_used=apis_used,
                response_time=response_time,
                embedding=question_embedding
            )
        
        return answer
    
    def _analyze_image(self, question: str, image_data: str, user_id: int = None,
                      chat_session_id: int = None) -> str:
        """이미지 분석"""
        try:
            if not image_data.startswith("data:image"):
                image_data = f"data:image/jpeg;base64,{image_data}"
            
            print("\n🖼️ 이미지 분석 중...")
            
            answer = self.image_chain.invoke({
                "question": question or "이 이미지에 대해 설명해주세요.",
                "image_url": image_data
            })
            
            print("✅ 이미지 분석 완료\n")
            
            if user_id and self.db.enabled:
                self.db.save_conversation(
                    user_id=user_id,
                    question=f"[이미지] {question}",
                    answer=answer,
                    chat_session_id=chat_session_id,
                    apis_used=["vision"],
                    response_time=0
                )
            
            return answer
        except Exception as e:
            return f"❌ 이미지 분석 실패: {e}"
    
    def _fetch_external_resources(self, question: str, use_apis: Dict[str, bool]) -> str:
        """외부 API 호출"""
        resources = []
        question_lower = question.lower()
        
        # Wikipedia
        if use_apis.get("wikipedia", False):
            if any(kw in question_lower for kw in ['무엇', '설명', '정의', '개념', '이란', '뭐']):
                wiki = self.api_manager.search_wikipedia(question)
                if wiki:
                    resources.append(f"\n**📚 Wikipedia**\n- [{wiki['title']}]({wiki['url']})\n  {wiki['summary']}")
        
        # arXiv
        if use_apis.get("arxiv", False):
            if any(kw in question_lower for kw in ['논문', '연구', '학술', 'paper']):
                papers = self.api_manager.search_arxiv(question, max_results=3)
                if papers:
                    resources.append("\n**📄 학술 논문 (arXiv)**")
                    for paper in papers:
                        resources.append(f"- [{paper['title']}]({paper['url']}) ({paper['published']})\n  {paper['summary']}")
        
        # GitHub
        if use_apis.get("github", False):
            if any(kw in question_lower for kw in ['코드', '예제', '구현', 'code', 'example']):
                repos = self.api_manager.search_github(question, max_results=3)
                if repos:
                    resources.append("\n**💻 GitHub 저장소**")
                    for repo in repos:
                        resources.append(f"- [{repo['name']}]({repo['url']}) ⭐{repo['stars']}\n  {repo['language']} | {repo['description']}")
        
        # Stack Overflow
        if use_apis.get("stackoverflow", False):
            if any(kw in question_lower for kw in ['오류', '에러', '해결', 'error', 'how']):
                questions = self.api_manager.search_stackoverflow(question, max_results=3)
                if questions:
                    resources.append("\n**💬 Stack Overflow**")
                    for q in questions:
                        answered = "✅" if q['answered'] else "❓"
                        resources.append(f"- {answered} [{q['title']}]({q['url']}) (추천 {q['score']})\n  {q['tags']}")
        
        # YouTube
        if use_apis.get("youtube", False):
            youtube_query = preprocess_query(question, remove_youtube_keywords=True)
            print(f"\n🎥 YouTube 검색: '{youtube_query}'")
            
            videos = self.api_manager.search_youtube(youtube_query, max_results=3)
            if videos:
                resources.append("\n**🎥 YouTube 동영상**")
                for video in videos:
                    resources.append(f"- [{video['title']}]({video['url']})\n  {video['channel']} | {video['published']}")
        
        return "\n".join(resources) if resources else "외부 자료를 찾지 못했습니다."
    
    def generate_suggestions(self, question: str, answer: str) -> List[str]:
        """추천 질문 생성"""
        try:
            raw = self.suggestion_chain.invoke({"question": question, "answer": answer})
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
        except:
            return ["더 알아보기", "관련 예시", "실제 활용", "추가 질문"]
    
    def generate_learning_note(self, user_id: int, topic: str,
                              recent_conversations: List[Dict]) -> str:
        """학습 노트 자동 생성"""
        try:
            conv_summary = "\n\n".join([
                f"Q: {conv['question']}\nA: {conv['answer'][:300]}..."
                for conv in recent_conversations[:5]
            ])
            
            prompt = f"""다음 대화를 바탕으로 '{topic}'에 대한 학습 노트를 작성하세요.

대화 내용:
{conv_summary}

**중요 규칙:**
1. Markdown 형식 사용
2. 외부 링크를 포함하지 마세요 (임의 URL 생성 금지)
3. 대화 내용을 기반으로만 작성
4. 구체적이고 실용적인 내용
5. 코드 예제는 실행 가능한 완전한 코드로 작성

**학습 노트 형식:**

# {topic}

## 📌 핵심 개념
- 핵심 개념 1: 설명
- 핵심 개념 2: 설명
- 핵심 개념 3: 설명

## 📝 주요 내용

### 1. [주제명]
상세한 설명...

### 2. [주제명]
상세한 설명...

## 💡 실습 예제

### 예제 1: [제목]
```python
# 완전한 실행 가능한 코드
```

**설명:** 코드 설명

### 예제 2: [제목]
```python
# 완전한 실행 가능한 코드
```

**설명:** 코드 설명

## 🎯 학습 팁
- 팁 1
- 팁 2
- 팁 3

## 📚 다음 학습 주제
- 관련 주제 1
- 관련 주제 2
- 관련 주제 3

---
**생성일:** {datetime.now().strftime("%Y-%m-%d")}  
**기반 대화:** {len(recent_conversations)}개
"""
            
            llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
            note = llm.invoke(prompt).content
            
            # Supabase에 저장
            questions = [conv['question'] for conv in recent_conversations[:5]]
            self.db.save_learning_note(user_id, topic, note, questions)
            
            return note
        except Exception as e:
            return f"❌ 학습 노트 생성 실패: {e}"


# ============================================================================
# ChatGPT Style Gradio Interface
# ============================================================================

def create_chatgpt_interface(chatbot: EnhancedChatbot):
    """ChatGPT 스타일 UI"""
    
    # 전역 상태
    state = {
        "user_id": None,
        "user_email": "",
        "session_id": None,
        "project_id": None
    }
    
    with gr.Blocks(
        title="🎓 Educational Chatbot",
        theme=gr.themes.Soft(),
        css="""
        /* 전체 컨테이너 */
        .gradio-container {
            max-width: 100% !important;
            padding: 0 !important;
        }
        
        /* 헤더 */
        #header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px 30px;
            margin-bottom: 0;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        
        #header h1 {
            color: white !important;
            margin: 0;
        }
        
        #login-status {
            text-align: right;
            color: white !important;
            font-size: 14px;
        }
        
        /* ✅ 사이드바를 flex column으로, 상/하 분리 */
        #sidebar {
        display: flex !important;
        flex-direction: column !important;
        height: calc(100vh - 80px) !important;
        overflow: hidden !important;   /* 바깥 스크롤 방지 */
        }

        /* 위 영역은 고정 */
        #sidebar-top {
        flex: 0 0 auto !important;
        }

        /* 아래 영역을 맨 아래로 밀고, 남는 공간 차지 */
        #sidebar-bottom {
        margin-top: auto !important;   /* ✅ 핵심: 아래로 붙이기 */
        flex: 1 1 auto !important;
        min-height: 0 !important;      /* ✅ 내부 스크롤을 위해 필수 */
        }

        /* 아래 영역 내부 스크롤 */
        #projects-chats-container {
        height: 100% !important;
        overflow-y: auto !important;
        min-height: 0 !important;
        }


        /* 사이드바 - 매우 강력한 세로 강제 */
        #sidebar {
            background-color: #f7f7f8 !important;
            padding: 20px !important;
            height: calc(100vh - 80px) !important;
            overflow-y: auto !important;
            border-right: 1px solid #e0e0e0 !important;
            display: flex !important;
            flex-direction: column !important;
            min-width: 300px !important;
            max-width: 350px !important;
        }
        
        /* 사이드바 내부 모든 요소 */
        #sidebar > * {
            width: 100% !important;
            margin-bottom: 10px !important;
            display: block !important;
        }
        
        /* 사이드바 내부 컨테이너들 */
        #sidebar .block,
        #sidebar .gradio-accordion,
        #sidebar .gradio-button,
        #sidebar .gradio-markdown,
        #sidebar .gradio-textbox,
        #sidebar .gradio-radio {
            width: 100% !important;
            display: flex !important;
            flex-direction: column !important;
        }
        
        #sidebar::-webkit-scrollbar {
            width: 6px;
        }
        
        #sidebar::-webkit-scrollbar-track {
            background: #f1f1f1;
        }
        
        #sidebar::-webkit-scrollbar-thumb {
            background: #888;
            border-radius: 3px;
        }
        
        #sidebar::-webkit-scrollbar-thumb:hover {
            background: #555;
        }
        
        /* 프로젝트/채팅 통합 컨테이너 */
        #projects-chats-container {
            max-height: calc(100vh - 400px) !important;
            overflow-y: auto !important;
            padding: 10px !important;
            background: white !important;
            border-radius: 8px !important;
            border: 1px solid #e0e0e0 !important;
            display: flex !important;
            flex-direction: column !important;
            width: 100% !important;
        }
        
        #projects-chats-container > * {
            width: 100% !important;
            display: block !important;
        }
        
        #projects-chats-container::-webkit-scrollbar {
            width: 6px;
        }
        
        #projects-chats-container::-webkit-scrollbar-track {
            background: #f9f9f9;
        }
        
        #projects-chats-container::-webkit-scrollbar-thumb {
            background: #ccc;
            border-radius: 3px;
        }
        
        #projects-chats-container::-webkit-scrollbar-thumb:hover {
            background: #999;
        }
        
        /* Radio 버튼 스타일 */
        .radio-group {
            max-height: none !important;
            display: flex !important;
            flex-direction: column !important;
        }
        
        /* 모든 Column 세로 배치 강제 */
        [class*="gradio-column"] {
            display: flex !important;
            flex-direction: column !important;
        }
        
        /* Row는 가로 유지 (버튼 그룹용) */
        [class*="gradio-row"] {
            display: flex !important;
            flex-direction: row !important;
        }
        
        /* 버튼 그룹 */
        .gradio-button {
            width: 100%;
            margin-bottom: 8px;
        }
        
        /* 메인 콘텐츠 */
        #main-content {
            padding: 30px;
            max-width: 1000px;
            margin: 0 auto;
        }
        
        /* 채팅 영역 */
        #chatbot {
            border: 1px solid #e0e0e0;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        }
        
        /* 버튼 스타일 */
        .primary-button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
            color: white !important;
            border: none !important;
        }
        
        .primary-button:hover {
            opacity: 0.9;
        }
        
        /* Accordion 스타일 */
        .accordion {
            border: 1px solid #e0e0e0;
            border-radius: 6px;
            margin-bottom: 10px;
        }
        
        /* 입력 필드 */
        .input-field {
            border-radius: 6px;
        }
        </style>
        
        <style>
        """
    ) as demo:
        
        # 상태 저장용 (숨김)
        user_id_state = gr.State(None)
        session_id_state = gr.State(None)
        project_id_state = gr.State(None)
        
        # ====================================================================
        # 상단 헤더
        # ====================================================================
        with gr.Row(elem_id="header"):
            with gr.Column(scale=3):
                gr.Markdown("# 🎓 Educational Chatbot")
            with gr.Column(scale=1):
                login_status_header = gr.Markdown("_Not logged in_", elem_id="login-status")
        
        # ====================================================================
        # 메인 레이아웃
        # ====================================================================
        with gr.Row():
            
            # ================================================================
            # 왼쪽 사이드바
            # ================================================================
            with gr.Column(scale=1, elem_id="sidebar", min_width=300):
                gr.Markdown("## 📋 Menu")
                
                # 로그인
                login_accordion = gr.Accordion("🔐 Login", open=False)
                with login_accordion:
                    email_input = gr.Textbox(label="Email", placeholder="your@email.com")
                    name_input = gr.Textbox(label="Name", placeholder="Your Name")
                    login_btn = gr.Button("Login", variant="primary", size="sm")
                    login_status = gr.Markdown("")
                
                gr.Markdown("---")
                
                # 새 채팅
                with gr.Column():
                    new_chat_btn = gr.Button("💬 New Chat", variant="primary", size="lg")
                    temp_chat_btn = gr.Button("🔓 Quick Chat (No Project)", size="sm")
                
                # 채팅 검색
                with gr.Accordion("🔍 Search Chats", open=False):
                    search_chat_input = gr.Textbox(label="Keyword", placeholder="Search...")
                    search_chat_btn = gr.Button("Search", size="sm")
                
                gr.Markdown("---")
                
                # 프로젝트 및 채팅 통합 (스크롤 가능)
                with gr.Column(elem_id="projects-chats-container"):
                    gr.Markdown("### 📁 Projects & Chats")
                    
                    with gr.Row():
                        new_project_btn = gr.Button("➕ New", size="sm", scale=1)
                        refresh_projects_btn = gr.Button("🔄 Refresh", size="sm", scale=1)
                        clear_project_btn = gr.Button("✖️ Clear", size="sm", scale=1)
                    
                    project_list = gr.Radio(
                        label="Select Project",
                        choices=[],
                        interactive=True
                    )
                    
                    selected_project_info = gr.Markdown("_No project selected_")
                    
                    gr.Markdown("---")
                    
                    refresh_chats_btn = gr.Button("🔄 Refresh Chats", size="sm")
                    
                    chat_list = gr.Radio(
                        label="Recent Chats",
                        choices=[],
                        interactive=True
                    )
            
            # ================================================================
            # 오른쪽 콘텐츠
            # ================================================================
            with gr.Column(scale=4, elem_id="main-content"):
                
                with gr.Tabs():
                    
                    # ========================================================
                    # Chat 탭
                    # ========================================================
                    with gr.Tab("💬 Chat"):
                        current_chat_info = gr.Markdown("_Select or create a chat_")
                        
                        chatbot_ui = gr.Chatbot(
                            height=500,
                            label="Conversation",
                            elem_id="chatbot"
                        )
                        
                        with gr.Row():
                            msg = gr.Textbox(
                                label="Message",
                                placeholder="Type your message...",
                                scale=9
                            )
                            send_btn = gr.Button("Send 📤", scale=1, variant="primary")
                        
                        with gr.Accordion("🌐 External APIs", open=False):
                            with gr.Row():
                                use_wiki = gr.Checkbox(label="📖 Wiki", value=True)
                                use_arxiv = gr.Checkbox(label="📄 arXiv", value=True)
                                use_github = gr.Checkbox(label="💻 GitHub", value=True)
                            with gr.Row():
                                use_so = gr.Checkbox(label="💬 SO", value=True)
                                use_yt = gr.Checkbox(label="🎥 YT", value=True)
                        
                        with gr.Accordion("💡 Suggestions", open=False):
                            with gr.Row():
                                sug1 = gr.Button("", size="sm", visible=False)
                                sug2 = gr.Button("", size="sm", visible=False)
                            with gr.Row():
                                sug3 = gr.Button("", size="sm", visible=False)
                                sug4 = gr.Button("", size="sm", visible=False)
                        
                        clear_btn = gr.Button("🗑️ Clear", size="sm")
                    
                    # ========================================================
                    # Images 탭
                    # ========================================================
                    with gr.Tab("🖼️ Images"):
                        gr.Markdown("## 🖼️ Image Analysis")
                        
                        with gr.Row():
                            with gr.Column():
                                image_input = gr.Image(label="Upload", type="filepath")
                                image_question = gr.Textbox(
                                    label="Question",
                                    placeholder="Describe this image..."
                                )
                                analyze_btn = gr.Button("🔍 Analyze", variant="primary")
                            
                            with gr.Column():
                                image_result = gr.Markdown("_Upload an image_")
                    
                    # ========================================================
                    # Notes 탭
                    # ========================================================
                    with gr.Tab("📓 Notes"):
                        with gr.Row():
                            with gr.Column(scale=2):
                                gr.Markdown("## ✍️ Create Note")
                                topic_input = gr.Textbox(label="Topic", placeholder="Topic")
                                generate_note_btn = gr.Button("🎯 Generate", variant="primary")
                                note_output = gr.Markdown("")
                                
                                gr.Markdown("## 📚 Saved Notes")
                                with gr.Row():
                                    search_note_input = gr.Textbox(label="Search", placeholder="Search...", scale=3)
                                    search_note_btn = gr.Button("🔍", scale=1)
                                    refresh_notes_btn = gr.Button("🔄", scale=1)
                                
                                notes_list = gr.Dataframe(
                                    headers=["ID", "Topic", "Date"],
                                    datatype=["number", "str", "str"],
                                    interactive=False,
                                    wrap=True
                                )
                                
                                gr.Markdown("💡 **Tip:** Click on a row to auto-fill Note ID")
                            
                            with gr.Column(scale=1):
                                gr.Markdown("## 👁️ View Note")
                                note_id_input = gr.Number(label="Note ID", precision=0)
                                view_note_btn = gr.Button("📖 View", variant="secondary")
                                note_detail = gr.Markdown("_Select a note_")
                                related_questions = gr.Markdown("")
                    
                    # ========================================================
                    # Stats 탭
                    # ========================================================
                    with gr.Tab("📊 Stats"):
                        with gr.Row():
                            with gr.Column(scale=2):
                                gr.Markdown("## 📊 System Stats")
                                system_stats = gr.Markdown("")
                                
                                gr.Markdown("## 🔥 Popular Questions")
                                popular_questions = gr.Dataframe(
                                    headers=["ID", "Question", "Count", "Date"],
                                    datatype=["number", "str", "number", "str"],
                                    interactive=False,
                                    wrap=True
                                )
                                refresh_stats_btn = gr.Button("🔄 Refresh", variant="primary")
                                
                                gr.Markdown("💡 **Tip:** Click on a row to auto-fill Question ID")
                            
                            with gr.Column(scale=1):
                                gr.Markdown("## 🔍 Question Detail")
                                question_id_input = gr.Number(label="Question ID", precision=0)
                                view_question_btn = gr.Button("📖 View", variant="secondary")
                                question_detail = gr.Markdown("_Select a question_")
                                question_stats = gr.Markdown("")
                    
                    # ========================================================
                    # Debug 탭 (새로 추가)
                    # ========================================================
                    with gr.Tab("🔧 Debug"):
                        gr.Markdown("## 🔧 데이터 복구 및 디버그")
                        
                        check_data_btn = gr.Button("📊 데이터 확인", variant="primary")
                        data_report = gr.Markdown("_Click button to check data_")
                        
                        gr.Markdown("---")
                        gr.Markdown("### 🔄 수동 복구")
                        
                        with gr.Row():
                            reload_projects_btn = gr.Button("📁 프로젝트 다시 로드")
                            reload_chats_btn = gr.Button("💬 채팅 다시 로드")
                        
                        debug_output = gr.Markdown("")
        
        # 프로젝트 생성 다이얼로그
        with gr.Row(visible=False) as project_dialog:
            with gr.Column():
                gr.Markdown("### 📁 Create New Project")
                project_name = gr.Textbox(label="Project Name", placeholder="AI Study")
                project_desc = gr.Textbox(label="Description", lines=3)
                with gr.Row():
                    create_project_btn = gr.Button("Create", variant="primary")
                    cancel_project_btn = gr.Button("Cancel")
        
        # ====================================================================
        # 이벤트 핸들러
        # ====================================================================
        
        def check_and_restore_data(user_id):
            """데이터 확인 및 복구"""
            if not user_id or not chatbot.db.enabled:
                return "❌ Not logged in or database unavailable"
            
            try:
                # 프로젝트 확인
                projects = chatbot.db.get_projects(user_id)
                
                # 채팅 세션 확인
                sessions = chatbot.db.get_chat_sessions(user_id, project_id=None)
                
                # 전체 대화 확인
                conversations = chatbot.db.get_recent_conversations(user_id, limit=100)
                
                report = f"""## 📊 데이터 복구 보고서

✅ **프로젝트**: {len(projects)}개
✅ **채팅 세션**: {len(sessions)}개  
✅ **전체 대화**: {len(conversations)}개

### 📁 프로젝트 목록
"""
                for p in projects:
                    report += f"- [{p['id']}] {p['name']}\n"
                
                if not projects:
                    report += "_프로젝트가 없습니다_\n"
                
                report += "\n### 💬 최근 채팅\n"
                for s in sessions[:10]:
                    report += f"- [{s['id']}] {s['title']} ({s.get('message_count', 0)} msgs)\n"
                
                if not sessions:
                    report += "_채팅이 없습니다_\n"
                
                print(report)
                return report
                
            except Exception as e:
                error_msg = f"❌ 데이터 복구 실패: {e}"
                print(error_msg)
                return error_msg
        
        def login(email, name):
            if not email or not email.strip():
                return None, "❌ Please enter email", "_Not logged in_", gr.update(), gr.update(), gr.update(open=True)

            if not chatbot.db.enabled:
                return None, "⚠️ Supabase not available", "_Not logged in_", gr.update(), gr.update(), gr.update(open=True)

            user_id = chatbot.db.create_or_get_user(email, name)
            if user_id:
                projects = chatbot.db.get_projects(user_id)
                project_choices = [f"[{p['id']}] {p['name']}" for p in projects]

                sessions = chatbot.db.get_chat_sessions(user_id, project_id=None)
                chat_choices = [f"[{s['id']}] {s['title']} ({s.get('message_count', 0)} msgs)" for s in sessions]

                return (
                    user_id,
                    f"✅ Logged in as {email}",
                    f"👤 {email}",
                    gr.update(choices=project_choices, value=None),
                    gr.update(choices=chat_choices, value=None),
                    gr.update(open=False),   # ✅ 로그인 성공하면 닫기
                )

            return None, "❌ Login failed", "_Not logged in_", gr.update(), gr.update(), gr.update(open=True)

        
        def create_new_chat(user_id, project_id):
            """새 채팅 (프로젝트 연결)"""
            if not user_id:
                return None, [], "_Please login_", gr.update()
            
            session_id = chatbot.db.create_chat_session(user_id, project_id, "New Chat")
            
            if session_id:
                project_name = "No Project"
                if project_id:
                    projects = chatbot.db.get_projects(user_id)
                    for p in projects:
                        if p['id'] == project_id:
                            project_name = p['name']
                            break
                
                return (
                    session_id,
                    [],
                    f"💬 New Chat (Project: {project_name})",
                    get_chat_list(user_id, project_id)
                )
            
            return None, [], "_Failed to create chat_", gr.update()
        
        def create_temp_chat(user_id, project_id):
            """임시 채팅 (프로젝트 없이)"""
            if not user_id:
                return None, None, [], "_Please login_", gr.update(), "_No project selected_"
            
            # 프로젝트 연결 없이 세션 생성
            session_id = chatbot.db.create_chat_session(user_id, None, "Quick Chat")
            
            if session_id:
                print(f"🔓 임시 채팅 생성 (프로젝트 없음): session_id={session_id}")
                return (
                    session_id,
                    None,  # project_id를 None으로
                    [],
                    f"🔓 Quick Chat (No Project)",
                    get_chat_list(user_id, None),
                    "_No project selected_"
                )
            
            return None, project_id, [], "_Failed to create chat_", gr.update(), "_No project selected_"
        
        def get_project_list(user_id):
            """프로젝트 목록"""
            if not user_id:
                return gr.update(choices=[])
            
            try:
                projects = chatbot.db.get_projects(user_id)
                choices = [f"[{p['id']}] {p['name']}" for p in projects]
                
                print(f"📁 프로젝트 로드: {len(projects)}개")
                for p in projects:
                    print(f"   - [{p['id']}] {p['name']}")
                
                return gr.update(choices=choices, value=None)
            except Exception as e:
                print(f"❌ 프로젝트 로드 실패: {e}")
                return gr.update(choices=[])
        
        def get_chat_list(user_id, project_id):
            """채팅 목록"""
            if not user_id:
                return gr.update(choices=[])
            
            try:
                sessions = chatbot.db.get_chat_sessions(user_id, project_id)
                choices = [
                    f"[{s['id']}] {s['title']} ({s.get('message_count', 0)} msgs)"
                    for s in sessions
                ]
                
                print(f"💬 채팅 로드: {len(sessions)}개 (project_id={project_id})")
                for s in sessions[:5]:  # 최대 5개만 출력
                    print(f"   - [{s['id']}] {s['title']}")
                
                return gr.update(choices=choices, value=None)
            except Exception as e:
                print(f"❌ 채팅 로드 실패: {e}")
                return gr.update(choices=[])
        
        def select_project(selected, user_id):
            """프로젝트 선택"""
            if not selected:
                return None, get_chat_list(user_id, None), "_No project selected_"
            
            project_id = int(selected.split("]")[0][1:])
            project_name = selected.split("]")[1].strip()
            
            print(f"📁 프로젝트 선택: [{project_id}] {project_name}")
            
            return (
                project_id, 
                get_chat_list(user_id, project_id),
                f"📁 **Selected:** {project_name}"
            )
        
        def clear_project_selection(user_id):
            """프로젝트 선택 해제"""
            print("✖️ 프로젝트 선택 해제")
            return (
                None,  # project_id를 None으로
                gr.update(value=None),  # Radio 선택 해제
                get_chat_list(user_id, None),  # 프로젝트 없는 채팅 표시
                "_No project selected_"
            )
        
        def load_chat(selected):
            """채팅 로드"""
            if not selected:
                return None, [], "_No chat selected_"
            
            session_id = int(selected.split("]")[0][1:])
            messages = chatbot.db.get_chat_messages(session_id)
            
            # Gradio 6.0 딕셔너리 형식으로 변환
            history = []
            for msg in messages:
                history.append({"role": "user", "content": msg['question']})
                history.append({"role": "assistant", "content": msg['answer']})
            
            return session_id, history, f"💬 {selected}"
        
        def send_message(text, hist, user_id, session_id, project_id, wiki, arxiv, github, so, yt):
            """메시지 전송"""
            if not text.strip():
                return session_id, hist, gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
            
            if not user_id:
                hist_new = hist.copy() if hist else []
                hist_new.append({"role": "user", "content": text})
                hist_new.append({"role": "assistant", "content": "⚠️ Please login first"})
                return session_id, hist_new, gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
            
            # 세션이 없으면 자동 생성
            if not session_id:
                session_id = chatbot.db.create_chat_session(user_id, project_id, "New Chat")
            
            use_apis = {
                "wikipedia": wiki,
                "arxiv": arxiv,
                "github": github,
                "stackoverflow": so,
                "youtube": yt
            }
            
            # 답변 생성
            answer = chatbot.query(
                text,
                use_apis=use_apis,
                user_id=user_id,
                chat_session_id=session_id
            )
            
            # Gradio 6.0 딕셔너리 형식으로 추가
            hist_new = hist.copy() if hist else []
            hist_new.append({"role": "user", "content": text})
            hist_new.append({"role": "assistant", "content": answer})
            
            # 추천 질문
            suggestions = chatbot.generate_suggestions(text, answer)
            
            return (
                session_id,
                hist_new,
                gr.Button(value=suggestions[0], visible=True),
                gr.Button(value=suggestions[1], visible=True),
                gr.Button(value=suggestions[2], visible=True),
                gr.Button(value=suggestions[3], visible=True),
                get_chat_list(user_id, project_id)
            )
        
        def search_chats(keyword, user_id):
            """채팅 검색"""
            if not user_id or not keyword:
                return gr.update()
            
            sessions = chatbot.db.search_chat_sessions(user_id, keyword)
            choices = [
                f"[{s['id']}] {s['title']} ({s.get('message_count', 0)} msgs)"
                for s in sessions
            ]
            
            return gr.update(choices=choices)
        
        def create_project_dialog():
            """프로젝트 생성 다이얼로그 열기"""
            return gr.update(visible=True)
        
        def create_project_action(name, desc, user_id):
            """프로젝트 생성"""
            if not user_id or not name:
                return gr.update(visible=False), "", "", gr.update()
            
            chatbot.db.create_project(user_id, name, desc)
            
            return (
                gr.update(visible=False),
                "",
                "",
                get_project_list(user_id)
            )
        
        def cancel_project_dialog():
            """다이얼로그 닫기"""
            return gr.update(visible=False), "", ""
        
        def analyze_image(question, image, user_id, session_id):
            """이미지 분석"""
            if not image:
                return "⚠️ Please upload an image"
            
            if not user_id:
                return "⚠️ Please login first"
            
            try:
                with open(image, "rb") as f:
                    image_data = base64.b64encode(f.read()).decode()
            except:
                return "❌ Failed to read image"
            
            answer = chatbot.query(
                question or "Describe this image",
                user_id=user_id,
                chat_session_id=session_id,
                image_data=image_data
            )
            
            return answer
        
        def generate_note(topic, user_id):
            """노트 생성"""
            if not user_id:
                return "⚠️ Please login first"
            
            # 최근 대화 가져오기 (세션 상관없이)
            recent_convs = chatbot.db.get_recent_conversations(user_id, limit=20)
            
            if not recent_convs:
                return """⚠️ No conversations found!

**💡 How to create notes:**
1. Go to the **💬 Chat** tab
2. Ask some questions (at least 3-5)
3. Come back here and generate notes

**Example questions:**
- "What is machine learning?"
- "Explain deep learning"
- "Difference between AI and ML"
"""
            
            print(f"📝 총 {len(recent_convs)}개 대화로 '{topic}' 노트 생성 중...")
            
            note = chatbot.generate_learning_note(user_id, topic, recent_convs)
            return note
        
        def on_note_select(evt: gr.SelectData):
            """노트 테이블 행 선택 시"""
            if evt.index is not None:
                row_index = evt.index[0]
                # 테이블 데이터에서 ID 가져오기
                return evt.value  # 선택된 셀의 값 (ID)
            return None
        
        def get_notes(user_id):
            """노트 목록"""
            if not user_id:
                return []
            
            notes = chatbot.db.get_learning_notes(user_id)
            return [[n['id'], n['topic'], n['created_at'][:10]] for n in notes]
        
        def search_notes(keyword, user_id):
            """노트 검색"""
            if not user_id:
                return []
            
            if not keyword:
                return get_notes(user_id)
            
            notes = chatbot.db.search_learning_notes(user_id, keyword)
            return [[n['id'], n['topic'], n['created_at'][:10]] for n in notes]
        
        def view_note(note_id):
            """노트 보기"""
            if not note_id:
                return "_Enter note ID_", ""
            
            note = chatbot.db.get_learning_note_by_id(int(note_id))
            
            if not note:
                return "❌ Note not found", ""
            
            content = f"# {note['topic']}\n\n**Created**: {note['created_at'][:10]}\n\n---\n\n{note['content']}"
            
            related = ""
            if note.get('related_questions'):
                questions = note['related_questions']
                if isinstance(questions, list):
                    related = "**Related Questions:**\n\n" + "\n".join([f"{i}. {q}" for i, q in enumerate(questions, 1)])
            
            return content, related if related else "_No related questions_"
        
        def on_question_select(evt: gr.SelectData):
            """질문 테이블 행 선택 시"""
            if evt.index is not None:
                return evt.value  # 선택된 셀의 값
            return None
        
        def get_system_statistics():
            """시스템 통계"""
            stats = chatbot.db.get_system_stats()
            
            return f"""
**Total Users**: {stats.get('total_users', 0)}  
**Total Questions**: {stats.get('total_questions', 0)}  
**Today's Questions**: {stats.get('today_questions', 0)}  
**Avg Response Time**: {stats.get('avg_time', 0):.2f}s
"""
        
        def get_popular():
            """인기 질문"""
            questions = chatbot.db.get_popular_questions(10)
            return [[q['id'], q['question_text'][:100], q['count'], str(q.get('last_asked', ''))] for q in questions]
        
        def view_question(question_id):
            """질문 답변 보기"""
            if not question_id:
                return "_Enter question ID_", ""
            
            try:
                result = chatbot.db.client.table('question_stats')\
                    .select('*')\
                    .eq('id', int(question_id))\
                    .single()\
                    .execute()
                
                if not result.data:
                    return "❌ Question not found", ""
                
                stat = result.data
                question_text = stat['question_text']
                
                answers = chatbot.db.get_question_answers(question_text, limit=5)
                
                if not answers:
                    return f"**Q**: {question_text}\n\n❌ No answers found", ""
                
                latest = answers[0]
                content = f"**Q**: {question_text}\n\n**Latest Answer** ({latest['created_at'][:10]}):\n\n{latest['answer']}\n\n---\n\n**Total Answers**: {len(answers)}"
                
                stats_text = f"""**Statistics**

- **Asked**: {stat['count']} times
- **Avg Response Time**: {stat.get('avg_response_time', 0):.2f}s
- **Last Asked**: {stat.get('last_asked', '')[:10]}
"""
                
                return content, stats_text
                
            except Exception as e:
                return f"❌ Error: {e}", ""
        
        # ================================================================
        # 이벤트 연결
        # ================================================================
        
        # 로그인
        login_btn.click(
            login,
            [email_input, name_input],
            [user_id_state, login_status, login_status_header, project_list, chat_list, login_accordion]
        )


        
        # 새 채팅
        new_chat_btn.click(
            create_new_chat,
            [user_id_state, project_id_state],
            [session_id_state, chatbot_ui, current_chat_info, chat_list]
        )
        
        # 임시 채팅 (프로젝트 없이)
        temp_chat_btn.click(
            create_temp_chat,
            [user_id_state, project_id_state],
            [session_id_state, project_id_state, chatbot_ui, current_chat_info, chat_list, selected_project_info]
        )
        
        # 메시지 전송
        api_inputs = [msg, chatbot_ui, user_id_state, session_id_state, project_id_state, 
                     use_wiki, use_arxiv, use_github, use_so, use_yt]
        outputs = [session_id_state, chatbot_ui, sug1, sug2, sug3, sug4, chat_list]
        
        send_btn.click(send_message, api_inputs, outputs).then(lambda: "", None, msg)
        msg.submit(send_message, api_inputs, outputs).then(lambda: "", None, msg)
        
        # 추천 질문
        for sug_btn in [sug1, sug2, sug3, sug4]:
            sug_btn.click(
                lambda btn, hist, uid, sid, pid, w, a, g, s, y: send_message(btn, hist, uid, sid, pid, w, a, g, s, y),
                [sug_btn, chatbot_ui, user_id_state, session_id_state, project_id_state,
                 use_wiki, use_arxiv, use_github, use_so, use_yt],
                outputs
            )
        
        # 프로젝트
        project_list.change(
            select_project,
            [project_list, user_id_state],
            [project_id_state, chat_list, selected_project_info]
        )
        
        new_project_btn.click(create_project_dialog, outputs=[project_dialog])
        create_project_btn.click(
            create_project_action,
            [project_name, project_desc, user_id_state],
            [project_dialog, project_name, project_desc, project_list]
        )
        cancel_project_btn.click(
            cancel_project_dialog,
            outputs=[project_dialog, project_name, project_desc]
        )
        
        refresh_projects_btn.click(
            get_project_list,
            [user_id_state],
            [project_list]
        )
        
        # 프로젝트 선택 해제
        clear_project_btn.click(
            clear_project_selection,
            [user_id_state],
            [project_id_state, project_list, chat_list, selected_project_info]
        )
        
        # 채팅
        chat_list.change(
            load_chat,
            [chat_list],
            [session_id_state, chatbot_ui, current_chat_info]
        )
        
        refresh_chats_btn.click(
            get_chat_list,
            [user_id_state, project_id_state],
            [chat_list]
        )
        
        search_chat_btn.click(
            search_chats,
            [search_chat_input, user_id_state],
            [chat_list]
        )
        
        clear_btn.click(lambda: [], outputs=[chatbot_ui])
        
        # 이미지
        analyze_btn.click(
            analyze_image,
            [image_question, image_input, user_id_state, session_id_state],
            [image_result]
        )
        
        # 노트
        generate_note_btn.click(
            generate_note,
            [topic_input, user_id_state],
            [note_output]
        )
        
        refresh_notes_btn.click(
            get_notes,
            [user_id_state],
            [notes_list]
        )
        
        search_note_btn.click(
            search_notes,
            [search_note_input, user_id_state],
            [notes_list]
        )
        
        # 노트 테이블 행 선택 시 ID 자동 입력
        notes_list.select(
            on_note_select,
            outputs=[note_id_input]
        )
        
        view_note_btn.click(
            view_note,
            [note_id_input],
            [note_detail, related_questions]
        )
        
        # 통계
        refresh_stats_btn.click(
            get_system_statistics,
            outputs=[system_stats]
        ).then(
            get_popular,
            outputs=[popular_questions]
        )
        
        # 질문 테이블 행 선택 시 ID 자동 입력
        popular_questions.select(
            on_question_select,
            outputs=[question_id_input]
        )
        
        view_question_btn.click(
            view_question,
            [question_id_input],
            [question_detail, question_stats]
        )
        
        # 디버그
        check_data_btn.click(
            check_and_restore_data,
            [user_id_state],
            [data_report]
        )
        
        reload_projects_btn.click(
            get_project_list,
            [user_id_state],
            [project_list]
        ).then(
            lambda: "✅ 프로젝트 다시 로드 완료",
            outputs=[debug_output]
        )
        
        reload_chats_btn.click(
            get_chat_list,
            [user_id_state, project_id_state],
            [chat_list]
        ).then(
            lambda: "✅ 채팅 다시 로드 완료",
            outputs=[debug_output]
        )
    
    return demo


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("🎓 Educational Chatbot - ChatGPT Style")
    print("="*80)
    
    bot = EnhancedChatbot()
    
    print("\n✅ Chatbot Ready!")
    print("\n🌐 Features:")
    print("  ✅ Projects & Chat Sessions")
    print("  ✅ Vector Search (Past Conversations)")
    print("  ✅ 5 External APIs")
    print("  ✅ Image Analysis (GPT-4 Vision)")
    print("  ✅ Learning Notes")
    print("  ✅ Statistics")
    print("\n🚀 Starting Interface...\n")
    
    demo = create_chatgpt_interface(bot)
    demo.launch(share=True, server_name="0.0.0.0", server_port=7860)