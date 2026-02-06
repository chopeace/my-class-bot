"""
Educational Chatbot with Supabase - Complete Migration
✨ 기능: 벡터 검색 + 대화 기록 + 이미지 분석 + 코드 실행 + 학습 경로 추천
"""
import os
from typing import List, Dict, Optional, Any
from pathlib import Path
from datetime import datetime, timedelta
import hashlib
import time
import re
import json
import base64

# PDF & LangChain
import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Gradio & Utils
import gradio as gr
from dotenv import load_dotenv
from packaging import version
import requests

# Supabase
try:
    from supabase import create_client, Client
    SUPABASE_AVAILABLE = True
except ImportError:
    SUPABASE_AVAILABLE = False
    print("⚠️ Supabase 미설치. 설치 방법:")
    print("   pip install supabase==2.3.0 --break-system-packages")

load_dotenv()

GRADIO_VERSION = version.parse(gr.__version__)
USE_MESSAGES_FORMAT = GRADIO_VERSION >= version.parse("4.0.0")

print(f"🔍 Gradio 버전: {gr.__version__}")
print(f"📊 Supabase: {'✅ 사용 가능' if SUPABASE_AVAILABLE else '❌ 미설치'}")


# ============================================================================
# Query Preprocessor
# ============================================================================

def preprocess_query(query: str, selected_sources: list) -> str:
    """
    쿼리 전처리 및 확장
    YouTube가 선택된 경우 유튜브 관련 키워드 제거
    """
    enhanced_query = query.strip()
    
    # YouTube가 선택된 경우 유튜브 관련 키워드 제거
    youtube_keywords = [
        '유튜브', 'youtube', 'yt',
        '영상', '동영상', '비디오', 'video',
        '뷰', 'view', '조회수',
        '채널', 'channel'
    ]
    
    if 'youtube' in selected_sources:
        print(f"\n{'='*70}")
        print("🧹 YouTube 키워드 제거 활성화")
        print(f"   원본 쿼리: '{query}'")
        
        for keyword in youtube_keywords:
            pattern = rf'\b{re.escape(keyword)}\b'
            before = enhanced_query
            enhanced_query = re.sub(pattern, '', enhanced_query, flags=re.IGNORECASE)
            
            if before != enhanced_query:
                print(f"   제거된 키워드: '{keyword}'")
        
        enhanced_query = ' '.join(enhanced_query.split()).strip()
        
        print(f"   처리된 쿼리: '{enhanced_query}'")
        print("="*70 + "\n")
    
    return enhanced_query.strip()


# ============================================================================
# Supabase Database Manager
# ============================================================================

class SupabaseManager:
    """Supabase 통합 관리자 - 벡터 검색 + 대화 기록"""
    
    def __init__(self):
        self.client: Optional[Client] = None
        self.enabled = SUPABASE_AVAILABLE
        
        if not self.enabled:
            print("⚠️ Supabase 비활성화 - 기본 기능만 실행됩니다.")
            return
        
        self.url = os.getenv("SUPABASE_URL", "")
        self.key = os.getenv("SUPABASE_KEY", "")
        
        if not self.url or not self.key:
            print("❌ Supabase 환경 변수 없음 (.env 파일 확인)")
            print("   필요: SUPABASE_URL, SUPABASE_KEY")
            self.enabled = False
            return
        
        self._connect()
    
    def _connect(self):
        """Supabase 연결"""
        try:
            self.client = create_client(self.url, self.key)
            print(f"✅ Supabase 연결 성공")
            
            # 테이블 존재 확인
            self._verify_tables()
        except Exception as e:
            print(f"❌ Supabase 연결 실패: {e}")
            self.client = None
            self.enabled = False
    
    def _verify_tables(self):
        """테이블 존재 확인"""
        if not self.client:
            return
        
        try:
            # users 테이블 확인
            result = self.client.table('users').select('id').limit(1).execute()
            print("✅ Supabase 테이블 확인 완료")
        except Exception as e:
            print(f"⚠️ 테이블 확인 실패: {e}")
            print("💡 Supabase Dashboard에서 SQL 스키마를 실행하세요!")
    
    # ========================================================================
    # User Management
    # ========================================================================
    
    def create_or_get_user(self, email: str, name: str = None) -> Optional[int]:
        """사용자 생성 또는 조회"""
        if not self.client:
            return None
        
        try:
            # 사용자 조회
            result = self.client.table('users').select('id').eq('email', email).execute()
            
            if result.data and len(result.data) > 0:
                user_id = result.data[0]['id']
                
                # 마지막 로그인 시간 업데이트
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
            
            if result.data and len(result.data) > 0:
                return result.data[0]['id']
            
        except Exception as e:
            print(f"❌ 사용자 생성/조회 실패: {e}")
        
        return None
    
    # ========================================================================
    # Conversation Management
    # ========================================================================
    
    def save_conversation(self, user_id: int, question: str, answer: str,
                         apis_used: List[str] = None, response_time: float = 0,
                         embedding: List[float] = None):
        """대화 저장 (벡터 임베딩 포함)"""
        if not self.client:
            return
        
        try:
            # 대화 저장
            conv_data = {
                'user_id': user_id,
                'question': question,
                'answer': answer,
                'apis_used': apis_used,
                'response_time': response_time
            }
            
            # 임베딩이 있으면 추가
            if embedding:
                conv_data['embedding'] = embedding
            
            self.client.table('conversations').insert(conv_data).execute()
            
            # 사용자 질문 카운트 증가
            self.client.rpc('increment_user_questions', {'user_id_param': user_id}).execute()
            
            # 질문 통계 업데이트
            question_hash = hashlib.sha256(question.encode()).hexdigest()
            
            # 기존 통계 확인
            result = self.client.table('question_stats').select('*').eq('question_hash', question_hash).execute()
            
            if result.data and len(result.data) > 0:
                # 업데이트
                stats = result.data[0]
                new_count = stats['count'] + 1
                new_avg_time = (stats['avg_response_time'] * stats['count'] + response_time) / new_count
                
                self.client.table('question_stats').update({
                    'count': new_count,
                    'avg_response_time': new_avg_time
                }).eq('question_hash', question_hash).execute()
            else:
                # 신규 삽입
                self.client.table('question_stats').insert({
                    'question_hash': question_hash,
                    'question_text': question,
                    'count': 1,
                    'avg_response_time': response_time
                }).execute()
            
            # API 사용 통계
            if apis_used:
                for api in apis_used:
                    # 기존 통계 확인
                    result = self.client.table('api_usage_stats').select('*').eq('user_id', user_id).eq('api_name', api).execute()
                    
                    if result.data and len(result.data) > 0:
                        # 업데이트
                        new_count = result.data[0]['usage_count'] + 1
                        self.client.table('api_usage_stats').update({
                            'usage_count': new_count
                        }).eq('user_id', user_id).eq('api_name', api).execute()
                    else:
                        # 신규 삽입
                        self.client.table('api_usage_stats').insert({
                            'user_id': user_id,
                            'api_name': api,
                            'usage_count': 1
                        }).execute()
            
        except Exception as e:
            print(f"❌ 대화 저장 실패: {e}")
    
    def search_conversations(self, user_id: int, query_embedding: List[float], 
                           limit: int = 5, threshold: float = 0.7) -> List[Dict]:
        """벡터 유사도 기반 과거 대화 검색"""
        if not self.client or not query_embedding:
            return []
        
        try:
            # RPC 함수 호출 (벡터 유사도 검색)
            result = self.client.rpc('search_conversations', {
                'query_embedding': query_embedding,
                'user_id_param': user_id,
                'match_threshold': threshold,
                'match_count': limit
            }).execute()
            
            return result.data if result.data else []
        except Exception as e:
            print(f"❌ 대화 검색 실패: {e}")
            return []
    
    def get_recent_conversations(self, user_id: int, limit: int = 10) -> List[Dict]:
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
            print(f"❌ 최근 대화 조회 실패: {e}")
            return []
    
    # ========================================================================
    # Statistics
    # ========================================================================
    
    def get_user_stats(self, user_id: int) -> Dict:
        """사용자 통계"""
        if not self.client:
            return {}
        
        try:
            # 기본 통계
            result = self.client.rpc('get_user_stats', {'user_id_param': user_id}).execute()
            
            if result.data and len(result.data) > 0:
                stats = result.data[0]
            else:
                stats = {
                    'total_conversations': 0,
                    'avg_response_time': 0,
                    'last_conversation': None
                }
            
            # 가장 많이 사용한 API
            api_result = self.client.table('api_usage_stats')\
                .select('api_name, usage_count')\
                .eq('user_id', user_id)\
                .order('usage_count', desc=True)\
                .limit(5)\
                .execute()
            
            return {
                "total": stats.get('total_conversations', 0),
                "avg_time": round(stats.get('avg_response_time', 0) or 0, 2),
                "last_conv": str(stats.get('last_conversation', 'N/A')),
                "top_apis": api_result.data if api_result.data else []
            }
        except Exception as e:
            print(f"❌ 통계 조회 실패: {e}")
            return {}
    
    def get_popular_questions(self, limit: int = 10) -> List[Dict]:
        """인기 질문"""
        if not self.client:
            return []
        
        try:
            result = self.client.table('question_stats')\
                .select('id, question_hash, question_text, count, last_asked')\
                .order('count', desc=True)\
                .limit(limit)\
                .execute()
            
            return result.data if result.data else []
        except Exception as e:
            print(f"❌ 인기 질문 조회 실패: {e}")
            return []
    
    def get_system_stats(self) -> Dict:
        """전체 시스템 통계"""
        if not self.client:
            return {}
        
        try:
            result = self.client.rpc('get_system_stats').execute()
            
            if result.data and len(result.data) > 0:
                return result.data[0]
            
            return {}
        except Exception as e:
            print(f"❌ 시스템 통계 조회 실패: {e}")
            return {}
    
    # ========================================================================
    # Learning Notes (NEW)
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
            print(f"❌ 학습 노트 저장 실패: {e}")
    
    def get_learning_notes(self, user_id: int, limit: int = 20) -> List[Dict]:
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
            print(f"❌ 학습 노트 조회 실패: {e}")
            return []
    
    def search_learning_notes(self, user_id: int, keyword: str, limit: int = 20) -> List[Dict]:
        """학습 노트 검색"""
        if not self.client:
            return []
        
        try:
            result = self.client.table('learning_notes')\
                .select('*')\
                .eq('user_id', user_id)\
                .ilike('topic', f'%{keyword}%')\
                .order('created_at', desc=True)\
                .limit(limit)\
                .execute()
            
            return result.data if result.data else []
        except Exception as e:
            print(f"❌ 학습 노트 검색 실패: {e}")
            return []
    
    def get_learning_note_by_id(self, note_id: int) -> Optional[Dict]:
        """특정 학습 노트 조회"""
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
            print(f"❌ 학습 노트 조회 실패: {e}")
            return None
    
    def get_question_answers(self, question_text: str, limit: int = 5) -> List[Dict]:
        """특정 질문에 대한 모든 답변 조회"""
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
            print(f"❌ 질문 답변 조회 실패: {e}")
            return []
    
    def get_question_stat_by_hash(self, question_hash: str) -> Optional[Dict]:
        """질문 통계 조회 (hash 기반)"""
        if not self.client:
            return None
        
        try:
            result = self.client.table('question_stats')\
                .select('*')\
                .eq('question_hash', question_hash)\
                .single()\
                .execute()
            
            return result.data if result.data else None
        except Exception as e:
            print(f"❌ 질문 통계 조회 실패: {e}")
            return None


# ============================================================================
# External API Manager
# ============================================================================

class ExternalAPIManager:
    """외부 API 관리자 - 5개 무료 API"""
    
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
        """위키백과 검색"""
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
                return self.search_wikipedia(query, lang="en")
        except Exception as e:
            print(f"❌ Wikipedia API 오류: {e}")
        return None
    
    def search_arxiv(self, query: str, max_results: int = 3) -> List[Dict]:
        """arXiv 학술 논문 검색"""
        try:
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
                print("⚠️ GitHub API 제한 초과")
        except Exception as e:
            print(f"❌ GitHub API 오류: {e}")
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
        """YouTube 비디오 검색"""
        if not self.youtube_api_key:
            print("⚠️ YouTube API 키 없음")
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
                "videoSyndicated": "true",
                "safeSearch": "moderate",
                "relevanceLanguage": "ko",
                "regionCode": "KR"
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
                    id_info = item.get("id", {})
                    
                    video_id = None
                    
                    if isinstance(id_info, dict):
                        kind = id_info.get("kind", "")
                        if kind != "youtube#video":
                            continue
                        video_id = id_info.get("videoId", "")
                    elif isinstance(id_info, str):
                        video_id = id_info
                    
                    if not video_id or len(video_id) != 11:
                        continue
                    
                    unique_chars = len(set(video_id))
                    if unique_chars < 5:
                        continue
                    
                    if video_id.startswith("UC"):
                        continue
                    
                    if snippet.get("liveBroadcastContent") == "live":
                        continue
                    
                    videos.append({
                        "title": snippet.get("title", ""),
                        "description": snippet.get("description", "")[:200] + "...",
                        "url": f"https://www.youtube.com/watch?v={video_id}",
                        "channel": snippet.get("channelTitle", ""),
                        "published": snippet.get("publishedAt", "")[:10],
                        "thumbnail": snippet.get("thumbnails", {}).get("default", {}).get("url", ""),
                        "source": "YouTube"
                    })
                    
                    if len(videos) >= max_results * 2:
                        break
                
                if videos and os.getenv("YOUTUBE_VERIFY", "true").lower() == "true":
                    videos = self._verify_youtube_videos(videos)
                
                return videos[:max_results]
            
        except Exception as e:
            print(f"❌ YouTube API 오류: {e}")
        
        return []
    
    def _verify_youtube_videos(self, videos: List[Dict]) -> List[Dict]:
        """YouTube 비디오 검증"""
        if not self.youtube_api_key or not videos:
            return videos
        
        try:
            video_ids = []
            for video in videos:
                url = video.get("url", "")
                if "watch?v=" in url:
                    video_id = url.split("watch?v=")[1].split("&")[0]
                    video_ids.append(video_id)
            
            if not video_ids:
                return videos
            
            params = {
                "part": "status,contentDetails",
                "id": ",".join(video_ids),
                "key": self.youtube_api_key
            }
            
            response = requests.get(
                f"{self.youtube_base}/videos",
                params=params,
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                valid_video_ids = set()
                
                for item in data.get("items", []):
                    video_id = item.get("id", "")
                    status = item.get("status", {})
                    
                    privacy_status = status.get("privacyStatus", "")
                    embeddable = status.get("embeddable", False)
                    
                    if privacy_status in ["public", "unlisted"] and embeddable:
                        valid_video_ids.add(video_id)
                
                verified_videos = []
                for video in videos:
                    url = video.get("url", "")
                    if "watch?v=" in url:
                        video_id = url.split("watch?v=")[1].split("&")[0]
                        if video_id in valid_video_ids:
                            verified_videos.append(video)
                
                return verified_videos
            
        except Exception as e:
            print(f"⚠️ YouTube 검증 오류: {e}")
        
        return videos


# ============================================================================
# Enhanced Chatbot with Supabase
# ============================================================================

class EnhancedChatbot:
    """고급 교육 챗봇 - Supabase 통합"""
    
    def __init__(self, pdf_directory: str = "pdf"):
        self.pdf_directory = pdf_directory
        self.chain = None
        self.suggestion_chain = None
        self.image_chain = None
        self.api_manager = ExternalAPIManager()
        self.db = SupabaseManager()
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        
        self._load_documents()
        self._setup_chains()
    
    def _load_documents(self):
        """문서 로딩 및 Supabase에 저장"""
        print("📚 문서 로딩 중...")
        pdf_files = sorted(Path(self.pdf_directory).glob("*.pdf"))
        
        if not pdf_files:
            print("⚠️ PDF 파일 없음")
            return
        
        print(f"📄 {len(pdf_files)}개 PDF 파일 발견")
        
        # TODO: PDF를 Supabase에 벡터로 저장하는 로직 추가 가능
    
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
    
    def _fetch_external_resources(self, question: str, use_apis: Dict[str, bool]) -> str:
        """외부 API 호출"""
        resources = []
        question_lower = question.lower()
        
        # YouTube 검색용 쿼리 (YouTube가 활성화되면 무조건 키워드 제거 적용)
        youtube_query = question
        if use_apis.get("youtube", False):
            youtube_query = preprocess_query(question, ['youtube'])
            print(f"\n🔧 YouTube 쿼리 전처리 결과:")
            print(f"   원본: '{question}'")
            print(f"   처리: '{youtube_query}'")
        
        # Wikipedia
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
        
        # arXiv
        if use_apis.get("arxiv", False):
            if any(kw in question_lower for kw in ['논문', '연구', '학술', '알고리즘', '이론', 'paper']):
                print("🔍 arXiv 검색 중...")
                papers = self.api_manager.search_arxiv(question, max_results=4)
                if papers:
                    resources.append("\n**📄 학술 논문 (arXiv)**")
                    for paper in papers:
                        resources.append(f"- [{paper['title']}]({paper['url']}) ({paper['published']})\n  {paper['summary']}")
        
        # GitHub
        if use_apis.get("github", False):
            if any(kw in question_lower for kw in ['코드', '예제', '구현', '라이브러리', '프로젝트', 'code', 'example']):
                print("🔍 GitHub 검색 중...")
                repos = self.api_manager.search_github_repos(question, max_results=4)
                if repos:
                    resources.append("\n**💻 GitHub 저장소**")
                    for repo in repos:
                        resources.append(f"- [{repo['name']}]({repo['url']}) ⭐{repo['stars']}\n  언어: {repo['language']} | {repo['description']}")
        
        # Stack Overflow
        if use_apis.get("stackoverflow", False):
            if any(kw in question_lower for kw in ['오류', '에러', '해결', '방법', '어떻게', 'error', 'how']):
                print("🔍 Stack Overflow 검색 중...")
                questions = self.api_manager.search_stackoverflow(question, max_results=4)
                if questions:
                    resources.append("\n**💬 Stack Overflow**")
                    for q in questions:
                        answered = "✅" if q['answered'] else "❓"
                        resources.append(f"- {answered} [{q['title']}]({q['url']}) (추천 {q['score']})\n  태그: {q['tags']}")
        
        # YouTube
        if use_apis.get("youtube", False):
            print("\n" + "="*70)
            print("🎥 YouTube API 활성화됨 - 체크박스 ON → 무조건 검색!")
            print(f"   원본 질문: {question}")
            print(f"   처리된 쿼리: {youtube_query}")
            
            try:
                videos = self.api_manager.search_youtube_videos(youtube_query, max_results=4)
                print(f"   API 응답: {len(videos)}개 비디오 반환")
                
                if videos:
                    print(f"   ✅ {len(videos)}개 비디오 추가 예정")
                    resources.append("\n**🎥 YouTube 동영상**")
                    for i, video in enumerate(videos, 1):
                        print(f"      {i}. {video['title'][:50]}...")
                        resources.append(f"- [{video['title']}]({video['url']})\n  채널: {video['channel']} | {video['published']}")
                else:
                    print("   ⚠️ YouTube 검색 결과 없음")
                    
            except Exception as e:
                print(f"   ❌ YouTube API 오류: {e}")
            
            print("="*70 + "\n")
        
        return "\n".join(resources) if resources else "외부 자료를 찾지 못했습니다."
    
    def query(self, question: str, use_apis: Dict[str, bool] = None, 
              user_id: int = None, image_data: str = None) -> str:
        """질문 처리"""
        start_time = time.time()
        
        if use_apis is None:
            use_apis = {"wikipedia": False, "arxiv": False, "github": False,
                       "stackoverflow": False, "youtube": False}
        
        # 이미지 분석
        if image_data:
            return self._analyze_image(question, image_data, user_id)
        
        # 질문 임베딩 생성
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
                print("\n" + "="*80)
                print("🔍 벡터 검색 결과 - 유사한 과거 대화")
                print("="*80)
                for i, conv in enumerate(past_convs, 1):
                    similarity = conv.get('similarity', 0)
                    print(f"\n[{i}] 유사도: {similarity:.2%}")
                    print(f"   질문: {conv['question']}")
                    print(f"   답변: {conv['answer'][:150]}...")
                    print(f"   날짜: {conv.get('created_at', 'N/A')}")
                print("="*80 + "\n")
                
                history_text = "\n".join([
                    f"- Q: {conv['question']}\n  A: {conv['answer'][:200]}..."
                    for conv in past_convs
                ])
            else:
                print("\n⚠️ 벡터 검색 결과: 유사한 과거 대화 없음 (임계값: 0.7)\n")
        
        # 외부 API 검색
        external_resources = ""
        apis_used = []
        
        if any(use_apis.values()):
            external_resources = self._fetch_external_resources(question, use_apis)
            apis_used = [api for api, used in use_apis.items() if used]
        
        # 답변 생성
        try:
            # 🔍 디버깅: GPT에게 전달되는 프롬프트 출력
            print("\n" + "="*80)
            print("🤖 GPT에게 전달되는 최종 프롬프트")
            print("="*80)
            print("\n[과거 대화]")
            print(history_text or "관련 과거 대화 없음")
            print("\n" + "-"*80)
            print("\n[외부 참고 자료]")
            print(external_resources or "외부 자료 없음")
            print("\n" + "-"*80)
            print("\n[질문]")
            print(question)
            print("\n" + "="*80)
            print("🔄 GPT 응답 대기 중...")
            print("="*80 + "\n")
            
            answer = self.chain.invoke({
                "question": question,
                "history": history_text or "관련 과거 대화 없음",
                "external": external_resources
            })
            
            # 🔍 디버깅: GPT 응답 출력
            print("\n" + "="*80)
            print("✅ GPT 응답 완료")
            print("="*80)
            print(answer[:500] + "..." if len(answer) > 500 else answer)
            print("="*80 + "\n")
            
        except Exception as e:
            answer = f"❌ 오류 발생: {e}"
        
        response_time = time.time() - start_time
        
        # Supabase에 저장
        if user_id and self.db.enabled:
            self.db.save_conversation(
                user_id=user_id,
                question=question,
                answer=answer,
                apis_used=apis_used,
                response_time=response_time,
                embedding=question_embedding
            )
        
        return answer
    
    def _analyze_image(self, question: str, image_data: str, user_id: int = None) -> str:
        """이미지 분석"""
        try:
            # Base64 이미지를 data URL로 변환
            if not image_data.startswith("data:image"):
                image_data = f"data:image/jpeg;base64,{image_data}"
            
            # 🔍 디버깅: 이미지 분석 프롬프트 출력
            print("\n" + "="*80)
            print("🖼️ 이미지 분석 - GPT Vision에게 전달되는 프롬프트")
            print("="*80)
            print(f"\n[질문]: {question or '이 이미지에 대해 설명해주세요.'}")
            print(f"\n[이미지]: {image_data[:100]}... (base64 데이터)")
            print("\n" + "="*80)
            print("🔄 GPT Vision 응답 대기 중...")
            print("="*80 + "\n")
            
            answer = self.image_chain.invoke({
                "question": question or "이 이미지에 대해 설명해주세요.",
                "image_url": image_data
            })
            
            # 🔍 디버깅: GPT Vision 응답 출력
            print("\n" + "="*80)
            print("✅ GPT Vision 응답 완료")
            print("="*80)
            print(answer[:500] + "..." if len(answer) > 500 else answer)
            print("="*80 + "\n")
            
            # Supabase에 저장
            if user_id and self.db.enabled:
                self.db.save_conversation(
                    user_id=user_id,
                    question=f"[이미지] {question}",
                    answer=answer,
                    apis_used=["vision"],
                    response_time=0
                )
            
            return answer
        except Exception as e:
            return f"❌ 이미지 분석 실패: {e}"
    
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
            # 대화 요약
            conv_summary = "\n\n".join([
                f"Q: {conv['question']}\nA: {conv['answer'][:300]}..."
                for conv in recent_conversations[:5]
            ])
            
            prompt = f"""다음 대화를 바탕으로 '{topic}'에 대한 학습 노트를 작성하세요.

대화 내용:
{conv_summary}

학습 노트 형식:
## 주제: {topic}

### 핵심 개념
- 

### 주요 내용
- 

### 실습 예제
```

```

### 추가 학습 자료
- 
"""
            
            # 🔍 디버깅: 학습 노트 생성 프롬프트 출력
            print("\n" + "="*80)
            print("📓 학습 노트 생성 - GPT에게 전달되는 프롬프트")
            print("="*80)
            print(f"\n[주제]: {topic}")
            print(f"\n[참고 대화 수]: {len(recent_conversations[:5])}개")
            print(f"\n[프롬프트]:")
            print(prompt[:800] + "..." if len(prompt) > 800 else prompt)
            print("\n" + "="*80)
            print("🔄 GPT 응답 대기 중...")
            print("="*80 + "\n")
            
            llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
            note = llm.invoke(prompt).content
            
            # 🔍 디버깅: 생성된 노트 출력
            print("\n" + "="*80)
            print("✅ 학습 노트 생성 완료")
            print("="*80)
            print(note[:500] + "..." if len(note) > 500 else note)
            print("="*80 + "\n")
            
            # Supabase에 저장
            questions = [conv['question'] for conv in recent_conversations[:5]]
            self.db.save_learning_note(user_id, topic, note, questions)
            
            return note
        except Exception as e:
            return f"❌ 학습 노트 생성 실패: {e}"


# ============================================================================
# Gradio Interface
# ============================================================================

def create_gradio_interface(chatbot: EnhancedChatbot):
    """Gradio UI"""
    
    current_user_id = [None]
    current_user_email = [""]
    
    with gr.Blocks(title="🎓 Enhanced Educational Chatbot") as demo:
        gr.Markdown("# 🎓 Enhanced Educational Chatbot with Supabase")
        gr.Markdown("✨ 벡터 검색 + 과거 대화 + 이미지 분석 + 학습 노트")
        
        # === 로그인 ===
        with gr.Tab("🔐 Login"):
            gr.Markdown("## 로그인")
            
            with gr.Row():
                with gr.Column():
                    email_input = gr.Textbox(label="Email", placeholder="your@email.com")
                    name_input = gr.Textbox(label="Name (optional)", placeholder="홍길동")
                    login_btn = gr.Button("Login / Sign Up", variant="primary")
                    login_status = gr.Markdown("")
        
        # === 대화 ===
        with gr.Tab("💬 Chat"):
            with gr.Row():
                with gr.Column(scale=3):
                    gr.Markdown("### 💬 Chatbot")
                    chatbot_ui = gr.Chatbot(height=400, label="대화")
                    
                    with gr.Row():
                        msg = gr.Textbox(label="질문", placeholder="질문을 입력하세요...", scale=8)
                        send_btn = gr.Button("전송 📤", scale=1, variant="primary")
                    
                    # 이미지 업로드
                    with gr.Row():
                        image_input = gr.Image(label="이미지 분석 (선택)", type="filepath")
                    
                    # API 선택
                    gr.Markdown("### 🌐 External APIs")
                    with gr.Row():
                        use_wiki = gr.Checkbox(label="📖 Wikipedia", value=True)
                        use_arxiv = gr.Checkbox(label="📄 arXiv", value=True)
                        use_github = gr.Checkbox(label="💻 GitHub", value=True)
                    with gr.Row():
                        use_so = gr.Checkbox(label="💬 Stack Overflow", value=True)
                        use_yt = gr.Checkbox(label="🎥 YouTube", value=True)
                    
                    # 추천 질문
                    gr.Markdown("### 💡 Suggestions")
                    with gr.Row():
                        btn1 = gr.Button("Ask a question...", interactive=False)
                        btn2 = gr.Button("", visible=False)
                    with gr.Row():
                        btn3 = gr.Button("", visible=False)
                        btn4 = gr.Button("", visible=False)
                    
                    clear_btn = gr.Button("🗑️ Clear Chat")
                
                with gr.Column(scale=1):
                    gr.Markdown("### 👤 User Info")
                    user_info_display = gr.Markdown("_Please login first_")
                    
                    gr.Markdown("### 📊 My Statistics")
                    user_stats_display = gr.Markdown("")
                    
                    refresh_stats_btn = gr.Button("🔄 Refresh Stats")
        
        # === 학습 노트 ===
        with gr.Tab("📓 Learning Notes"):
            gr.Markdown("## 📓 학습 노트")
            
            with gr.Row():
                with gr.Column(scale=2):
                    # 노트 생성
                    gr.Markdown("### ✍️ 새 노트 생성")
                    with gr.Row():
                        topic_input = gr.Textbox(label="주제", placeholder="예: Python 기초")
                        generate_note_btn = gr.Button("🎯 노트 생성", variant="primary")
                    
                    note_output = gr.Markdown("")
                    
                    # 저장된 노트 목록
                    gr.Markdown("### 📚 저장된 노트")
                    
                    with gr.Row():
                        search_note_input = gr.Textbox(
                            label="노트 검색", 
                            placeholder="주제로 검색...",
                            scale=3
                        )
                        search_note_btn = gr.Button("🔍 검색", scale=1)
                        refresh_notes_btn = gr.Button("🔄 전체 보기", scale=1)
                    
                    notes_list = gr.Dataframe(
                        headers=["ID", "주제", "생성일"],
                        datatype=["number", "str", "str"],
                        interactive=False,
                        wrap=True
                    )
                    
                with gr.Column(scale=1):
                    # 노트 상세 보기
                    gr.Markdown("### 👁️ 노트 상세")
                    note_id_input = gr.Number(
                        label="노트 ID", 
                        placeholder="왼쪽 목록에서 ID 확인",
                        precision=0
                    )
                    view_note_btn = gr.Button("📖 노트 보기", variant="secondary")
                    
                    note_detail_output = gr.Markdown(
                        value="_노트를 선택하세요_",
                        label="노트 내용"
                    )
                    
                    # 관련 질문
                    gr.Markdown("### 🔗 관련 질문")
                    related_questions_output = gr.Markdown(
                        value="_노트를 선택하면 관련 질문이 표시됩니다_"
                    )
        
        # === 통계 ===
        with gr.Tab("📊 Statistics"):
            with gr.Row():
                with gr.Column(scale=2):
                    gr.Markdown("## 📊 System Statistics")
                    
                    system_stats_display = gr.Markdown("")
                    
                    gr.Markdown("### 🔥 Popular Questions")
                    popular_questions_display = gr.Dataframe(
                        headers=["ID", "Question", "Count", "Last Asked"],
                        datatype=["number", "str", "number", "str"],
                        interactive=False,
                        wrap=True
                    )
                    
                    refresh_system_btn = gr.Button("🔄 Refresh", variant="primary")
                
                with gr.Column(scale=1):
                    gr.Markdown("### 🔍 질문 상세 보기")
                    
                    question_id_input = gr.Number(
                        label="질문 ID",
                        placeholder="왼쪽 목록에서 ID 확인",
                        precision=0
                    )
                    view_question_btn = gr.Button("📖 답변 보기", variant="secondary")
                    
                    question_detail_output = gr.Markdown(
                        value="_질문을 선택하세요_"
                    )
                    
                    gr.Markdown("### 📈 질문 통계")
                    question_stats_output = gr.Markdown(
                        value="_질문을 선택하면 통계가 표시됩니다_"
                    )
        
        # === 이벤트 핸들러 ===
        
        def login(email, name):
            if not email or not email.strip():
                return "❌ Please enter email"
            
            if not chatbot.db.enabled:
                return f"⚠️ Supabase not available\n\n✅ You can still use basic features!"
            
            user_id = chatbot.db.create_or_get_user(email, name)
            if user_id:
                current_user_id[0] = user_id
                current_user_email[0] = email
                return f"✅ Welcome! Logged in as {email}"
            
            return "❌ Login failed"
        
        def get_user_info():
            if not current_user_id[0]:
                return "_Please login first_"
            return f"**Email**: {current_user_email[0]}\n**User ID**: {current_user_id[0]}"
        
        def get_user_stats():
            if not current_user_id[0] or not chatbot.db.enabled:
                return "_No statistics available_"
            
            stats = chatbot.db.get_user_stats(current_user_id[0])
            if not stats:
                return "_No data yet_"
            
            result = f"""
**Total Conversations**: {stats.get('total', 0)}  
**Avg Response Time**: {stats.get('avg_time', 0)}s  
**Last Conversation**: {stats.get('last_conv', 'N/A')}

**Top APIs**:
"""
            for api in stats.get('top_apis', []):
                result += f"\n- {api['api_name']}: {api['usage_count']} times"
            
            return result
        
        def respond(text, hist, wiki, arxiv, github, so, yt, image):
            if not text.strip() and not image:
                return hist, gr.Button(value="Ask a question...", interactive=False), gr.Button(visible=False), gr.Button(visible=False), gr.Button(visible=False)
            
            use_apis = {
                "wikipedia": wiki,
                "arxiv": arxiv,
                "github": github,
                "stackoverflow": so,
                "youtube": yt
            }
            
            # 이미지 처리
            image_data = None
            if image:
                try:
                    with open(image, "rb") as f:
                        image_data = base64.b64encode(f.read()).decode()
                except:
                    pass
            
            # 답변 생성
            answer = chatbot.query(text or "이미지를 분석해주세요", use_apis=use_apis, 
                                  user_id=current_user_id[0], image_data=image_data)
            
            # 히스토리 업데이트
            if USE_MESSAGES_FORMAT:
                hist.append({"role": "user", "content": text or "[이미지 업로드]"})
                hist.append({"role": "assistant", "content": answer})
            else:
                hist.append((text or "[이미지 업로드]", answer))
            
            # 추천 질문
            suggestions = chatbot.generate_suggestions(text or "이미지 질문", answer)
            
            return (
                hist,
                gr.Button(value=suggestions[0], visible=True, interactive=True, variant="primary"),
                gr.Button(value=suggestions[1], visible=True, interactive=True, variant="primary"),
                gr.Button(value=suggestions[2], visible=True, interactive=True, variant="primary"),
                gr.Button(value=suggestions[3], visible=True, interactive=True, variant="primary")
            )
        
        def generate_note(topic):
            if not current_user_id[0] or not chatbot.db.enabled:
                return "⚠️ Please login first"
            
            # 최근 대화 가져오기
            recent = chatbot.db.get_recent_conversations(current_user_id[0], limit=10)
            
            if not recent:
                return "⚠️ No conversations found"
            
            note = chatbot.generate_learning_note(current_user_id[0], topic, recent)
            return note
        
        def get_notes():
            """전체 노트 조회"""
            if not current_user_id[0] or not chatbot.db.enabled:
                return []
            
            notes = chatbot.db.get_learning_notes(current_user_id[0])
            return [[note['id'], note['topic'], note['created_at'][:10]] for note in notes]
        
        def search_notes(keyword):
            """노트 검색"""
            if not current_user_id[0] or not chatbot.db.enabled:
                return []
            
            if not keyword or not keyword.strip():
                return get_notes()  # 빈 검색어면 전체 조회
            
            notes = chatbot.db.search_learning_notes(current_user_id[0], keyword)
            return [[note['id'], note['topic'], note['created_at'][:10]] for note in notes]
        
        def view_note(note_id):
            """노트 상세 보기"""
            if not note_id or not chatbot.db.enabled:
                return "_노트 ID를 입력하세요_", "_노트를 선택하세요_"
            
            note = chatbot.db.get_learning_note_by_id(int(note_id))
            
            if not note:
                return "❌ 노트를 찾을 수 없습니다", ""
            
            # 노트 내용
            content = f"""# {note['topic']}

**생성일**: {note['created_at'][:10]}

---

{note['content']}
"""
            
            # 관련 질문
            related = ""
            if note.get('related_questions'):
                questions = note['related_questions']
                if isinstance(questions, list):
                    related = "**이 노트와 관련된 질문들:**\n\n"
                    for i, q in enumerate(questions, 1):
                        related += f"{i}. {q}\n"
            
            return content, related if related else "_관련 질문이 없습니다_"
        
        def get_system_stats():
            if not chatbot.db.enabled:
                return "_Supabase not available_"
            
            stats = chatbot.db.get_system_stats()
            return f"""
**Total Users**: {stats.get('total_users', 0)}  
**Total Questions**: {stats.get('total_questions', 0)}  
**Today's Questions**: {stats.get('today_questions', 0)}  
**Today's Users**: {stats.get('today_users', 0)}  
**Avg Response Time**: {stats.get('avg_time', 0)}s
"""
        
        def get_popular_questions():
            """인기 질문 조회"""
            if not chatbot.db.enabled:
                return []
            
            questions = chatbot.db.get_popular_questions(10)
            return [[q['id'], q['question_text'][:100], q['count'], str(q['last_asked'])] for q in questions]
        
        def view_question_answers(question_id):
            """질문에 대한 답변들 조회"""
            if not question_id or not chatbot.db.enabled:
                return "_질문 ID를 입력하세요_", ""
            
            # 질문 통계 조회
            try:
                stat_result = chatbot.db.client.table('question_stats')\
                    .select('*')\
                    .eq('id', int(question_id))\
                    .single()\
                    .execute()
                
                if not stat_result.data:
                    return "❌ 질문을 찾을 수 없습니다", ""
                
                stat = stat_result.data
                question_text = stat['question_text']
                
                # 해당 질문의 답변들 조회
                answers = chatbot.db.get_question_answers(question_text, limit=5)
                
                if not answers:
                    return f"**질문**: {question_text}\n\n❌ 답변을 찾을 수 없습니다", ""
                
                # 가장 최근 답변 표시
                latest = answers[0]
                content = f"""**질문**: {question_text}

**최근 답변** ({latest['created_at'][:10]}):

{latest['answer']}

---

**답변 총 개수**: {len(answers)}개
"""
                
                # 통계 정보
                stats = f"""**통계 정보**

- **질문 횟수**: {stat['count']}회
- **평균 응답 시간**: {stat.get('avg_response_time', 0):.2f}초
- **마지막 질문**: {stat['last_asked'][:10]}

**다른 답변들**:
"""
                for i, ans in enumerate(answers[1:], 2):
                    stats += f"\n{i}. {ans['created_at'][:10]} - {ans['answer'][:100]}..."
                
                return content, stats
                
            except Exception as e:
                return f"❌ 오류 발생: {e}", ""
        
        def handle_suggestion(btn_value, hist, wiki, arxiv, github, so, yt, image):
            return respond(btn_value, hist, wiki, arxiv, github, so, yt, image)
        
        # 이벤트 연결
        outputs = [chatbot_ui, btn1, btn2, btn3, btn4]
        api_inputs = [msg, chatbot_ui, use_wiki, use_arxiv, use_github, use_so, use_yt, image_input]
        
        login_btn.click(login, [email_input, name_input], [login_status]).then(
            get_user_info, outputs=[user_info_display]
        ).then(
            get_user_stats, outputs=[user_stats_display]
        )
        
        send_btn.click(respond, api_inputs, outputs).then(lambda: "", None, msg)
        msg.submit(respond, api_inputs, outputs).then(lambda: "", None, msg)
        
        btn1.click(handle_suggestion, [btn1, chatbot_ui, use_wiki, use_arxiv, use_github, use_so, use_yt, image_input], outputs)
        btn2.click(handle_suggestion, [btn2, chatbot_ui, use_wiki, use_arxiv, use_github, use_so, use_yt, image_input], outputs)
        btn3.click(handle_suggestion, [btn3, chatbot_ui, use_wiki, use_arxiv, use_github, use_so, use_yt, image_input], outputs)
        btn4.click(handle_suggestion, [btn4, chatbot_ui, use_wiki, use_arxiv, use_github, use_so, use_yt, image_input], outputs)
        
        refresh_stats_btn.click(get_user_stats, outputs=[user_stats_display])
        
        generate_note_btn.click(generate_note, [topic_input], [note_output])
        refresh_notes_btn.click(get_notes, outputs=[notes_list])
        search_note_btn.click(search_notes, [search_note_input], [notes_list])
        view_note_btn.click(view_note, [note_id_input], [note_detail_output, related_questions_output])
        
        refresh_system_btn.click(get_system_stats, outputs=[system_stats_display]).then(
            get_popular_questions, outputs=[popular_questions_display]
        )
        view_question_btn.click(view_question_answers, [question_id_input], [question_detail_output, question_stats_output])
        
        clear_btn.click(lambda: [], outputs=[chatbot_ui])
    
    return demo


# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("🎓 Enhanced Educational Chatbot with Supabase Starting...")
    print("="*80)
    
    bot = EnhancedChatbot()
    
    print("\n" + "="*80)
    print("✅ Chatbot Ready!")
    print("="*80)
    print("\n🌐 Available Features:")
    print("  ✅ 5 External APIs (Wikipedia, arXiv, GitHub, SO, YouTube)")
    print("  ✅ Vector Search (과거 대화 검색)")
    print(f"  {'✅' if bot.db.enabled else '❌'} Supabase Database")
    print("  ✅ Image Analysis (GPT-4 Vision)")
    print("  ✅ Learning Notes Auto-Generation")
    print("  ✅ YouTube Keyword Auto-Removal")
    print("\n🚀 Starting Gradio Interface...\n")
    
    demo = create_gradio_interface(bot)
    demo.launch(share=True, server_name="0.0.0.0", server_port=7860)