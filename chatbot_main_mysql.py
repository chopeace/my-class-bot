"""
Educational Chatbot with MySQL Integration and Statistics
통합 버전: 5개 API + MySQL + 로그인 + 통계 + YouTube 키워드 자동 제거
"""
import os
from typing import List, Dict, Optional
from pathlib import Path
from datetime import datetime, timedelta
import hashlib
import time
import re

# PDF & LangChain
import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Gradio & Utils
import gradio as gr
from dotenv import load_dotenv
from packaging import version
import requests

# MySQL
try:
    import mysql.connector
    from mysql.connector import Error
    MYSQL_AVAILABLE = True
except ImportError:
    MYSQL_AVAILABLE = False
    print("⚠️ MySQL 미설치. 로그인/통계 기능을 사용하려면 설치하세요:")
    print("   uv add mysql-connector-python")

load_dotenv()

GRADIO_VERSION = version.parse(gr.__version__)
USE_MESSAGES_FORMAT = GRADIO_VERSION >= version.parse("4.0.0")

print(f"🔍 Gradio 버전: {gr.__version__}")
print(f"📊 MySQL: {'✅ 사용 가능' if MYSQL_AVAILABLE else '❌ 미설치'}")


# ============================================================================
# Query Preprocessor (NEW)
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
            # 단어 경계를 고려한 제거 (부분 일치 방지)
            pattern = rf'\b{re.escape(keyword)}\b'
            before = enhanced_query
            enhanced_query = re.sub(pattern, '', enhanced_query, flags=re.IGNORECASE)
            
            if before != enhanced_query:
                print(f"   제거된 키워드: '{keyword}'")
        
        # 중복 공백 제거 및 정리
        enhanced_query = ' '.join(enhanced_query.split()).strip()
        
        print(f"   처리된 쿼리: '{enhanced_query}'")
        print("="*70 + "\n")
    
    # 확장된 키워드 매칭 (기존 로직)
    keyword_patterns = {
        r'\b(튜토리얼|강의|강좌|배우|학습)\b': ' tutorial guide learn',
        r'\b(설명|해석|이해)\b': ' explanation understanding',
        r'\b(예제|샘플|코드)\b': ' example code sample',
        r'\b(문제|오류|에러|버그)\b': ' problem error issue bug',
        r'\b(최신|신규|새로운)\b': ' latest new recent',
        r'\b(비교|차이|vs)\b': ' compare comparison versus',
        r'\b(방법|how|어떻게)\b': ' how-to method way',
        r'\b(리뷰|평가|후기)\b': ' review evaluation',
        r'\b(논문|연구|paper)\b': ' research paper study',
        r'\b(구현|implementation)\b': ' implementation code',
    }
    
    for pattern, expansion in keyword_patterns.items():
        if re.search(pattern, enhanced_query, re.IGNORECASE):
            enhanced_query += expansion
    
    return enhanced_query.strip()


# ============================================================================
# MySQL Database Manager
# ============================================================================

class MySQLManager:
    """MySQL 데이터베이스 관리자"""
    
    def __init__(self):
        self.connection = None
        self.enabled = MYSQL_AVAILABLE
        
        if not self.enabled:
            print("⚠️ MySQL 비활성화 - 로그인/통계 기능 없이 실행됩니다.")
            return
        
        self.host = os.getenv("MYSQL_HOST", "localhost")
        self.user = os.getenv("MYSQL_USER", "root")
        self.password = os.getenv("MYSQL_PASSWORD", "")
        self.database = os.getenv("MYSQL_DATABASE", "chatbot_db")
        
        self._connect()
        self._init_tables()
    
    def _connect(self):
        """MySQL 연결"""
        try:
            # 먼저 데이터베이스 없이 연결
            temp_conn = mysql.connector.connect(
                host=self.host,
                user=self.user,
                password=self.password
            )
            cursor = temp_conn.cursor()
            
            # 데이터베이스 생성
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS {self.database} CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
            cursor.close()
            temp_conn.close()
            
            # 실제 데이터베이스에 연결
            self.connection = mysql.connector.connect(
                host=self.host,
                user=self.user,
                password=self.password,
                database=self.database,
                charset='utf8mb4',
                collation='utf8mb4_unicode_ci'
            )
            print(f"✅ MySQL 연결 성공: {self.database}")
        except Error as e:
            print(f"❌ MySQL 연결 실패: {e}")
            self.connection = None
            self.enabled = False
    
    def _init_tables(self):
        """테이블 초기화"""
        if not self.connection:
            return
        
        try:
            cursor = self.connection.cursor()
            
            # 사용자 테이블
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    email VARCHAR(255) UNIQUE NOT NULL,
                    name VARCHAR(100),
                    google_id VARCHAR(255) UNIQUE,
                    profile_picture VARCHAR(500),
                    role ENUM('student', 'teacher', 'admin') DEFAULT 'student',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_login TIMESTAMP NULL,
                    total_questions INT DEFAULT 0,
                    INDEX idx_email (email)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """)
            
            # 대화 기록 테이블
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    user_id INT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    apis_used JSON,
                    response_time FLOAT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                    INDEX idx_user_id (user_id),
                    INDEX idx_created_at (created_at)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """)
            
            # 질문 통계 테이블
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS question_stats (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    question_hash VARCHAR(64) UNIQUE NOT NULL,
                    question_text TEXT NOT NULL,
                    count INT DEFAULT 1,
                    avg_response_time FLOAT,
                    last_asked TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                    INDEX idx_count (count)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """)
            
            # API 사용 통계
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS api_usage_stats (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    user_id INT NOT NULL,
                    api_name VARCHAR(50) NOT NULL,
                    usage_count INT DEFAULT 1,
                    last_used TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                    UNIQUE KEY unique_user_api (user_id, api_name)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """)
            
            self.connection.commit()
            print("✅ MySQL 테이블 초기화 완료")
        except Error as e:
            print(f"❌ 테이블 생성 실패: {e}")
    
    def create_or_get_user(self, email: str, name: str = None) -> Optional[int]:
        """사용자 생성 또는 조회"""
        if not self.connection:
            return None
        
        try:
            cursor = self.connection.cursor()
            
            # 사용자 조회
            cursor.execute("SELECT id FROM users WHERE email = %s", (email,))
            result = cursor.fetchone()
            
            if result:
                user_id = result[0]
                # 마지막 로그인 시간 업데이트
                cursor.execute("UPDATE users SET last_login = NOW() WHERE id = %s", (user_id,))
                self.connection.commit()
                return user_id
            
            # 새 사용자 생성
            if not name:
                name = email.split('@')[0]
            
            cursor.execute("""
                INSERT INTO users (email, name, last_login)
                VALUES (%s, %s, NOW())
            """, (email, name))
            
            self.connection.commit()
            return cursor.lastrowid
        except Error as e:
            print(f"❌ 사용자 생성/조회 실패: {e}")
            return None
    
    def save_conversation(self, user_id: int, question: str, answer: str,
                         apis_used: List[str] = None, response_time: float = 0):
        """대화 저장"""
        if not self.connection:
            return
        
        try:
            import json
            cursor = self.connection.cursor()
            
            # 대화 저장
            cursor.execute("""
                INSERT INTO conversations 
                (user_id, question, answer, apis_used, response_time)
                VALUES (%s, %s, %s, %s, %s)
            """, (user_id, question, answer, 
                  json.dumps(apis_used) if apis_used else None, response_time))
            
            # 사용자 질문 카운트 증가
            cursor.execute("""
                UPDATE users SET total_questions = total_questions + 1 
                WHERE id = %s
            """, (user_id,))
            
            # 질문 통계 업데이트
            question_hash = hashlib.sha256(question.encode()).hexdigest()
            cursor.execute("""
                INSERT INTO question_stats (question_hash, question_text, count, avg_response_time)
                VALUES (%s, %s, 1, %s)
                ON DUPLICATE KEY UPDATE 
                    count = count + 1,
                    avg_response_time = (avg_response_time * count + %s) / (count + 1)
            """, (question_hash, question, response_time, response_time))
            
            # API 사용 통계
            if apis_used:
                for api in apis_used:
                    cursor.execute("""
                        INSERT INTO api_usage_stats (user_id, api_name, usage_count)
                        VALUES (%s, %s, 1)
                        ON DUPLICATE KEY UPDATE usage_count = usage_count + 1
                    """, (user_id, api))
            
            self.connection.commit()
        except Error as e:
            print(f"❌ 대화 저장 실패: {e}")
    
    def get_user_stats(self, user_id: int) -> Dict:
        """사용자 통계"""
        if not self.connection:
            return {}
        
        try:
            cursor = self.connection.cursor(dictionary=True)
            
            # 기본 통계
            cursor.execute("""
                SELECT 
                    COUNT(*) as total_conversations,
                    AVG(response_time) as avg_response_time,
                    MAX(created_at) as last_conversation
                FROM conversations
                WHERE user_id = %s
            """, (user_id,))
            basic = cursor.fetchone()
            
            # 가장 많이 사용한 API
            cursor.execute("""
                SELECT api_name, usage_count
                FROM api_usage_stats
                WHERE user_id = %s
                ORDER BY usage_count DESC
                LIMIT 5
            """, (user_id,))
            top_apis = cursor.fetchall()
            
            return {
                "total": basic.get('total_conversations', 0),
                "avg_time": round(basic.get('avg_response_time', 0) or 0, 2),
                "last_conv": str(basic.get('last_conversation', 'N/A')),
                "top_apis": top_apis
            }
        except Error as e:
            print(f"❌ 통계 조회 실패: {e}")
            return {}
    
    def get_popular_questions(self, limit: int = 10) -> List[Dict]:
        """인기 질문"""
        if not self.connection:
            return []
        
        try:
            cursor = self.connection.cursor(dictionary=True)
            cursor.execute("""
                SELECT question_text, count, last_asked
                FROM question_stats
                ORDER BY count DESC
                LIMIT %s
            """, (limit,))
            return cursor.fetchall()
        except Error as e:
            print(f"❌ 인기 질문 조회 실패: {e}")
            return []
    
    def get_system_stats(self) -> Dict:
        """전체 시스템 통계"""
        if not self.connection:
            return {}
        
        try:
            cursor = self.connection.cursor(dictionary=True)
            
            # 전체 통계
            cursor.execute("""
                SELECT 
                    COUNT(DISTINCT id) as total_users,
                    SUM(total_questions) as total_questions
                FROM users
            """)
            overall = cursor.fetchone()
            
            # 오늘의 통계
            cursor.execute("""
                SELECT 
                    COUNT(*) as today_questions,
                    COUNT(DISTINCT user_id) as today_users,
                    AVG(response_time) as avg_response_time
                FROM conversations
                WHERE DATE(created_at) = CURDATE()
            """)
            today = cursor.fetchone()
            
            return {
                "total_users": overall.get('total_users', 0),
                "total_questions": overall.get('total_questions', 0),
                "today_questions": today.get('today_questions', 0),
                "today_users": today.get('today_users', 0),
                "avg_time": round(today.get('avg_response_time', 0) or 0, 2)
            }
        except Error as e:
            print(f"❌ 시스템 통계 조회 실패: {e}")
            return {}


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
            time.sleep(3)  # Rate limiting
            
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
        """YouTube 비디오 검색 - 개선된 버전 (최신 영상 우선)"""
        if not self.youtube_api_key:
            print("⚠️ YouTube API 키 없음")
            return []
        
        try:
            # 검색 파라미터 (필터 강화 + 최신 영상 우선)
            params = {
                "part": "snippet",
                "q": query,
                "type": "video",
                "maxResults": max_results * 3,  # 여유있게 검색 (검증 후 필터링)
                "key": self.youtube_api_key,
                "order": "date",  # 최신순 (삭제 가능성 낮음)
                "publishedAfter": "2023-01-01T00:00:00Z",  # 2023년 이후만
                "videoEmbeddable": "true",  # 임베딩 가능한 영상만
                "videoSyndicated": "true",   # 외부 사이트 재생 가능한 영상
                "safeSearch": "moderate",    # 안전 검색
                "relevanceLanguage": "ko",   # 한국어 우선
                "regionCode": "KR"           # 한국 지역 코드
            }
            
            print(f"   검색 파라미터: maxResults={params['maxResults']}, order={params['order']}")
            
            response = requests.get(
                f"{self.youtube_base}/search",
                params=params,
                timeout=10
            )
            
            print(f"   API 응답: {response.status_code}")
            
            if response.status_code == 200:
                data = response.json()
                total_results = len(data.get("items", []))
                print(f"   검색 결과: {total_results}개")
                
                videos = []
                
                for item in data.get("items", []):
                    snippet = item.get("snippet", {})
                    id_info = item.get("id", {})
                    
                    # video_id 추출 (객체 또는 문자열 처리)
                    video_id = None
                    
                    # Case 1: id가 객체인 경우 (일반적)
                    if isinstance(id_info, dict):
                        # kind 체크 - video만 허용
                        kind = id_info.get("kind", "")
                        if kind != "youtube#video":
                            print(f"   ⏭️ 비디오 아님 ({kind}): {snippet.get('title', '')[:40]}")
                            continue
                        
                        video_id = id_info.get("videoId", "")
                    
                    # Case 2: id가 문자열인 경우 (드물지만 가능)
                    elif isinstance(id_info, str):
                        video_id = id_info
                    
                    # video_id 유효성 검사
                    if not video_id or len(video_id) != 11:  # YouTube video ID는 항상 11자
                        print(f"   ⚠️ 유효하지 않은 video_id 길이: {video_id}")
                        continue
                    
                    # 반복 패턴 체크 (예: 8g8g8g8g8g8, 1a1a1a1a1a1)
                    # 유효한 video ID는 다양한 문자 조합이어야 함
                    unique_chars = len(set(video_id))
                    if unique_chars < 5:  # 5개 미만의 고유 문자 = 반복 패턴
                        print(f"   ⚠️ 반복 패턴 video_id 감지: {video_id} (고유 문자: {unique_chars}개)")
                        continue
                    
                    # Channel ID 형식 체크 (UC로 시작)
                    if video_id.startswith("UC"):
                        print(f"   ⚠️ Channel ID 형식 감지: {video_id}")
                        continue
                    
                    # liveBroadcastContent 체크 (라이브 방송 제외)
                    if snippet.get("liveBroadcastContent") == "live":
                        print(f"   ⏭️ 라이브 방송 제외: {snippet.get('title', '')[:40]}")
                        continue
                    
                    # 디버깅: video_id 출력
                    print(f"   ✅ Video ID: {video_id} - {snippet.get('title', '')[:40]}")
                    
                    videos.append({
                        "title": snippet.get("title", ""),
                        "description": snippet.get("description", "")[:200] + "...",
                        "url": f"https://www.youtube.com/watch?v={video_id}",
                        "channel": snippet.get("channelTitle", ""),
                        "published": snippet.get("publishedAt", "")[:10],
                        "thumbnail": snippet.get("thumbnails", {}).get("default", {}).get("url", ""),
                        "source": "YouTube"
                    })
                    
                    # 필요한 개수만큼만 수집
                    if len(videos) >= max_results * 2:
                        break
                
                print(f"   필터링 후: {len(videos)}개 (채널/플레이리스트/라이브 제외)")

                
                # 추가 검증: videos API로 실제 존재 여부 확인
                if videos and len(videos) > 0:
                    # 환경변수로 검증 활성화/비활성화 제어
                    verify_enabled = os.getenv("YOUTUBE_VERIFY", "true").lower() == "true"
                    
                    if verify_enabled:
                        videos = self._verify_youtube_videos(videos)
                    else:
                        print("⚠️ YouTube 검증 비활성화됨 (YOUTUBE_VERIFY=false)")
                
                # 최종 개수 제한
                return videos[:max_results]
            
            elif response.status_code == 403:
                error_data = response.json()
                error_msg = error_data.get("error", {}).get("message", "Unknown error")
                print(f"❌ YouTube API 오류 403: {error_msg}")
                
                if "quota" in error_msg.lower():
                    print("💡 할당량 초과! Google Cloud Console에서 확인하세요.")
                    print("   또는 .env에 YOUTUBE_VERIFY=false 추가하여 검증 비활성화")
            else:
                print(f"❌ 예상치 못한 응답: {response.status_code}")
                
        except Exception as e:
            print(f"❌ YouTube API 오류: {e}")
        
        return []
    
    def _verify_youtube_videos(self, videos: List[Dict]) -> List[Dict]:
        """YouTube 비디오 실제 존재 여부 확인 (디버깅 강화)"""
        if not self.youtube_api_key or not videos:
            print("⚠️ YouTube 검증 건너뜀: API 키 없음 또는 비디오 없음")
            return videos
        
        try:
            print(f"\n{'='*60}")
            print(f"🔍 YouTube 검증 시작: {len(videos)}개 비디오")
            
            # 비디오 ID 목록 추출
            video_ids = []
            for i, video in enumerate(videos, 1):
                url = video.get("url", "")
                title = video.get("title", "")[:50]
                if "watch?v=" in url:
                    video_id = url.split("watch?v=")[1].split("&")[0]
                    video_ids.append(video_id)
                    print(f"  {i}. {title}... (ID: {video_id})")
            
            if not video_ids:
                print("⚠️ 비디오 ID 추출 실패")
                print("="*60 + "\n")
                return videos
            
            print(f"\n📡 videos.list API 호출 중... (할당량: {len(video_ids)} units)")
            
            # videos.list API로 실제 존재 여부 확인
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
            
            print(f"📊 API 응답 코드: {response.status_code}")
            
            if response.status_code == 200:
                data = response.json()
                items_count = len(data.get("items", []))
                print(f"📦 응답 항목 수: {items_count}개 / {len(video_ids)}개")
                
                valid_video_ids = set()
                invalid_reasons = []
                
                for item in data.get("items", []):
                    video_id = item.get("id", "")
                    status = item.get("status", {})
                    
                    # 공개 상태 확인
                    privacy_status = status.get("privacyStatus", "")
                    embeddable = status.get("embeddable", False)
                    
                    # public 또는 unlisted이고 embeddable한 영상만
                    if privacy_status in ["public", "unlisted"] and embeddable:
                        valid_video_ids.add(video_id)
                        print(f"  ✅ {video_id}: {privacy_status}, embeddable=True")
                    else:
                        reason = f"{privacy_status}, embeddable={embeddable}"
                        invalid_reasons.append((video_id, reason))
                        print(f"  ❌ {video_id}: {reason}")
                
                # 응답에 없는 비디오 (삭제됨)
                missing_ids = set(video_ids) - set([item.get("id") for item in data.get("items", [])])
                if missing_ids:
                    print(f"\n⚠️ 응답에 없는 비디오 (삭제됨): {len(missing_ids)}개")
                    for vid in missing_ids:
                        print(f"  🗑️ {vid}: 삭제되었거나 존재하지 않음")
                
                # 유효한 영상만 필터링
                verified_videos = []
                for video in videos:
                    url = video.get("url", "")
                    if "watch?v=" in url:
                        video_id = url.split("watch?v=")[1].split("&")[0]
                        if video_id in valid_video_ids:
                            verified_videos.append(video)
                
                print(f"\n{'='*60}")
                print(f"✅ 최종 결과: {len(videos)}개 중 {len(verified_videos)}개 유효")
                
                if len(verified_videos) == 0:
                    print("⚠️ 유효한 비디오 없음!")
                    print("💡 해결책:")
                    print("   1. 검색어에 '2024' 또는 '한국어' 추가")
                    print("   2. 최신순 검색으로 변경 (order=date)")
                    print("   3. 다른 키워드로 검색")
                
                print("="*60 + "\n")
                return verified_videos
            
            elif response.status_code == 403:
                error_data = response.json()
                error_msg = error_data.get("error", {}).get("message", "Unknown error")
                print(f"\n❌ YouTube API 오류 403:")
                print(f"   {error_msg}")
                
                if "quota" in error_msg.lower():
                    print("\n💡 할당량 초과 해결책:")
                    print("   1. Google Cloud Console에서 할당량 확인")
                    print("   2. 내일까지 대기 (자정 PST 리셋)")
                    print("   3. 새 프로젝트 + 새 API 키 발급")
                    print("   4. 또는 .env에서 YOUTUBE_VERIFY=false 설정")
                else:
                    print("\n💡 권한 오류 해결책:")
                    print("   1. API 키 확인 (.env 파일)")
                    print("   2. YouTube Data API v3 활성화 확인")
                    print("   3. API 키 제한 설정 확인")
                
                print("="*60 + "\n")
            
            else:
                print(f"❌ 예상치 못한 응답: {response.status_code}")
                print(f"   응답 내용: {response.text[:200]}")
                print("="*60 + "\n")
            
        except Exception as e:
            import traceback
            print(f"\n⚠️ YouTube 검증 중 예외 발생:")
            print(f"   에러 타입: {type(e).__name__}")
            print(f"   에러 메시지: {e}")
            print("\n상세 트레이스백:")
            traceback.print_exc()
            print("="*60 + "\n")
        
        # 검증 실패 시 원본 반환
        print(f"⚠️ 검증 실패 - 원본 {len(videos)}개 비디오 반환")
        print("="*60 + "\n")
        return videos


# ============================================================================
# Multi-PDF Chatbot with MySQL Integration
# ============================================================================

class MultiPDFChatbot:
    """PDF 챗봇 - MySQL 통합"""
    
    def __init__(self, pdf_directory: str = "pdf"):
        self.pdf_directory = pdf_directory
        self.vectorstore = None
        self.chain = None
        self.suggestion_chain = None
        self.api_manager = ExternalAPIManager()
        self.db = MySQLManager()
        
        self._load_documents()
        self._setup_chain()
        self._setup_suggestion_chain()
    
    def _load_documents(self):
        """문서 로딩"""
        print("📚 문서 로딩 중...")
        pdf_files = sorted(Path(self.pdf_directory).glob("*.pdf"))
        
        if not pdf_files:
            print("⚠️ PDF 파일 없음 - 외부 API만 사용합니다.")
            embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
            self.vectorstore = FAISS.from_texts(["초기 문서"], embeddings)
            return
        
        print(f"📄 {len(pdf_files)}개 PDF 파일 발견")
        all_text = ""
        for pdf_file in pdf_files:
            doc = fitz.open(pdf_file)
            text = "".join([f"\n[{pdf_file.name} p{i+1}]\n{page.get_text()}" 
                          for i, page in enumerate(doc)])
            doc.close()
            all_text += f"\n\n{'='*80}\n{text}"
        
        print("✂️ 문서 분할 중...")
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = splitter.split_text(all_text)
        print(f"✅ {len(chunks)}개 청크 생성")
        
        print("🔍 벡터 인덱스 생성 중...")
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.vectorstore = FAISS.from_texts(chunks, embeddings)
        print("✅ 인덱싱 완료")
    
    def _setup_chain(self):
        """답변 체인"""
        prompt = ChatPromptTemplate.from_messages([
            ("system", """당신은 학습을 돕는 전문 교육 어시스턴트입니다. 

답변 규칙:
1. 검색이 AI 관련 일경우 PDF 문서의 내용을 기반으로 답변하되, 외부 자료로 보완하세요.
2. **[외부 참고 자료]에 링크가 제공되면 반드시 답변에 모두 포함하세요.**
3. 링크는 제공된 Markdown 형식 그대로 복사하여 답변에 포함하세요.
4. 특히 YouTube 동영상 링크가 있으면 반드시 "📺 YouTube 동영상" 섹션을 만들어 모든 링크를 표시하세요.
5. **중요**: [외부 참고 자료]에 제공된 자료만 사용하세요. 제공되지 않은 Wikipedia, YouTube 등의 외부 소스를 임의로 언급하지 마세요.
6. [외부 참고 자료]가 "외부 자료 없음"인 경우에만, PDF 문서 내용과 당신의 지식만으로 답변하세요."""),
            ("human", """[PDF 문서 내용]
{context}

[외부 참고 자료]
{external}

[질문]
{question}

답변 작성 시:
- [외부 참고 자료]에 YouTube 링크가 있으면 반드시 답변에 포함하세요.
- 링크는 제공된 형식 그대로 복사하세요.
- "📺 YouTube 동영상" 섹션을 만들어 모든 링크를 표시하세요.""")
        ])
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.chain = (
            {"context": lambda x: self._get_context(x["question"]),
             "external": lambda x: x.get("external", "외부 자료 없음"),
             "question": lambda x: x["question"]}
            | prompt | llm | StrOutputParser()
        )
    
    def _get_context(self, question: str) -> str:
        """PDF 문서에서 컨텍스트 검색"""
        try:
            docs = self.vectorstore.similarity_search(question, k=5)
            return "\n\n".join([d.page_content for d in docs])
        except:
            return "PDF 문서 없음"
    
    def _setup_suggestion_chain(self):
        """추천 질문 체인"""
        prompt = ChatPromptTemplate.from_messages([
            ("system", "후속 질문 4개 생성. 각 15자 이내. 줄바꿈으로 구분. 번호 없이."),
            ("human", "질문: {question}\n답변: {answer}\n\n후속 질문:")
        ])
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
        self.suggestion_chain = prompt | llm | StrOutputParser()
    
    def _fetch_external_resources(self, question: str, use_apis: Dict[str, bool]) -> str:
        """외부 API 호출 - YouTube 키워드 자동 제거 적용"""
        resources = []
        question_lower = question.lower()
        
        # YouTube 검색용 쿼리 (YouTube가 활성화되면 무조건 키워드 제거 적용)
        youtube_query = question
        if use_apis.get("youtube", False):
            # YouTube가 활성화되면 키워드 제거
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
                print("--> found papers:", len(papers))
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
        
        # YouTube (키워드 제거된 쿼리 사용)
        if use_apis.get("youtube", False):
            print("\n" + "="*70)
            print("🎥 YouTube API 활성화됨 - 체크박스 ON → 무조건 검색!")
            print(f"   원본 질문: {question}")
            print(f"   처리된 쿼리: {youtube_query}")
            
            # API 호출 (처리된 쿼리 사용)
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
                    print("   ⚠️ YouTube 검색 결과 없음 (검증 후 0개)")
                    print("   💡 이 경우 GPT에게 '외부 자료 없음'으로 전달됨")
                    
            except Exception as e:
                print(f"   ❌ YouTube API 오류: {e}")
                import traceback
                traceback.print_exc()
            
            print("="*70 + "\n")
        else:
            print("⚠️ YouTube API 체크박스 꺼짐")
        
        return "\n".join(resources) if resources else "외부 자료를 찾지 못했습니다."

    
    def query(self, question: str, use_apis: Dict[str, bool] = None, user_id: int = None) -> str:
        """질문 처리 및 DB 저장"""
        start_time = time.time()
        
        if use_apis is None:
            use_apis = {"wikipedia": False, "arxiv": False, "github": False,
                       "stackoverflow": False, "youtube": False}
        
        # 디버깅: 체크박스 상태 출력
        print("\n" + "="*70)
        print("📋 API 체크박스 상태:")
        for api_name, enabled in use_apis.items():
            status = "✅ ON" if enabled else "❌ OFF"
            print(f"   {api_name:15s}: {status}")
        print("="*70)
        
        # 외부 API 검색
        external_resources = ""
        apis_used = []
        
        if any(use_apis.values()):
            print("\n" + "="*70)
            print("🌐 외부 API 검색 시작...")
            print(f"   활성화된 API: {[api for api, enabled in use_apis.items() if enabled]}")
            external_resources = self._fetch_external_resources(question, use_apis)
            apis_used = [api for api, used in use_apis.items() if used]
            print("✅ 외부 자료 수집 완료")
            print("="*70 + "\n")
        else:
            print("\n⚠️ 모든 API 체크박스가 꺼져있습니다!")
            print("   외부 API 검색을 건너뜁니다.")
            print("="*70 + "\n")

        
        # 답변 생성
        print("\n" + "="*70)
        print("🤖 GPT에게 전달하는 외부 자료:")
        print("="*70)
        if external_resources and external_resources.strip() and external_resources != "외부 자료를 찾지 못했습니다.":
            print(external_resources)
        else:
            print("(없음)")
        print("="*70 + "\n")
        
        try:
            answer = self.chain.invoke({
                "question": question,
                "external": external_resources
            })
        except Exception as e:
            answer = f"❌ 오류 발생: {e}"
        
        response_time = time.time() - start_time
        
        # MySQL에 저장
        if user_id and self.db.enabled:
            self.db.save_conversation(
                user_id=user_id,
                question=question,
                answer=answer,
                apis_used=apis_used,
                response_time=response_time
            )
        
        return answer
    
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
    
    def save_index(self, path: str = "faiss_index"):
        """FAISS 인덱스 저장"""
        if self.vectorstore:
            self.vectorstore.save_local(path)
    
    @classmethod
    def load_from_index(cls, pdf_dir: str = "pdf", index: str = "faiss_index"):
        """저장된 인덱스에서 로드"""
        instance = cls.__new__(cls)
        instance.pdf_directory = pdf_dir
        instance.api_manager = ExternalAPIManager()
        instance.db = MySQLManager()
        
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


# ============================================================================
# Gradio Interface with Login & Statistics
# ============================================================================

def create_gradio_interface(chatbot: MultiPDFChatbot):
    """Gradio UI - 로그인 + 대화 + 통계"""
    
    # 전역 변수
    current_user_id = [None]  # 리스트로 감싸서 mutable하게
    current_user_email = [""]
    
    with gr.Blocks(title="📚 Educational Chatbot") as demo:
        gr.Markdown("# 📚 Educational Chatbot with MySQL & Statistics")
        
        # === 탭 1: 로그인 ===
        with gr.Tab("🔐 Login"):
            gr.Markdown("""
            ## 로그인하여 대화 기록 저장하기
            
            이메일만 입력하면 자동 회원가입/로그인됩니다.
            """)
            
            with gr.Row():
                with gr.Column():
                    email_input = gr.Textbox(label="Email", placeholder="your@email.com")
                    name_input = gr.Textbox(label="Name (optional)", placeholder="홍길동")
                    login_btn = gr.Button("Login / Sign Up", variant="primary")
                    login_status = gr.Markdown("")
        
        # === 탭 2: 대화 ===
        with gr.Tab("💬 Chat") as chat_tab:
            with gr.Row():
                with gr.Column(scale=3):
                    gr.Markdown("### 💬 Chatbot")
                    chatbot_ui = gr.Chatbot(height=400, label="대화")
                    
                    with gr.Row():
                        msg = gr.Textbox(label="질문", placeholder="질문을 입력하세요...", scale=8)
                        send_btn = gr.Button("전송 📤", scale=1, variant="primary")
                    
                    # API 선택
                    gr.Markdown("### 🌐 External APIs")
                    with gr.Row():
                        use_wiki = gr.Checkbox(label="📖 Wikipedia", value=True)
                        use_arxiv = gr.Checkbox(label="📄 arXiv", value=True)
                        use_github = gr.Checkbox(label="💻 GitHub", value=True)
                    with gr.Row():
                        use_so = gr.Checkbox(label="💬 Stack Overflow", value=True)
                        use_yt = gr.Checkbox(label="🎥 YouTube", value=False)
                    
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
        
        # === 탭 3: 통계 ===
        with gr.Tab("📊 Statistics") as stats_tab:
            gr.Markdown("## 📊 System Statistics")
            
            system_stats_display = gr.Markdown("")
            
            gr.Markdown("### 🔥 Popular Questions (Top 10)")
            popular_questions_display = gr.Dataframe(
                headers=["Question", "Count", "Last Asked"],
                datatype=["str", "number", "str"]
            )
            
            refresh_system_btn = gr.Button("🔄 Refresh", variant="primary")
        
        # === 이벤트 핸들러 ===
        
        def login(email, name):
            """로그인 처리"""
            # 이메일 검증
            if not email or not email.strip():
                return "❌ Please enter email"
            
            # MySQL 비활성화 시 경고하지만 계속 진행
            if not chatbot.db.enabled:
                return f"⚠️ MySQL not available - chatbot will work without login/statistics features.\n\n✅ You can still use all API and search features!"
            
            # MySQL 사용 가능한 경우 로그인 처리
            user_id = chatbot.db.create_or_get_user(email, name)
            if user_id:
                current_user_id[0] = user_id
                current_user_email[0] = email
                return f"✅ Welcome! Logged in as {email}"
            
            return "❌ Login failed - please check MySQL connection"
        
        def get_user_info():
            """사용자 정보 표시"""
            if not current_user_id[0]:
                return "_Please login first_"
            return f"**Email**: {current_user_email[0]}\n**User ID**: {current_user_id[0]}"
        
        def get_user_stats():
            """사용자 통계"""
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
        
        def respond(text, hist, wiki, arxiv, github, so, yt):
            """질문 응답"""
            if not text.strip():
                return hist, gr.Button(value="Ask a question...", interactive=False), gr.Button(visible=False), gr.Button(visible=False), gr.Button(visible=False)
            
            use_apis = {
                "wikipedia": wiki,
                "arxiv": arxiv,
                "github": github,
                "stackoverflow": so,
                "youtube": yt
            }
            
            # 답변 생성
            answer = chatbot.query(text, use_apis=use_apis, user_id=current_user_id[0])
            
            # 히스토리 업데이트
            if USE_MESSAGES_FORMAT:
                hist.append({"role": "user", "content": text})
                hist.append({"role": "assistant", "content": answer})
            else:
                hist.append((text, answer))
            
            # 추천 질문
            suggestions = chatbot.generate_suggestions(text, answer)
            
            return (
                hist,
                gr.Button(value=suggestions[0], visible=True, interactive=True, variant="primary"),
                gr.Button(value=suggestions[1], visible=True, interactive=True, variant="primary"),
                gr.Button(value=suggestions[2], visible=True, interactive=True, variant="primary"),
                gr.Button(value=suggestions[3], visible=True, interactive=True, variant="primary")
            )
        
        def get_system_stats():
            """시스템 통계"""
            if not chatbot.db.enabled:
                return "_MySQL not available_"
            
            stats = chatbot.db.get_system_stats()
            return f"""
**Total Users**: {stats.get('total_users', 0)}  
**Total Questions**: {stats.get('total_questions', 0)}  
**Today's Questions**: {stats.get('today_questions', 0)}  
**Today's Users**: {stats.get('today_users', 0)}  
**Avg Response Time**: {stats.get('avg_time', 0)}s
"""
        
        def get_popular_questions():
            """인기 질문"""
            if not chatbot.db.enabled:
                return []
            
            questions = chatbot.db.get_popular_questions(10)
            return [[q['question_text'][:100], q['count'], str(q['last_asked'])] for q in questions]
        
        def handle_suggestion(btn_value, hist, wiki, arxiv, github, so, yt):
            return respond(btn_value, hist, wiki, arxiv, github, so, yt)
        
        # 이벤트 연결
        outputs = [chatbot_ui, btn1, btn2, btn3, btn4]
        api_inputs = [msg, chatbot_ui, use_wiki, use_arxiv, use_github, use_so, use_yt]
        
        login_btn.click(login, [email_input, name_input], [login_status]).then(
            get_user_info, outputs=[user_info_display]
        ).then(
            get_user_stats, outputs=[user_stats_display]
        )
        
        send_btn.click(respond, api_inputs, outputs).then(lambda: "", None, msg)
        msg.submit(respond, api_inputs, outputs).then(lambda: "", None, msg)
        
        btn1.click(handle_suggestion, [btn1, chatbot_ui, use_wiki, use_arxiv, use_github, use_so, use_yt], outputs)
        btn2.click(handle_suggestion, [btn2, chatbot_ui, use_wiki, use_arxiv, use_github, use_so, use_yt], outputs)
        btn3.click(handle_suggestion, [btn3, chatbot_ui, use_wiki, use_arxiv, use_github, use_so, use_yt], outputs)
        btn4.click(handle_suggestion, [btn4, chatbot_ui, use_wiki, use_arxiv, use_github, use_so, use_yt], outputs)
        
        refresh_stats_btn.click(get_user_stats, outputs=[user_stats_display])
        refresh_system_btn.click(get_system_stats, outputs=[system_stats_display]).then(
            get_popular_questions, outputs=[popular_questions_display]
        )
        
        clear_btn.click(lambda: [], outputs=[chatbot_ui])
    
    return demo


# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("📚 Educational Chatbot Starting...")
    print("="*80)
    
    # FAISS 인덱스 로드 또는 생성
    if os.path.exists("faiss_index"):
        try:
            bot = MultiPDFChatbot.load_from_index()
            print("✅ FAISS 인덱스 로드 완료")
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
    print("✅ Chatbot Ready!")
    print("="*80)
    print("\n🌐 Available Features:")
    print("  ✅ 5 External APIs (Wikipedia, arXiv, GitHub, SO, YouTube)")
    print("  ✅ FAISS Vector Search")
    print(f"  {'✅' if bot.db.enabled else '❌'} MySQL Database (Login & Statistics)")
    print("  ✅ YouTube Keyword Auto-Removal (NEW)")
    print("\n🚀 Starting Gradio Interface...\n")
    
    demo = create_gradio_interface(bot)
    demo.launch(share=True, server_name="0.0.0.0", server_port=7860)