#!/bin/bash

# 🚀 my-class-bot 빠른 설치 스크립트 (UV 사용)

set -e  # 에러 발생시 중단

echo "========================================"
echo "📚 my-class-bot 설치 시작!"
echo "========================================"
echo ""

# 색상 정의
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# 1. UV 설치 확인
echo "1️⃣  UV 설치 확인 중..."
if ! command -v uv &> /dev/null; then
    echo -e "${YELLOW}UV가 설치되어 있지 않습니다. 설치를 시작합니다...${NC}"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    
    # PATH 추가
    export PATH="$HOME/.cargo/bin:$PATH"
    
    echo -e "${GREEN}✅ UV 설치 완료!${NC}"
else
    echo -e "${GREEN}✅ UV가 이미 설치되어 있습니다.${NC}"
fi

echo ""

# 2. Python 버전 고정
echo "2️⃣  Python 버전 설정 중..."
echo "3.11" > .python-version
echo -e "${GREEN}✅ Python 3.11로 설정 완료!${NC}"

echo ""

# 3. 패키지 설치
echo "3️⃣  패키지 설치 중..."
echo -e "${YELLOW}이 작업은 최초 1회만 시간이 걸립니다...${NC}"
uv sync
echo -e "${GREEN}✅ 패키지 설치 완료!${NC}"

echo ""

# 4. PDF 폴더 생성
echo "4️⃣  PDF 폴더 생성 중..."
mkdir -p pdf
echo -e "${GREEN}✅ pdf/ 폴더 생성 완료!${NC}"

echo ""

# 5. .env 파일 확인
echo "5️⃣  환경변수 파일 확인 중..."
if [ ! -f .env ]; then
    echo -e "${YELLOW}.env 파일이 없습니다. 템플릿을 생성합니다...${NC}"
    cat > .env << 'EOF'
# OpenAI (필수)
OPENAI_API_KEY=sk-proj-xxxxxxxxxxxxx

# MySQL (필수)
MYSQL_HOST=localhost
MYSQL_USER=root
MYSQL_PASSWORD=
MYSQL_DATABASE=chatbot_db

# Google OAuth (선택)
GOOGLE_CLIENT_ID=
GOOGLE_CLIENT_SECRET=
GOOGLE_REDIRECT_URI=http://localhost:7860

# 외부 API (선택)
GITHUB_TOKEN=
YOUTUBE_API_KEY=
EOF
    echo -e "${YELLOW}⚠️  .env 파일을 편집해서 API 키를 입력하세요!${NC}"
    echo -e "${YELLOW}   nano .env${NC}"
else
    echo -e "${GREEN}✅ .env 파일이 이미 있습니다.${NC}"
fi

echo ""

# 6. MySQL 확인
echo "6️⃣  MySQL 상태 확인 중..."
if command -v mysql &> /dev/null; then
    echo -e "${GREEN}✅ MySQL이 설치되어 있습니다.${NC}"
    
    # MySQL 서비스 확인
    if [[ "$OSTYPE" == "darwin"* ]]; then
        # Mac
        if brew services list | grep -q "mysql.*started"; then
            echo -e "${GREEN}✅ MySQL 서비스가 실행 중입니다.${NC}"
        else
            echo -e "${YELLOW}⚠️  MySQL 서비스가 실행 중이 아닙니다.${NC}"
            echo -e "${YELLOW}   brew services start mysql${NC}"
        fi
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        # Linux
        if systemctl is-active --quiet mysql; then
            echo -e "${GREEN}✅ MySQL 서비스가 실행 중입니다.${NC}"
        else
            echo -e "${YELLOW}⚠️  MySQL 서비스가 실행 중이 아닙니다.${NC}"
            echo -e "${YELLOW}   sudo systemctl start mysql${NC}"
        fi
    fi
else
    echo -e "${RED}❌ MySQL이 설치되어 있지 않습니다.${NC}"
    echo ""
    echo "MySQL 설치 방법:"
    if [[ "$OSTYPE" == "darwin"* ]]; then
        echo "  brew install mysql"
        echo "  brew services start mysql"
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        echo "  sudo apt-get install mysql-server"
        echo "  sudo systemctl start mysql"
    fi
fi

echo ""
echo "========================================"
echo -e "${GREEN}🎉 설치 완료!${NC}"
echo "========================================"
echo ""
echo "다음 단계:"
echo ""
echo "1️⃣  .env 파일 편집 (API 키 입력)"
echo "   nano .env"
echo ""
echo "2️⃣  MySQL 데이터베이스 생성"
echo "   mysql -u root -p"
echo "   CREATE DATABASE chatbot_db CHARACTER SET utf8mb4;"
echo "   EXIT;"
echo ""
echo "3️⃣  챗봇 실행"
echo "   uv run python 챗봇_UI_로그인_통계.py"
echo ""
echo "4️⃣  브라우저에서 접속"
echo "   http://localhost:7860"
echo ""
echo "========================================"
echo ""