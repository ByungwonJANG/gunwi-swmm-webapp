@echo off
chcp 65001 > nul
title 군위읍 도시침수 웹앱 (로컬)
cd /d "%~dp0"
echo.
echo  군위읍 도시침수 시나리오 분석 웹앱을 시작합니다...
echo  잠시 뒤 브라우저가 열리면 http://localhost:8501 에서 사용하세요.
echo  끝내려면 이 창을 닫으세요.
echo.
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501 --browser.gatherUsageStats false
pause
