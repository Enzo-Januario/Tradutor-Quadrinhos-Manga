@echo off
REM Inicia o servidor do Manga Tradutor com a configuracao recomendada.
REM Para mudar algo (ex.: outro modelo), edite as linhas "set" abaixo.
cd /d "%~dp0"
call .venv\Scripts\activate.bat

set TRANSLATOR=ollama
REM Modelo que le e traduz (antes: qwen2.5vl:7b). Baixe com: ollama pull qwen3-vl:8b-instruct
set OLLAMA_MODEL=qwen3-vl:8b-instruct
set READER=ollama
set VISION_MODEL=qwen3-vl:8b-instruct
set BALLOON_MODEL=models\best.pt
REM Diagnostico: tire o REM da linha abaixo para salvar imagens das deteccoes na pasta debug
REM set DEBUG_DIR=debug

echo Iniciando o Manga Tradutor... (para encerrar: feche esta janela ou aperte Ctrl+C)
uvicorn main:app --port 8000 --timeout-graceful-shutdown 2
pause
