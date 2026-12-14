@echo off
REM Inicia o servidor do Manga Tradutor com a configuracao recomendada.
REM Para mudar algo (ex.: outro modelo), edite as linhas "set" abaixo.
cd /d "%~dp0"
call .venv\Scripts\activate.bat

set TRANSLATOR=ollama
set OLLAMA_MODEL=qwen2.5vl:7b
set READER=ollama
set VISION_MODEL=qwen2.5vl:7b
set BALLOON_MODEL=models\best.pt

echo Iniciando o Manga Tradutor... (para encerrar: feche esta janela ou aperte Ctrl+C)
uvicorn main:app --port 8000 --timeout-graceful-shutdown 2
pause
