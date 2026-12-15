#!/bin/zsh
# Local, foreground launcher. Run manually from Finder or Terminal.
set -e
GPB_REPO="$(cd "$(dirname "$0")/.." && pwd)"
GPB_PYTHON="${GPB_PYTHON:-$GPB_REPO/.venv/bin/python}"
if [[ ! -x "$GPB_PYTHON" ]]; then
  GPB_PYTHON="/Users/natalia/PycharmProjects/bank_ai-analytics/.venv/bin/python"
fi
if [[ ! -x "$GPB_PYTHON" ]]; then
  print 'Не найден Python с зависимостями. Укажите путь через GPB_PYTHON.'
  exit 1
fi
if lsof -nP -iTCP:8501 -sTCP:LISTEN >/dev/null 2>&1; then
  print 'Порт 8501 уже занят. Проверьте http://127.0.0.1:8501/?theme=light'
  exit 0
fi
GPB_API_ROOT="${GPB_API_ROOT:-$GPB_REPO/../sprint2-upstream}"
if [[ ! -f "$GPB_API_ROOT/pipeline/orchestrator/engine.py" ]]; then
  GPB_API_ROOT="$GPB_REPO"
fi
GPB_API_PID=''
cleanup_gpb_preview() {
  if [[ -n "$GPB_API_PID" ]]; then
    kill "$GPB_API_PID" 2>/dev/null || true
  fi
}
trap cleanup_gpb_preview EXIT
if ! lsof -nP -iTCP:8502 -sTCP:LISTEN >/dev/null 2>&1; then
  if [[ -f "$GPB_API_ROOT/pipeline/agent_intake/main.py" ]]; then
    (
      cd "$GPB_API_ROOT"
      AGENT_DB_PATH="$GPB_REPO/../sprint2-agent.sqlite3" PYTHONDONTWRITEBYTECODE=1 "$GPB_PYTHON" -m uvicorn pipeline.agent_intake.main:app --host 127.0.0.1 --port 8502
    ) &
    GPB_API_PID=$!
  else
    print 'API не найден. Интерфейс откроется; для отправки потребуется запустить API отдельно.'
  fi
fi
cd "$GPB_REPO"
print 'Интерфейс: http://127.0.0.1:8501/?theme=light'
print 'Оставьте это окно открытым. Ctrl+C завершает просмотр.'
"$GPB_PYTHON" -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
