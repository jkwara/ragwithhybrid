#!/bin/sh
# Start script of the container.
#   api  -> FastAPI + Swagger on port 8000 (default)
#   ui   -> Streamlit page on port 8501
#   else -> a main.py command, e.g. "ingest data/sample_data/corpus"
set -e
MODE="${1:-api}"

case "$MODE" in
  api) exec python main.py serve ;;
  ui)  exec streamlit run app/ui.py --server.port=8501 --server.address=0.0.0.0 --browser.gatherUsageStats=false ;;
  *)   exec python main.py "$@" ;;
esac
