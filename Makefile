RUN = docker compose exec app python main.py
# folder to ingest (path inside the container), change with: make ingest FOLDER=data/my_docs
FOLDER ?= data/sample_data/corpus
LLM_MODEL ?= qwen2.5:1.5b
MODE ?= hybrid
MODES ?= bm25,vector,hybrid,weighted,rerank

.PHONY: up down clean ingest ingest-updates search evaluate evaluate-updates reproduce test llm answer answers swap-model reset logs

up:                ## build and start db + api + ui
	docker compose up -d --build --wait

down:              ## stop (data is kept)
	docker compose down

clean:             ## stop and DELETE all data (database, models)
	docker compose down -v

ingest:
	$(RUN) ingest $(FOLDER)

ingest-updates:    ## changed files + new file + deletions listed in updates/DELETED.txt
	$(RUN) ingest data/sample_data/updates --deletions data/sample_data/updates/DELETED.txt

search:            ## make search Q="E-4012" MODE=rerank
	$(RUN) search "$(Q)" --mode $(MODE)

evaluate:          ## 31 queries x all modes -> reports/eval_results.md
	$(RUN) evaluate data/eval/queries.jsonl --modes $(MODES)

evaluate-updates:
	$(RUN) evaluate data/eval/queries_after_update.jsonl --modes hybrid --out reports/eval_after_update.md

reproduce:         ## empty DB -> ingest -> evaluate -> updates -> evaluate updates
	$(RUN) reset
	$(MAKE) ingest evaluate ingest-updates evaluate-updates

test:              ## unit + integration tests (needs: make up)
	docker compose exec app pytest -q

llm:               ## start Ollama and download the LLM (about 1 GB, once)
	docker compose --profile llm up -d ollama
	docker compose exec ollama ollama pull $(LLM_MODEL)

answer:            ## make answer Q="how many days of annual leave do I get"
	$(RUN) answer "$(Q)"

answers:           ## 5 answers with citations + 1 decline -> reports/answers.md
	$(RUN) answers

swap-model:        ## make swap-model MODEL=BAAI/bge-base-en-v1.5   (no downtime)
	$(RUN) swap-model $(MODEL)

reset:
	$(RUN) reset

logs:
	docker compose logs -f app
