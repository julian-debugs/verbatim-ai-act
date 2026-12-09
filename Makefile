.PHONY: install lint format typecheck unit test fetch corpus \
	check-testset lookup label pass2-template agreement split extend sample-template sample-agreement eval-retrieval ask answers ask-agent agent-eval

install: ## Create .venv from uv.lock and install git hooks
	uv sync --locked
	uv run pre-commit install

lint: ## Check style and common bugs
	uv run ruff check .
	uv run ruff format --check .

format: ## Auto-fix style
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run pyright

unit:
	uv run pytest

test: lint typecheck unit ## Everything CI runs

fetch: ## Download the legal texts into data/raw (checked against data/sources.toml)
	uv run python -m verbatim.ingestion.fetch

corpus: fetch ## Rebuild data/processed from data/raw
	uv run python -m verbatim.ingestion.build

# --- Gold test set (see eval/testset/labeling-guide.md) ---------------------------------------
TESTSET := eval/testset
LABELING := $(TESTSET)/labeling
EVAL := uv run python -m verbatim.evaluation.cli

check-testset: ## Validate the split, or one file: make check-testset [FILE=eval/testset/labeling/pass1.jsonl]
	$(EVAL) check $(or $(FILE),$(wildcard $(TESTSET)/dev.jsonl $(TESTSET)/test.jsonl),$(error No split yet, pass FILE=...))

lookup: ## Show the text of a reference: make lookup ACT=ai-act REF="Art. 6(2)" [AS_OF=2026-11-27]
	$(EVAL) lookup $(ACT) "$(REF)" $(if $(AS_OF),--as-of $(AS_OF))

label: ## Label questions in the terminal: make label [PASS=2 [FILE=sample2.jsonl]] [ID=q005] [NEW=1] [REVIEW=pass1-v1.jsonl]
	$(EVAL) label --pass $(or $(PASS),1) $(if $(ID),--id $(ID)) $(if $(NEW),--new) $(if $(REVIEW),--review $(REVIEW)) $(if $(FILE),--file $(FILE))

pass2-template: ## Write the blind template for the second labelling pass
	$(EVAL) template $(LABELING)/pass1.jsonl $(LABELING)/pass2.jsonl

agreement: ## Measure agreement between pass 1 and pass 2
	$(EVAL) agreement $(LABELING)/pass1.jsonl $(LABELING)/pass2.jsonl $(LABELING)/agreement.md

split: ## Split the reconciled set into dev.jsonl and test.jsonl (runs once)
	$(EVAL) split $(LABELING)/reconciled.jsonl $(TESTSET)

sample-template: ## Blind template for a sample of the reviewed new questions (phase 6)
	$(EVAL) template --sample $(LABELING)/pass1-v1.jsonl $(LABELING)/sample2.jsonl

sample-agreement: ## Agreement between the reviewed new questions and the blind sample
	$(EVAL) agreement --subset $(LABELING)/pass1-v1.jsonl $(LABELING)/sample2.jsonl $(LABELING)/agreement-v2.md

extend: ## Add the reviewed new questions to dev.jsonl and test2.jsonl (runs once)
	$(EVAL) extend $(LABELING)/pass1-v1.jsonl $(TESTSET)

# --- Retrieval evaluation ----------------------------------------------------------------------
eval-retrieval: ## Run the retrieval variants on the dev split, write eval/runs and docs/results.md
	uv run python -m verbatim.evaluation.retrieval_eval

# --- Answers (needs a model, by default a local Ollama server, see ADR 0008) --------------------
ask: ## Answer one question with checked citations: make ask Q='What is an AI system?' [AS_OF=...]
	uv run python -m verbatim.answering.cli ask "$$Q" $(if $(AS_OF),--as-of $(AS_OF))

answers: ## Answer the dev questions, write eval/runs/answers-dev.json
	uv run python -m verbatim.answering.cli run

ask-agent: ## Answer one question with the agent: make ask-agent Q='When do the prohibitions apply?' [AS_OF=...]
	uv run python -m verbatim.agent.cli ask "$$Q" $(if $(AS_OF),--as-of $(AS_OF))

agent-eval: ## Run the agent on the dev questions and compare it with the plain pipeline
	uv run python -m verbatim.agent.cli run
