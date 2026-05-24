.PHONY: install run-api run-ui test lint clean

install:
	pip install -r requirements.txt

run-api:
	uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

run-ui:
	streamlit run ui/app.py

test:
	pytest tests/ -v --cov=src --cov=api --cov-report=term-missing

test-unit:
	pytest tests/unit/ -v

test-integration:
	pytest tests/integration/ -v

lint:
	python -m py_compile src/**/*.py api/**/*.py
	@echo "Syntax check passed."

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete
	rm -rf .pytest_cache htmlcov .coverage chroma_db/
