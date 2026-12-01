.PHONY: test bench dev-backend build-frontend
test:
	pytest -v
bench:
	python benchmarks/run_benchmarks.py
dev-backend:
	uvicorn model_arena.main:app --reload --port 8007
build-frontend:
	cd frontend && npm run build
