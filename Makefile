.PHONY: install build test run clean lint

install:
	python3 -m pip install -r requirements.txt

build:
	python3 setup.py build_ext --inplace

test:
	python3 -m pytest tests/ -v

test-python:
	OPTIX_FORCE_PYTHON=1 python3 -m pytest tests/test_engine.py -v

run:
	python3 run.py

demo:
	python3 -c "from optix.data.synthetic import generate, to_optionsdx_csv; \
	            cs = generate('SPX'); \
	            print(to_optionsdx_csv(cs, 'data/samples/spx_demo.csv'))"

clean:
	rm -rf build dist *.egg-info .pytest_cache
	find . -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
	find . -name '*.so' -delete
