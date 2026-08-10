.PHONY: verify compile synthetic-tests

verify:
	python3 tools/verify_release.py

compile:
	PYTHONPYCACHEPREFIX=/tmp/a7-python-cache python3 -m compileall -q scripts tools

synthetic-tests:
	python3 scripts/test_medsiglip_probe_synthetic.py
	python3 scripts/test_formal_aggregator_synthetic.py
