PY ?= python
DATA_URL = https://raw.githubusercontent.com/MWiechmann/enron_spam_data/master/enron_spam_data.zip
RUN = cd scripts && $(PY)

.PHONY: setup data test train calibrate csweep conformal drift ddm all smoke lint

setup:   # exact versions used for the reported results
	$(PY) -m pip install -r requirements-lock.txt
	$(PY) -m pip install --no-deps -e .

data:
	mkdir -p data
	curl -L -o data/enron_spam_data.zip $(DATA_URL)
	cd data && $(PY) -c "import zipfile; zipfile.ZipFile('enron_spam_data.zip').extractall('.')"

test:
	$(PY) -m pytest -q

train:
	$(RUN) train.py

calibrate:
	$(RUN) run_calibration.py

csweep:   # LogReg raw calibration vs L2 strength (C = 1, 10, 100)
	$(RUN) run_logreg_c_sweep.py

conformal:
	$(RUN) run_conformal.py

drift:
	$(RUN) run_drift.py

ddm:   # DDM false-alarm rate and delay on simulated streams; no download needed
	$(RUN) run_ddm_check.py

all: train calibrate csweep conformal drift ddm

smoke:   # synthetic data; writes to .smoke-artifacts/ so real results are untouched
	cd scripts && SPAMGUARD_ARTIFACTS=../.smoke-artifacts $(PY) train.py --smoke
	cd scripts && SPAMGUARD_ARTIFACTS=../.smoke-artifacts $(PY) run_conformal.py --smoke

lint:
	$(PY) -m ruff check src scripts tests
