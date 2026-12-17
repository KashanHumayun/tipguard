# Rebuilding the typing model and data

Start from the TipGuard root after the setup in the [README](../README.md#reproducing).

**Anything that overwrites models, frozen configurations or reports must run in a separate copy:**

```sh
REBUILD=$HOME/stage10_rebuild
test ! -e $REBUILD && cp -R contrib/stage6a_stage10 $REBUILD
ln -sfn $PWD/data/raw/tip_degradation_dataset $REBUILD/upstream
cd $REBUILD && export PYTHONPATH=$PWD:$PWD/scripts && PY=$PWD/upstream/.afm-runtime/afm-challenge-310/bin/python
$PY scripts/stage10_generate.py train && $PY scripts/stage10_generate.py selection
mv configs/stage10_frozen.json configs/stage10_frozen.original.json
$OLDPWD/.venv/bin/python scripts/stage10_train.py       # scikit-learn 1.10.0
$PY scripts/stage10_generate.py audit
```

Generation takes about 2 hours on 4 cores. Evaluation and stages 1–8 need the original cached runs (not included); a
from-scratch rebuild of stages 1–8 is untested. `tests/test_stage*.py` also need those runs.
