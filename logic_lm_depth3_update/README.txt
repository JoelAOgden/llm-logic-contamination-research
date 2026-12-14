Depth-3 variable logic LM — update for your existing macOS project

Copy model_deep.py, train_deep.py and generate_deep.py into your existing
logic_lm_variables_macos folder (next to model.py and train.py).
No existing files need replacing. Use the same .venv and data folders.

From that project folder:
  caffeinate -i .venv/bin/python -u train_deep.py --epochs 20 --device mps

New checkpoints and results: runs/depth3/
Existing checkpoints: runs/continue20/ (untouched)
Run the same command to resume. Do not use the old run_training.sh for this run.
To generate from the new model:
  .venv/bin/python generate_deep.py --device mps
To plot:
  .venv/bin/python plot_results.py --run runs/depth3

Only architectural change: one additional Linear(64,64) + GELU in the FFN.
Parameters: 17,588 (+4,160). Embedding 32; heads 2; attention window 5.
Fresh random weights; same default seed 42, optimiser, corpus and evaluation.
CPU smoke test verified training, checkpoint resume, evaluation and generation.
Full 20 epochs and Apple MPS execution have not been tested here.
