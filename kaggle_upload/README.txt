Running the GPU metrics on Kaggle
==================================
1. kaggle.com > Datasets > New dataset: upload cubic_ai_eval.zip (209 MB). Name it e.g. cubic-ai-eval.
2. If the two model files are not already a dataset: New dataset with sovereign-qwen-Q4_K_M.gguf and mmproj-f16.gguf (from E:\mp_docvqa).
3. New notebook > File > Import notebook > kaggle_metrics.ipynb.
4. Settings: Accelerator GPU (T4 x2 or P100), Internet ON. Add both datasets as inputs.
5. Run it. First try FAST = True in the second cell (about 25 min) to confirm everything works, then FAST = False.
6. At the end download /kaggle/working/results.zip, unpack it into E:\mp_docvqa\runs, and run: python make_paper_tables.py
Kaggle GPU sessions are limited to about 12 h and a weekly quota (about 30 h); the notebook is resumable.
