# Publication checklist

1. Verify all six pages locally, including both individual explanation models. Confirm aggregate data redistribution terms before publishing. Do not upload raw loan-level data, credentials or personal files.
2. Record exact training package versions (`python -m pip freeze > environment-local.txt`); review the file before publishing. Model serialization compatibility is not guaranteed across versions.
3. Create a GitHub repository and upload this folder's contents, including hidden configuration. Start private if permissions are uncertain.
4. For Streamlit Community Cloud, select the repository, branch and `app.py` entry point. Historical analytics can run without model binaries; scoring requires trusted compatible model files. If redistribution is permitted, publish only the three scorer artifacts after explicitly reviewing the gitignore rules and size limits. Do not publish untrusted binaries. Alternatively deploy a research-only dashboard without scoring.
5. Verify the deployed URL in an incognito window and confirm all charts, model loading, and warnings. No public deployment has yet been performed.

The research scripts are historical snapshots, not a single automated pipeline. They may need additional dependencies (PyTorch, SciPy, SHAP, matplotlib) and original input files. V5.1 simulation source was not available when this package was assembled.
