# Build on the machine that will grade completions. No model weights inside.
FROM python:3.10-slim-bookworm AS humaneval
ENV HOME=/work TMPDIR=/work MPLCONFIGDIR=/work/mpl MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 \
    CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TF_CPP_MIN_LOG_LEVEL=3 \
    TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
RUN pip install --no-cache-dir numpy==1.26.4
COPY worker.py /grader.py
ENTRYPOINT ["python", "-I", "/grader.py"]

FROM humaneval AS ds1000
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir https://download.pytorch.org/whl/cpu/torch-2.2.0%2Bcpu-cp310-cp310-linux_x86_64.whl
RUN pip install --no-cache-dir numpy==1.26.4 pandas==1.5.3 scipy==1.12.0 scikit-learn==1.4.0 \
    matplotlib==3.8.4 seaborn==0.13.2 gensim==4.3.2 statsmodels==0.14.1 xgboost==2.0.3 \
    tensorflow-cpu==2.16.1 pyyaml==6.0.2 && pip check
RUN python -c "import tensorflow, torch, sklearn, scipy, numpy, matplotlib, pandas, gensim, statsmodels, xgboost"
# Official fixture for DS-1000/629. The grading containers run offline.
ENV SEABORN_DATA=/opt/seaborn-data
RUN python -c "import seaborn; seaborn.load_dataset('penguins')"
COPY ds1000_worker.py /grader.py
