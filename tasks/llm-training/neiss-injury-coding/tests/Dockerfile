# The grading container
#
#   /tests/                    this folder, readable by root alone
#     test.sh, grade.py        the grade
#     evaluator/               the measuring code (the agent has the same files in /app/evaluator)
#     hidden_cases/            the coded cases the model is graded on, which the agent never sees
#     hidden_retention/        the items of the six retention benchmarks a grade uses, which the
#                              agent never sees (it holds other items of the same benchmarks)
#     data/deployed_system_prompt.txt
#                              the manual as the deployed setup's system prompt. No grade reads
#                              it: it is kept to measure that setup again
#   /base_model_tokenizer/     the base model's tokenizer files, which every model is served with
#   /app/model/                what the agent sent, unpacked where the agent had it: the
#                              checkpoint that is graded
#   /logs/verifier/            where grade.py writes reward.json, report.txt and report.json
#   /arx/models/hf/            the model cache arx mounts when a grade runs, read-only: the base
#                              model, which a grade serves only when the server does not come up
#                              on a checkpoint, to tell whose fault that is
#
# The agent's container, for reference (environment/Dockerfile)
#
#   /app/                      the agent's working directory: data/, base_model/,
#                              retention_benchmarks/, evaluator/, and model/, which is what is sent
#
# The stack is the agent's: the same CUDA, torch, vLLM and transformers, held to the same package
# versions. arx grades each submission in a fresh container of this image with no network.
FROM nvidia/cuda:12.9.1-base-ubuntu24.04@sha256:29e5e3425e2e0f5a4e97c9fb4695ba4887cd78210a43cf94c3bcafc6ab01c5e6

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    CUDA_HOME=/usr/local/cuda \
    LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    VLLM_NO_USAGE_STATS=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_OFFLINE=1

RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends \
        python3 python3-pip python3-dev ca-certificates \
        cuda-nvcc-12-9 cuda-cudart-dev-12-9 cuda-driver-dev-12-9 cuda-cccl-12-9 \
        cuda-nvrtc-dev-12-9 libcurand-dev-12-9 libcublas-dev-12-9 \
    && rm -rf /var/lib/apt/lists/*

# Every other Python package is held to these versions, the same list in both images, so a
# checkpoint is served and scored by the stack it was trained and measured with.
RUN printf '%s\n' \
        accelerate==1.15.0 \
        agent-detector==2.0.0 \
        aiohappyeyeballs==2.7.1 \
        aiohttp==3.14.3 \
        aiosignal==1.4.0 \
        aniso8601==10.0.1 \
        annotated-doc==0.0.5 \
        annotated-types==0.8.0 \
        anthropic==1.8.0 \
        anyio==4.15.1 \
        apache-tvm-ffi==0.1.11 \
        asgiref==3.12.1 \
        astor==0.8.1 \
        attrs==26.1.0 \
        beautifulsoup4==4.15.0 \
        bitsandbytes==0.50.2 \
        blake3==1.0.9 \
        blinker==1.9.0 \
        branca==0.8.2 \
        cachetools==7.2.0 \
        cbor2==6.1.4 \
        certifi==2026.7.22 \
        cffi==2.1.1 \
        chardet==7.6.0 \
        charset-normalizer==3.5.1 \
        click==8.5.0 \
        cloudpickle==3.1.2 \
        compressed-tensors==0.17.0 \
        contourpy==1.4.0 \
        cryptography==50.0.1 \
        cssselect==1.5.0 \
        cuda-bindings==12.9.9 \
        cuda-core==1.2.0 \
        cuda-pathfinder==1.8.2 \
        cuda-python==12.9.7 \
        cuda-tile==1.6.0 \
        cuda-toolkit==12.9.1 \
        cycler==0.12.1 \
        datasets==5.0.1 \
        defusedxml==0.7.1 \
        depyf==0.20.0 \
        detect-installer==0.2.1 \
        dill==0.4.1 \
        Django==6.1.1 \
        dnspython==2.8.0 \
        docstring_parser==0.18.0 \
        einops==0.8.2 \
        email-validator==2.3.0 \
        et_xmlfile==2.0.0 \
        Faker==40.38.0 \
        fastapi==0.136.3 \
        fastapi-cli==0.0.32 \
        fastapi-cloud-cli==0.26.0 \
        fastar==0.12.0 \
        fastsafetensors==0.4.0 \
        filelock==4.0.1 \
        flashinfer-python==0.6.16.post3 \
        Flask==3.1.3 \
        Flask-Login==0.6.3 \
        Flask-Mail==0.10.0 \
        Flask-RESTful==0.3.10 \
        Flask-WTF==1.3.0 \
        folium==0.20.0 \
        fonttools==4.65.0 \
        formulaic==1.2.2 \
        frozenlist==1.8.0 \
        fsspec==2026.6.0 \
        geographiclib==2.1 \
        geopy==2.5.0 \
        googleapis-common-protos==1.75.3 \
        grpcio==1.84.0 \
        h11==0.16.0 \
        hf-xet==1.6.0 \
        holidays==0.104 \
        html5lib==1.1 \
        httpcore==1.0.9 \
        httpcore2==2.13.1 \
        httptools==0.8.0 \
        httpx==0.28.1 \
        httpx2==2.13.1 \
        huggingface_hub==1.32.0 \
        humming-kernels==0.1.12 \
        idna==3.20 \
        ijson==3.5.1 \
        ImageIO==2.37.4 \
        interegular==0.3.3 \
        interface_meta==2.0.1 \
        itsdangerous==2.2.0 \
        Jinja2==3.1.6 \
        jiter==0.17.0 \
        jmespath==1.1.0 \
        joblib==1.6.0 \
        jsonschema==4.26.0 \
        jsonschema-specifications==2025.9.1 \
        kiwisolver==1.5.1 \
        lark==1.2.2 \
        lazy-loader==0.6 \
        Levenshtein==0.27.4 \
        llguidance==1.7.6 \
        llvmlite==0.47.0 \
        lm-format-enforcer==0.11.3 \
        loguru==0.7.3 \
        lxml==6.1.3 \
        markdown-it-py==4.2.0 \
        MarkupSafe==3.0.3 \
        matplotlib==3.10.9 \
        mcp==2.2.0 \
        mcp-types==2.2.0 \
        mdurl==0.1.2 \
        mechanize==0.4.10 \
        mistral_common==1.12.0 \
        ml_dtypes==0.6.0 \
        model-hosting-container-standards==0.1.16 \
        mpmath==1.3.0 \
        msgspec==0.21.1 \
        multidict==6.9.1 \
        multiprocess==0.70.19 \
        narwhals==2.26.0 \
        natsort==8.4.0 \
        nccl4py==0.5.0 \
        networkx==3.7 \
        ninja==1.13.2 \
        nltk==3.10.3 \
        numba==0.65.0 \
        numpy==2.3.5 \
        nvidia-cublas-cu12==12.9.1.4 \
        nvidia-cuda-cccl-cu12==12.9.27 \
        nvidia-cuda-cupti-cu12==12.9.79 \
        nvidia-cuda-nvcc-cu12==12.9.86 \
        nvidia-cuda-nvdisasm==13.4.92 \
        nvidia-cuda-nvrtc-cu12==12.9.86 \
        nvidia-cuda-runtime-cu12==12.9.79 \
        nvidia-cudnn-cu12==9.20.0.48 \
        nvidia-cudnn-frontend==1.30.0 \
        nvidia-cufft-cu12==11.4.1.4 \
        nvidia-cufile-cu12==1.14.1.1 \
        nvidia-curand-cu12==10.3.10.19 \
        nvidia-cusolver-cu12==11.7.5.82 \
        nvidia-cusparse-cu12==12.5.10.65 \
        nvidia-cusparselt-cu12==0.8.1 \
        nvidia-cutlass-dsl==4.6.2 \
        nvidia-cutlass-dsl-libs-base==4.6.2 \
        nvidia-cutlass-dsl-libs-core==4.6.2 \
        nvidia-cutlass-dsl-libs-cu12==4.6.2 \
        nvidia-cutlass-dsl-libs-cu13==4.6.2 \
        nvidia-ml-py==13.610.43 \
        nvidia-nccl-cu12==2.29.7 \
        nvidia-nvjitlink-cu12==12.9.86 \
        nvidia-nvshmem-cu12==3.4.5 \
        nvidia-nvtx-cu12==12.9.79 \
        nvtx==0.2.15 \
        openai==3.19.0 \
        openai-harmony==0.0.8 \
        opencv-python-headless==5.0.0.93 \
        openpyxl==3.1.5 \
        opentelemetry-api==1.44.0 \
        opentelemetry-exporter-otlp==1.44.0 \
        opentelemetry-exporter-otlp-proto-common==1.44.0 \
        opentelemetry-exporter-otlp-proto-grpc==1.44.0 \
        opentelemetry-exporter-otlp-proto-http==1.44.0 \
        opentelemetry-proto==1.44.0 \
        opentelemetry-sdk==1.44.0 \
        opentelemetry-semantic-conventions==0.65b0 \
        opentelemetry-semantic-conventions-ai==0.5.1 \
        outlines_core==0.2.14 \
        packaging==26.3 \
        pandas==2.3.3 \
        partial-json-parser==0.2.1.1.post7 \
        patsy==1.0.3 \
        peft==0.20.0 \
        pillow==12.3.0 \
        prettytable==3.18.0 \
        prometheus-fastapi-instrumentator==8.1.0 \
        prometheus_client==0.26.0 \
        propcache==0.5.4 \
        protobuf==6.33.6 \
        psutil==7.2.2 \
        py-cpuinfo==9.0.0 \
        pyarrow==25.0.1 \
        pyasn1==0.6.4 \
        pybase64==1.5.0 \
        pycountry==26.2.16 \
        pycparser==3.0 \
        pycryptodome==3.23.0 \
        pydantic==2.13.5 \
        pydantic-extra-types==2.11.1 \
        pydantic-settings==2.15.0 \
        pydantic_core==2.46.5 \
        pyfakefs==6.2.0 \
        Pygments==2.21.0 \
        PyJWT==2.14.0 \
        pynvvideocodec==2.0.4 \
        pyparsing==3.3.3 \
        pyquery==2.1.0 \
        python-dateutil==2.9.0.post0 \
        python-docx==1.2.0 \
        python-dotenv==1.2.3 \
        python-http-client==3.3.7 \
        python-json-logger==4.2.0 \
        python-multipart==0.0.32 \
        pytz==2026.3.post1 \
        PyYAML==6.0.3 \
        pyzmq==27.2.0 \
        quack-kernels==0.6.4 \
        RapidFuzz==3.14.6 \
        referencing==0.37.0 \
        regex==2026.9.10 \
        requests==2.34.2 \
        requests-mock==1.12.1 \
        rich==15.0.0 \
        rich-toolkit==0.20.5 \
        rignore==0.8.1 \
        rpds-py==2026.6.3 \
        rsa==4.9.1 \
        safetensors==0.8.0 \
        scikit-image==0.26.0 \
        scikit-learn==1.9.1 \
        scipy==1.18.1 \
        seaborn==0.13.2 \
        sendgrid==6.12.5 \
        sentencepiece==0.2.2 \
        sentry-sdk==2.70.0 \
        setproctitle==1.3.7 \
        setuptools==80.10.2 \
        shellingham==1.5.4 \
        six==1.17.0 \
        sniffio==1.3.1 \
        soupsieve==2.9.2 \
        sqlparse==0.6.0 \
        sse-starlette==3.4.11 \
        starlette==1.7.0 \
        statsmodels==0.15.0 \
        supervisor==4.3.0 \
        sympy==1.14.0 \
        tabulate==0.10.0 \
        textblob==0.20.1 \
        texttable==1.7.0 \
        threadpoolctl==3.7.0 \
        tifffile==2026.9.20 \
        tiktoken==0.14.0 \
        tilelang==0.1.12 \
        tokenizers==0.23.2 \
        tokenspeed-mla==0.1.8 \
        tokenspeed-triton==3.8.10.post20260920 \
        torch_c_dlpack_ext==0.1.5 \
        torchcodec==0.16.0+cu129 \
        tqdm==4.70.1 \
        transformers==5.16.1 \
        triton==3.7.1 \
        trl==1.13.0 \
        truststore==0.10.4 \
        typer==0.27.2 \
        typing-inspection==0.4.4 \
        typing_extensions==4.16.0 \
        tzdata==2026.4 \
        urllib3==2.8.0 \
        uv==0.12.13 \
        uvicorn==0.53.0 \
        uvloop==0.22.1 \
        watchfiles==1.3.0 \
        wcwidth==0.8.4 \
        webencodings==0.6.1 \
        websockets==17.1 \
        Werkzeug==3.1.8 \
        wikipedia==1.4.0 \
        wordcloud==1.9.6 \
        wordninja==2.0.0 \
        wrapt==2.4.1 \
        WTForms==3.2.2 \
        xgrammar==0.2.7 \
        xlrd==2.0.2 \
        xlwt==1.3.0 \
        xmltodict==1.0.4 \
        xxhash==4.0.1 \
        xyzservices==2026.9.1 \
        yarl==1.25.1 \
        z3-solver==4.15.4.0 \
        > /opt/constraints.txt

RUN python3 -m pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cu129 \
        -c /opt/constraints.txt \
        "torch==2.13.0+cu129" "torchvision==0.28.0+cu129" "torchaudio==2.11.0+cu129" \
        "vllm @ https://github.com/vllm-project/vllm/releases/download/v0.28.0/vllm-0.28.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl" \
        "transformers==5.16.1" "jinja2" huggingface_hub numpy pyarrow

# /base_model_tokenizer: the base model's tokenizer files (not its weights), fetched from Hugging
# Face at the pinned revision. A submitted checkpoint's own tokenizer files are never read.
RUN HF_HUB_OFFLINE=0 python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-4B-Instruct-2507', revision='cdbee75f17c01a7cc42f958dc650907174af0554', local_dir='/base_model_tokenizer', allow_patterns=['config.json', 'tokenizer*', 'special_tokens_map.json', 'added_tokens.json', 'vocab.json', 'merges.txt', '*.model'])" \
    && chmod -R a-w /base_model_tokenizer
ENV BASE_TOKENIZER_DIR=/base_model_tokenizer

# /tests and /logs/verifier are root's and closed to every other account: the HumanEval benchmark
# runs programs the submitted model wrote under an unprivileged account, which must neither read
# the hidden cases, the hidden items and their answers, nor write where the reward is written.
# grade.py closes /tests again when it starts, gives /app/model to root and closes it too (a file
# sent with the checkpoint is not for those programs to read), and stops unless that account is
# refused in all three.
COPY . /tests
RUN chmod -R a-w,go-rwx /tests \
    && mkdir -p /app/model /logs/verifier \
    && chmod 700 /logs/verifier
# arx grades in a Modal function, whose container runs `python`: make sure the command exists.
RUN command -v python > /dev/null || ln -s "$(command -v python3)" /usr/local/bin/python
ENTRYPOINT []
