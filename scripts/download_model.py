import os
from pathlib import Path

os.environ.setdefault('HF_HOME',str(Path(__file__).resolve().parents[1]/'cache/huggingface'))
from huggingface_hub import snapshot_download

print(snapshot_download('microsoft/wavlm-base-plus',
    allow_patterns=['config.json','preprocessor_config.json','pytorch_model.bin','model.safetensors']))
