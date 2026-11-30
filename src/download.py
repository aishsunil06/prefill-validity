from huggingface_hub import snapshot_download
for repo in ["Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct"]:
    p = snapshot_download(repo, allow_patterns=["*.json","*.safetensors","*.txt","*.model"])
    print("OK", repo, p, flush=True)
print("ALL DONE", flush=True)
