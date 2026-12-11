"""Writes what llama.cpp computes on the GGUF file of every chat model in
Kjarni's registry, for tests/registry_decoder_parity.rs. One JSON file per
model, `gguf-<name>.json`.

    LLAMA_SERVER=/path/to/llama-server python llamacpp.py             # every model
    LLAMA_SERVER=/path/to/llama-server python llamacpp.py qwen3.5-0.8b

Needs a llama.cpp build (the files record its version) and huggingface_hub.
Each GGUF is downloaded into Kjarni's own cache folder for the model
(`$KJARNI_CACHE`, default ~/.cache/kjarni), so the two libraries read the
same file; the reference records the repository's commit and the file's
SHA-256.

llama-server runs on the CPU with one sequence. For each prompt it records:

- the token ids llama.cpp gives: plain texts with special tokens added, and a
  conversation tokenized with special tokens parsed. The conversation is the
  one decoders.py rendered with the model's own chat template, where there is
  one, so both references start from the same prompt; otherwise llama.cpp's
  rendering (`/apply-template`);
- greedy decoding (temperature 0), up to 32 tokens or an end token: each
  token and the log-probabilities of the 20 most likely at that step, so the
  test can read how far the choice was ahead of the second one.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

from huggingface_hub import HfApi, hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get("KJARNI_CACHE", os.path.expanduser("~/.cache/kjarni"))
SERVER = os.environ.get("LLAMA_SERVER", "llama-server")
PORT = 8931

# name: (repository, GGUF file, Kjarni's cache folder)
MODELS = {
    "qwen2.5-0.5b-instruct": ("kjarni-ai/Qwen2.5-0.5B-Instruct", "qwen2.5-0.5b-instruct-q4_k_m.gguf", "Qwen_Qwen2.5-0.5B-Instruct"),
    "qwen2.5-1.5b-instruct": ("kjarni-ai/Qwen2.5-1.5B-Instruct", "qwen2.5-1.5b-instruct-q4_k_m.gguf", "Qwen_Qwen2.5-1.5B-Instruct"),
    "qwen3.5-0.8b": ("kjarni-ai/Qwen3.5-0.8B", "Qwen3.5-0.8B-Q4_K_M.gguf", "Qwen_Qwen3.5-0.8B"),
    "qwen3.5-2b": ("kjarni-ai/Qwen3.5-2B", "Qwen3.5-2B-Q4_K_M.gguf", "Qwen_Qwen3.5-2B"),
    "qwen3.5-4b": ("kjarni-ai/Qwen3.5-4B", "Qwen3.5-4B-Q4_K_M.gguf", "Qwen_Qwen3.5-4B"),
    "qwen3.5-9b": ("kjarni-ai/Qwen3.5-9B", "Qwen3.5-9B-Q4_K_M.gguf", "Qwen_Qwen3.5-9B"),
    "qwen3.5-27b": ("kjarni-ai/Qwen3.5-27B", "Qwen3.5-27B-Q4_K_M.gguf", "Qwen_Qwen3.5-27B"),
    "qwen3.5-35b-a3b": ("kjarni-ai/Qwen3.5-35B-A3B", "Qwen3.5-35B-A3B-Q4_K_M.gguf", "Qwen_Qwen3.5-35B-A3B"),
    "llama3.2-1b-instruct": ("kjarni-ai/Llama-3.2-1B-Instruct", "Llama-3.2-1B-Instruct-Q4_K_M.gguf", "meta-llama_Llama-3.2-1B-Instruct"),
    "llama3.2-3b-instruct": ("kjarni-ai/Llama-3.2-3B-Instruct", "Llama-3.2-3B-Instruct-Q4_K_M.gguf", "meta-llama_Llama-3.2-3B-Instruct"),
    "phi3.5-mini-instruct": ("kjarni-ai/Phi-3.5-mini-instruct", "Phi-3.5-mini-instruct-Q4_K_M.gguf", "microsoft_Phi-3.5-mini-instruct"),
    "mistral-7b-instruct": ("kjarni-ai/Mistral-7B-Instruct-v0.3", "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf", "mistralai_Mistral-7B-Instruct-v0.3"),
    "llama3.1-8b-instruct": ("kjarni-ai/Llama-3.1-8B-Instruct", "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf", "meta-llama_Llama-3.1-8B-Instruct"),
    "deepseek-r1-8b": ("kjarni-ai/DeepSeek-R1-Distill-Llama-8B", "DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf", "deepseek-ai_DeepSeek-R1-Distill-Llama-8B"),
}

# The same prompts as decoders.py.
RAW_PROMPTS = [
    "The capital of Iceland is",
    "Glaciers form where more snow falls in winter than melts in summer. Over "
    "many years the snow is pressed into firn and then into dense ice, which "
    "begins to flow under its own weight. A glacier moves slowly, often less "
    "than a metre a day, but it carries rock and gravel with it and carves "
    "deep valleys into the land. When the climate warms, the glacier retreats "
    "and leaves behind",
]
CHAT = [{"role": "user", "content": "Write a short poem about glaciers."}]
STEPS = 32
TOP = 20


def post(path, body):
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=3600) as response:
        return json.loads(response.read())


def wait_ready(process):
    for _ in range(1200):
        if process.poll() is not None:
            raise RuntimeError("llama-server exited")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("llama-server did not start")


def greedy(ids):
    result = post("/completion", {
        "prompt": ids, "n_predict": STEPS, "temperature": 0, "n_probs": TOP,
        "cache_prompt": False, "samplers": ["top_k"], "top_k": 1,
    })
    steps = []
    for entry in result["completion_probabilities"]:
        top = entry["top_logprobs"]
        steps.append({
            "token": entry["id"],
            "top": [{"id": t["id"], "logprob": t["logprob"]} for t in top],
            "margin": top[0]["logprob"] - top[1]["logprob"],
        })
    return steps, result["content"]


def main():
    names = sys.argv[1:] or list(MODELS)
    version = subprocess.run([SERVER, "--version"], capture_output=True, text=True)
    version = (version.stdout + version.stderr).strip().splitlines()[0]
    for name in names:
        repo, file, folder = MODELS[name]
        path = hf_hub_download(repo, file, local_dir=os.path.join(CACHE, folder))
        info = HfApi().model_info(repo, files_metadata=True)
        sha = next(s.lfs.sha256 for s in info.siblings if s.rfilename == file)
        server = subprocess.Popen(
            [SERVER, "-m", path, "--port", str(PORT), "-ngl", "0", "-c", "1024",
             "-np", "1", "--no-warmup"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            wait_ready(server)
            prompts = []
            for text in RAW_PROMPTS:
                ids = post("/tokenize", {"content": text, "add_special": True})["tokens"]
                steps, content = greedy(ids)
                prompts.append({"kind": "raw", "text": text, "ids": ids,
                                "greedy": steps, "greedy_text": content})
            # The conversation as the model's own chat template renders it,
            # from decoders.py's reference; llama.cpp's built-in templates
            # differ from some models' real ones in spacing and the BOS token.
            # Models too large for that reference use llama.cpp's rendering.
            torch_reference = os.path.join(HERE, f"decoder-{name}.json")
            if os.path.exists(torch_reference):
                with open(torch_reference) as f:
                    text = next(p["text"] for p in json.load(f)["prompts"] if p["kind"] == "chat")
            else:
                text = post("/apply-template", {"messages": CHAT})["prompt"]
            ids = post("/tokenize", {"content": text, "add_special": False,
                                     "parse_special": True})["tokens"]
            steps, content = greedy(ids)
            prompts.append({"kind": "chat", "messages": CHAT, "text": text, "ids": ids,
                            "greedy": steps, "greedy_text": content})
        finally:
            server.terminate()
            server.wait()
        result = {
            "model": name,
            "source": {"repo": repo, "commit": info.sha, "file": file, "sha256": sha},
            "llama_cpp": version,
            "prompts": prompts,
        }
        with open(os.path.join(HERE, f"gguf-{name}.json"), "w") as f:
            json.dump(result, f, indent=1, ensure_ascii=False)
            f.write("\n")
        print(name, [p["greedy_text"][:50] for p in prompts], flush=True)


if __name__ == "__main__":
    main()
