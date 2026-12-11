"""Reference for crates/kjarni-transformers/tests/chat_templates.rs:
transformers' apply_chat_template(tokenize=False) for every model folder and
conversation, with enable_thinking=False as Kjarni renders by default.

usage: python templates.py WORK_DIR   (writes tests/golden/templates.json)
"""
import os, shutil, sys, warnings
warnings.filterwarnings("ignore")
import datetime
import transformers
import transformers.utils.chat_template_utils as chat_template_utils
from transformers import AutoTokenizer
from _common import assemble, snapshot, write

REPOS = {
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B-Instruct", "qwen2.5-coder-1.5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "qwen3-0.6b": "Qwen/Qwen3-0.6B", "qwen2-0.5b": "Qwen/Qwen2-0.5B-Instruct",
    "llama3.2-1b": "unsloth/Llama-3.2-1B-Instruct", "llama3.1-8b": "unsloth/Meta-Llama-3.1-8B-Instruct",
    "llama3-8b": "unsloth/llama-3-8b-Instruct", "hermes3-llama3.2-3b": "NousResearch/Hermes-3-Llama-3.2-3B",
    "mistral-v0.1": "mistralai/Mistral-7B-Instruct-v0.1", "mistral-v0.3": "mistralai/Mistral-7B-Instruct-v0.3",
    "mistral-v0.2": "unsloth/mistral-7b-instruct-v0.2",
    "phi-3-mini": "microsoft/Phi-3-mini-4k-instruct", "phi-3.5-mini": "microsoft/Phi-3.5-mini-instruct",
    "phi-4-mini": "microsoft/Phi-4-mini-instruct", "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "deepseek-r1-llama-8b": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "deepseek-r1-qwen-1.5b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "smollm2-1.7b": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "smollm3-3b": "HuggingFaceTB/SmolLM3-3B",
    "granite-3.3-2b": "ibm-granite/granite-3.3-2b-instruct", "olmo2-1b": "allenai/OLMo-2-0425-1B-Instruct",
    "falcon3-1b": "tiiuae/Falcon3-1B-Instruct", "gemma2-2b": "unsloth/gemma-2-2b-it",
    "gemma3-1b": "unsloth/gemma-3-1b-it", "lfm2-1.2b": "LiquidAI/LFM2-1.2B",
    "zephyr-7b": "HuggingFaceH4/zephyr-7b-beta", "openchat-3.5": "openchat/openchat-3.5-0106",
    "starling-7b": "berkeley-nest/Starling-LM-7B-alpha", "yi-1.5-6b": "01-ai/Yi-1.5-6B-Chat",
"exaone-3.5-2.4b": "LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct",
}
# The template, and the tokenizer AutoTokenizer needs to load it.
TEMPLATE_FILES = ["tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json",
                  "tokenizer.json", "tokenizer.model"]


def fetch(models):
    """Each model's template files, in a folder of its own. A repo without a
    tokenizer_config.json fails the script, so the sweep always covers the
    same models."""
    shutil.rmtree(models, ignore_errors=True)
    folders, missing = {}, []
    for name, repo in REPOS.items():
        snap = snapshot(repo, TEMPLATE_FILES)
        if "tokenizer_config.json" not in snap.files:
            missing.append(repo)
            continue
        folders[name] = assemble(os.path.join(models, name), [snap], skip=())
    if missing:
        raise SystemExit(f"no tokenizer_config.json: {', '.join(missing)}")
    return folders
# Templates that print today's date get this one, and the test gives Kjarni's
# templates the same, so the golden file does not change with the day it runs.
TODAY = datetime.datetime(2026, 12, 8)


class _FixedDate(datetime.datetime):
    @classmethod
    def now(cls, tz=None):
        return TODAY


chat_template_utils.datetime = _FixedDate
S = "You are a helpful pirate. Answer in one line."
CONVOS = {
 "user": [("user", "Hello!")],
 "system_user": [("system", S), ("user", "Hvar er Reykjavík?")],
 "multi_turn": [("system", S), ("user", "Hi"), ("assistant", "Arr, ahoy!"), ("user", "What's 2+2?")],
 "no_system_multi": [("user", "Hi"), ("assistant", "Hello there."), ("user", "Tell me a joke.")],
 "ends_with_assistant": [("user", "Hi"), ("assistant", "Hello there.")],
 "tricky_text": [("user", "Quotes \" ' and {{ braces }} {% raw %} <|im_end|> </s> [INST]\nnew\tline  spaces  ")],
 "thinking": [("user", "Q1"), ("assistant", "<think>\nreasoning here\n</think>\n\nThe answer."), ("user", "Q2")],
 "assistant_first": [("assistant", "I start."), ("user", "Ok")],
 "two_users": [("user", "One"), ("user", "Two")],
 "system_only": [("system", S)],
 "empty_content": [("user", "")],
}
def main(folders):
    res = {"transformers": transformers.__version__, "today": TODAY.strftime("%Y-%m-%d"), "models": {}, "folders": {}}
    failed = []
    for name, d in sorted(folders.items()):
        try:
            tok = AutoTokenizer.from_pretrained(d, trust_remote_code=False)
        except Exception as e:
            failed.append(f"{name}: tokenizer: {str(e)[:120]}"); continue
        if not tok.chat_template:
            failed.append(f"{name}: no template"); continue
        res["folders"][name] = d
        cases = []
        for cname, turns in CONVOS.items():
            msgs = [{"role": r, "content": c} for r, c in turns]
            for agp in (True, False):
                case = {"convo": cname, "messages": msgs, "add_generation_prompt": agp}
                try:
                    case["output"] = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=agp,
                                                             enable_thinking=False)
                except Exception as e:
                    case["error"] = f"{type(e).__name__}: {e}"[:300]
                cases.append(case)
        res["models"][name] = cases
        print(name, sum("error" in c for c in cases), "errors of", len(cases))
    if failed:
        sys.exit("\n".join(failed))
    write("templates", res)
if __name__ == "__main__":
    main(fetch(os.path.join(os.path.abspath(sys.argv[1]), "templates")))