"""Pinned DeepSeek V4 chat estimator. The CSU alias may use a different template."""
import hashlib
import importlib.util
import urllib.request
from functools import lru_cache
from pathlib import Path

REV = "60d8d70770c6776ff598c94bb586a859a38244f1"
MODEL = "deepseek-ai/DeepSeek-V4-Flash"
HASHES = {
    "encoding/encoding_dsv4.py": "bdbd57c132a1b3725042323d02b98b9d1df28e5f388f134399555d041f5055e0",
    "tokenizer.json": "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf",
}
ROOT = Path(__file__).resolve().parents[2] / ".exp2_tools" / "deepseek" / REV


def install():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, expected in HASHES.items():
        target = ROOT / Path(name).name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            continue
        with urllib.request.urlopen(f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}", timeout=90) as stream:
            blob = stream.read()
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError(f"Unexpected hash for {name}")
        target.write_bytes(blob)


@lru_cache(maxsize=1)
def load():
    from tokenizers import Tokenizer
    for name, expected in HASHES.items():
        if hashlib.sha256((ROOT / Path(name).name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Corrupt tokenizer artifact: {name}")
    spec = importlib.util.spec_from_file_location("encoding_dsv4", ROOT / "encoding_dsv4.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.encode_messages, Tokenizer.from_file(str(ROOT / "tokenizer.json"))


def estimate(body):
    encode, tokenizer = load()
    messages = []
    for msg in body["messages"]:
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = "\n".join(part["text"] for part in content)
        messages.append(dict(msg, content=content))
    if body.get("tools"):
        if not messages or messages[0]["role"] != "system":
            messages.insert(0, {"role": "system", "content": ""})
        messages[0]["tools"] = body["tools"]
    prompt = encode(messages, thinking_mode="chat")
    return len(tokenizer.encode(prompt, add_special_tokens=False).ids)


def history_tokens(body, *, include_alias=False):
    """Count an optional assistant history field omitted by the chat template."""
    _, tokenizer = load()
    count = 0
    for msg in body["messages"]:
        if msg.get("role") != "assistant":
            continue
        fields = ("reasoning_content", "reasoning") if include_alias else ("reasoning_content",)
        for field in fields:
            content = msg.get(field)
            if content is not None and not isinstance(content, str):
                raise ValueError("unsupported assistant history")
            if content:
                count += len(tokenizer.encode(content, add_special_tokens=False).ids)
    return count


if __name__ == "__main__":
    install()
    print(estimate({"messages": [{"role": "user", "content": "Reply OK"}]}))
