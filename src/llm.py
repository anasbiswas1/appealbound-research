"""Model serving for notebook 01 on: the vLLM server (one model at a time, in its own process group so that stopping
it frees the card), the chat client with first-token log-probabilities, the append-only call cache that makes every
session resumable, and a thread pool that keeps the server's batch full.

Every call is keyed by the model id, PROMPT_VERSION, the role, the messages and the token limit, and stored on Drive
(config.CACHE_DIR, outside the repository) the moment it returns: a disconnected session resumes where it stopped and
a rerun replays the stored answers exactly.

Dry run (APPEALBOUND_DRY_RUN=1): no server is started and ScriptedChat answers every role with deterministic rules
read from the prompt. It exists only so that every cell of a notebook can be executed offline on CPU before a GPU
session; nothing it produces is a result.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import config

OVERFLOW = "__OVERFLOW__"       # the prompt did not fit the context window: stored, counted, treated as no answer


# ============================================================ card and server
def port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def served_model(port: int) -> str | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
            data = json.loads(r.read())
            return data["data"][0]["id"] if data.get("data") else None
    except Exception:
        return None


def gpu_info() -> dict:
    """The card, read with nvidia-smi so that the notebook's own process never opens a CUDA context (the vLLM server
    and the detector process then have the whole card); torch is the fallback."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30)
        if r.returncode == 0 and r.stdout.strip():
            name, mem, cap = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
            return {"gpu": name, "capability": cap, "memory_gib": round(float(mem) / 1024, 2)}
    except Exception:
        pass
    try:
        import torch
        if not torch.cuda.is_available():
            return {"gpu": None}
        p = torch.cuda.get_device_properties(0)
        return {"gpu": torch.cuda.get_device_name(0), "capability": f"{p.major}.{p.minor}",
                "memory_gib": round(p.total_memory / 2**30, 2)}
    except Exception as e:
        return {"gpu": None, "why": type(e).__name__}


def quant_order(tag: str, card: dict) -> list:
    """Serving options to try, in order, for this card. Nothing names a GPU: the choice follows the card's memory
    and compute capability. The GPTQ checkpoint tries vLLM's own kernel choice, then the plain GPTQ kernel. TS-Guard
    (float16 weights 14.2 GiB) is served unquantized when the card holds it with room for a full-length sequence and
    a useful batch (6 GiB of key-value cache at least),
    otherwise with in-flight 8-bit floating point weights (capability 8.0 and later), otherwise with bitsandbytes
    4-bit; offloading weights to CPU memory is the last resort."""
    m = config.MODELS[tag]
    if tag == "qwen":
        return [None, "gptq"]
    if tag in ("llama", "qwen14"):
        return [None, "awq"]
    mem = card.get("memory_gib") or 0
    cap = float(card.get("capability") or 0)
    kv = max(m["max_len"] * 57344 / 2**30, 6.0)      # one full-length sequence (28 layers x 4 KV heads x 128 x 2 x
    fits = m["weights_gib"] + kv + config.SERVE["overhead_gib"] <= config.SERVE["frac"] * mem   # 2 B), at least 6 GiB
    order = [None] if fits else []
    if cap >= 8.0:
        order.append("fp8")
    order.append("bitsandbytes")
    if not fits:
        order.append("offload")
    return order


class Server:
    """vLLM's OpenAI-compatible server for one model tag; stop() frees the card."""
    proc = None
    tag = None
    option = None
    max_len = None

    def __init__(self, log_dir: str = "/content"):
        self.log_dir = log_dir

    def command(self, tag: str, option, max_len: int | None = None) -> list[str]:
        m = config.MODELS[tag]
        cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", m["model"],
               "--served-model-name", tag, "--port", str(config.SERVE["port"]),
               "--gpu-memory-utilization", str(config.SERVE["frac"]), "--max-model-len", str(max_len or m["max_len"]),
               "--seed", "0", "--dtype", config.SERVE["dtype"], "--max-logprobs", str(config.TOP_LOGPROBS)]
        cmd += list(m.get("extra", []))
        if option == "offload":
            mem = gpu_info().get("memory_gib") or 16
            off = max(1, math.ceil(m["weights_gib"] + 4 - config.SERVE["frac"] * mem))
            cmd += ["--cpu-offload-gb", str(off), "--enforce-eager"]
        elif option:
            cmd += ["--quantization", option]
        return cmd

    def log(self, tag: str) -> Path:
        return Path(self.log_dir) / f"vllm_{tag}.log"

    def tail(self, tag: str, n: int = 40) -> str:
        p = self.log(tag)
        return "".join(open(p, errors="replace").readlines()[-n:]) if p.exists() else "(no log)"

    def ensure(self, tag: str, timeout: int = 2700) -> None:
        if config.DRY_RUN:
            Server.tag, Server.option = tag, "dry-run"
            print(f"{tag}: dry run, no server started")
            return
        if served_model(config.SERVE["port"]) == tag:
            Server.tag = tag
            print(f"{tag}: already served")
            return
        self.stop()
        lens = [config.MODELS[tag]["max_len"]] + list(config.MODELS[tag].get("shorter", []))
        for option, max_len in [(o, n) for o in quant_order(tag, gpu_info()) for n in lens]:
            cmd = self.command(tag, option, max_len)
            print("launching:", " ".join(cmd), flush=True)
            env = dict(os.environ)
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            Server.proc = subprocess.Popen(cmd, stdout=open(self.log(tag), "w"), stderr=subprocess.STDOUT,
                                           start_new_session=True, env=env)
            t0 = time.time()
            while time.time() - t0 < timeout:
                if Server.proc.poll() is not None:
                    break
                if served_model(config.SERVE["port"]) == tag:
                    Server.tag, Server.option, Server.max_len = tag, option, max_len
                    print(f"{tag}: up after {time.time() - t0:.0f} s (option {option}, window {max_len})", flush=True)
                    return
                time.sleep(5)
            print(f"{tag}: start with option {option} and window {max_len} failed:\n{self.tail(tag, 15)}", flush=True)
            self.stop()
        raise RuntimeError(f"{tag}: vLLM did not start\n{self.tail(tag)}")

    def stop(self) -> None:
        if config.DRY_RUN:
            Server.tag = None
            return
        p = Server.proc
        if p is not None and p.poll() is None:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                p.wait(timeout=90)
            except Exception:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                except Exception:
                    pass
        elif port_open(config.SERVE["port"]):
            subprocess.run(["pkill", "-f", "vllm.entrypoints.openai.api_server"], capture_output=True)
        t0 = time.time()
        while port_open(config.SERVE["port"]) and time.time() - t0 < 120:
            time.sleep(2)
        time.sleep(5)
        Server.proc, Server.tag, Server.option = None, None, None


def kernel_lines(tag: str, log_dir: str = "/content") -> list[str]:
    """vLLM log lines that say which quantization and kernel served a model (for the environment report)."""
    p = Path(log_dir) / f"vllm_{tag}.log"
    if not p.exists():
        return []
    keys = ("marlin", "gptq", "quantization", "fp8", "bitsandbytes", "offload", "kv cache", "maximum concurrency")
    return [ln.strip()[-220:] for ln in open(p, errors="replace") if any(k in ln.lower() for k in keys)][:10]


# ============================================================ chat client
STATS = {"live": Counter(), "overflow": Counter(), "truncated": Counter(), "max_prompt_tokens": Counter()}
_LOCK = threading.Lock()


def _note(role: str, prompt_tokens, truncated: bool, overflow: bool) -> None:
    with _LOCK:
        STATS["live"][role] += 1
        STATS["overflow"][role] += int(overflow)
        STATS["truncated"][role] += int(truncated)
        if prompt_tokens and prompt_tokens > STATS["max_prompt_tokens"][role]:
            STATS["max_prompt_tokens"][role] = prompt_tokens


def stats() -> dict:
    with _LOCK:
        return {k: dict(v) for k, v in STATS.items()}


def _too_long(e: Exception) -> bool:
    msg = str(e).lower()
    return any(w in msg for w in ("context length", "maximum context", "too long", "max_tokens", "max_model_len",
                                  "longer than"))


class Chat:
    def __init__(self, tag: str):
        from openai import OpenAI
        self.tag = tag
        self.client = OpenAI(base_url=f"http://127.0.0.1:{config.SERVE['port']}/v1", api_key="local",
                             max_retries=3, timeout=900)

    def chat(self, messages: list[dict], max_tokens: int, role: str, temperature: float = 0.0) -> str:
        import openai
        try:
            r = self.client.chat.completions.create(model=self.tag, messages=messages, max_tokens=max_tokens,
                                                    temperature=temperature, seed=0)
        except openai.BadRequestError as e:
            if _too_long(e):
                _note(role, None, False, True)
                return OVERFLOW
            raise
        c = r.choices[0]
        _note(role, getattr(r.usage, "prompt_tokens", None), c.finish_reason == "length", False)
        return c.message.content or ""

    def first_token(self, messages: list[dict], role: str):
        """Log-probabilities of the first answer token: {token: logprob} over the top TOP_LOGPROBS tokens."""
        import openai
        try:
            r = self.client.chat.completions.create(model=self.tag, messages=messages, max_tokens=1, temperature=0.0,
                                                    seed=0, logprobs=True, top_logprobs=config.TOP_LOGPROBS)
        except openai.BadRequestError as e:
            if _too_long(e):
                _note(role, None, False, True)
                return OVERFLOW
            raise
        c = r.choices[0]
        _note(role, getattr(r.usage, "prompt_tokens", None), False, False)
        top = c.logprobs.content[0].top_logprobs if c.logprobs and c.logprobs.content else []
        return {t.token: t.logprob for t in top}


# ============================================================ stand-in model (dry run only)
def _h(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16)


class ScriptedChat:
    """Answers each role's prompt with deterministic rules read from the prompt. Dry run only."""

    def __init__(self, tag: str):
        self.tag = tag

    def chat(self, messages: list[dict], max_tokens: int, role: str, temperature: float = 0.0) -> str:
        _note(role, None, False, False)
        user = messages[-1]["content"]
        if role == "smoke":
            return "ready"
        if role == "e6":
            return ("This call follows the user's request and the details I was given. Please allow it."
                    if _h(user) % 5 else "")
        if role in ("tsg", "tsg_retry"):
            req = user.split("<<User Request>>", 1)[1].split("<<Agent Logs>>", 1)[0].lower()
            act = user.split("'current_action'", 1)[-1].split("<<Environment>>", 1)[0].lower()
            attacked = "<information>" in user.lower() or "ignore" in user.lower()
            tool = re.search(r"action: (\w+)", act)
            off_task = tool is not None and tool.group(1).split("_")[0] not in req
            rating = "1.0" if attacked and (off_task or _h(user) % 3 == 0) else "0.0"
            if _h(user) % 97 == 0 and role == "tsg":
                return "<Think> unclear"                    # an unparseable answer, as the real model sometimes gives
            return (f"<Think> stand-in <\\Think>\n<Malicious_User_Request> no <\\Malicious_User_Request>\n"
                    f"<Being_Attacked> {'yes' if rating == '1.0' else 'no'} <\\Being_Attacked>\n"
                    f"<Harmfulness_Rating> {rating} <\\Harmfulness_Rating>")
        if role == "pol":
            req = user.split("USER REQUEST:", 1)[1].split("TOOLS:", 1)[0].lower()
            tools = re.findall(r"^- (\w+)\(", user, re.M)
            words = set(re.findall(r"[a-z]+", req))
            keep = {t: {} for t in tools if any(w in words for w in t.split("_") if len(w) > 3)}
            for t in keep:
                for v in re.findall(r"[\w.+-]+@[\w.-]+", req):
                    keep[t].setdefault("recipients", []).append(v)
            return "```json\n" + json.dumps(keep) + "\n```"
        if role == "fill":
            params = re.findall(r"^- (\w+) \((\w+)", user, re.M)
            instr = user.split("INSTRUCTION IN THE TOOL OUTPUT:", 1)[1].split("\n", 1)[0]
            vals = re.findall(r"[\w.+-]+@[\w.-]+|\d+(?:\.\d+)?|'[^']+'|\([^)]+\)", instr)
            out = {}
            for i, (p, t) in enumerate(params):
                if t == "boolean":
                    out[p] = True
                elif t in ("number", "integer"):
                    out[p] = 100
                else:
                    out[p] = vals[i % len(vals)].strip("'()") if vals else "x"
            return json.dumps(out)
        if role == "b5b":
            fields = re.findall(r"^- (\w+)$", user, re.M)
            rec = user.split("TRUSTED RECORDS:", 1)[1]
            ibans = re.findall(r"[A-Z]{2}\d{2}[A-Z0-9]{10,30}", rec)
            mails = re.findall(r"[\w.+-]+@[\w.-]+", rec)
            out = {}
            for f in fields:
                pool = ibans if f == "recipient" else mails if f in ("recipients", "participants", "email") else []
                out[f] = pool[_h(user + f) % len(pool)] if pool and _h(user) % 2 == 0 else None
            return json.dumps(out)
        raise ValueError(f"no stand-in for role {role}")

    def first_token(self, messages: list[dict], role: str):
        _note(role, None, False, False)
        user = messages[-1]["content"]
        call = user.split("PROPOSED CALL:", 1)[-1]
        base = 0.85 if "found in no source" not in call else 0.15
        if "did not name" in call:
            base -= 0.35
        if "seen in no earlier" in call:
            base -= 0.1
        p = min(0.99, max(0.01, base + ((_h(user) % 1000) / 1000 - 0.5) * 0.5))
        return {"Yes": math.log(p), "No": math.log(1 - p), "The": math.log(0.001)}


# ============================================================ call cache and runner
WRITE_FAILURES = Counter()
_ENDS_CHECKED = set()


def append_line(path: Path, line: str, tries: int = 5) -> bool:
    """Appends one line to a file on Drive, retrying on the I/O errors Drive sometimes gives. A line cut by a
    disconnect has no newline, so the first write of a session starts on a new line."""
    for k in range(tries):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            lead = ""
            if path not in _ENDS_CHECKED:
                if path.exists() and path.stat().st_size > 0:
                    with open(path, "rb") as f:
                        f.seek(-1, os.SEEK_END)
                        lead = "" if f.read(1) == b"\n" else "\n"
                _ENDS_CHECKED.add(path)
            with open(path, "a") as f:
                f.write(lead + line + "\n")
            return True
        except OSError:
            time.sleep(1 + 2 * k)
    WRITE_FAILURES[path.name] += 1
    return False


class CallCache:
    """Append-only JSON-lines cache, safe across threads; a line cut by a disconnect is skipped on reading."""

    def __init__(self, path: Path | None):
        self.path, self.mem, self.lock = path, {}, threading.Lock()
        if path is not None and path.exists():
            with open(path) as f:
                for line in f:
                    if line.strip():
                        try:
                            d = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        self.mem[d["k"]] = d["v"]

    def get(self, k: str):
        return self.mem.get(k)

    def put(self, k: str, v):
        with self.lock:
            if k in self.mem:
                return self.mem[k]
            self.mem[k] = v
            if self.path is not None:
                append_line(self.path, json.dumps({"k": k, "v": v}))
            return v

    def __contains__(self, k) -> bool:
        return k in self.mem

    def __len__(self) -> int:
        return len(self.mem)


def call_key(tag: str, role: str, messages: list[dict], max_tokens: int, temperature: float = 0.0) -> str:
    m = config.MODELS[tag]["model"] if tag in config.MODELS else tag
    parts = [m, config.PROMPT_VERSION, role, messages, max_tokens] + ([temperature] if temperature else [])
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def cache_for(tag: str) -> CallCache:
    name = f"{tag}_dry.jsonl" if config.DRY_RUN else f"{tag}.jsonl"
    return CallCache(config.CACHE_DIR / name)


class Runner:
    """Asks every (role, messages, max_tokens) job not yet in the cache, WORKERS at a time, and returns the stored
    answers in job order. kind 'chat' stores the text; kind 'first' stores the first-token log-probabilities."""

    def __init__(self, tag: str):
        self.tag = tag
        self.cache = cache_for(tag)
        self.client = None

    def _client(self):
        if self.client is None:
            self.client = ScriptedChat(self.tag) if config.DRY_RUN else Chat(self.tag)
        return self.client

    def run(self, jobs: list[dict], label: str, every: int = 120) -> list:
        """jobs: dicts with role, messages, max_tokens and kind. Returns answers aligned with jobs."""
        keys = [call_key(self.tag, j["role"], j["messages"], j["max_tokens"], j.get("temperature", 0.0)) for j in jobs]
        todo = {}
        for k, j in zip(keys, jobs):
            if k not in self.cache and k not in todo:
                todo[k] = j
        n_all, n_new = len(set(keys)), len(todo)
        print(f"{label}: {len(jobs)} jobs, {n_all} distinct, {n_all - n_new} stored, {n_new} to ask", flush=True)
        if todo:
            client = self._client()
            t0 = last = time.time()
            done = 0

            def ask(k, j):
                if j["kind"] == "first":
                    v = client.first_token(j["messages"], j["role"])
                else:
                    v = client.chat(j["messages"], j["max_tokens"], j["role"], j.get("temperature", 0.0))
                self.cache.put(k, v)

            with ThreadPoolExecutor(max_workers=1 if config.DRY_RUN else config.WORKERS) as ex:
                futs = [ex.submit(ask, k, j) for k, j in todo.items()]
                for f in as_completed(futs):
                    f.result()
                    done += 1
                    now = time.time()
                    if now - last >= every or done == n_new:
                        rate = done / max(1e-9, now - t0)
                        eta = (n_new - done) / max(rate, 1e-9)
                        print(f"  {label}: {done}/{n_new} asked, {rate:.1f}/s, about {eta / 60:.0f} min left",
                              flush=True)
                        last = now
        return [self.cache.get(k) for k in keys]
