"""
Generate predictions on the AIME24 dataset with a Qwen-8B/Qwen-14B model and save results as JSONL.
Supports Batch Processing to test Memory Offloading.
"""
import argparse
import json
import logging
import os
import time
import re
from dataclasses import dataclass, asdict
from typing import Dict, List
from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig

# copied from kinetics_cost_models/utils.py
MATH_QUERY_TEMPLATE = """
Solve the following math problem efficiently and clearly.  The last line of your response should be of the following format: 'Therefore, the final answer is: $\\boxed{{ANSWER}}$. I hope it is correct' (without quotes) where ANSWER is just the final number or expression that solves the problem. Think step by step before answering.

{Question}{Response}
""".strip()

def apply_chat_template(example, tokenizer, template):
    chat = [
        {"role": "user", "content": template.format(Question=example["query"], Response=example["prediction"])}
    ]
    example["token_length"] = len(tokenizer.apply_chat_template(
        chat, tokenize=True, add_generation_prompt=True
    ))
    prefix = [
        {"role": "user", "content": template.format(Question=example["query"], Response="")}
    ]
    example["prefix_length"] = len(tokenizer.apply_chat_template(
        prefix, tokenize=True, add_generation_prompt=True
    ))
    return example


# LMCache logging capture
@dataclass
class LMCacheEvent:
    size_gb: float
    cost_ms: float


@dataclass
class LMCacheAggregates:
    total_size_gb: float = 0.0
    total_cost_ms: float = 0.0
    num_events: int = 0

    def add(self, size_gb: float, cost_ms: float) -> None:
        self.total_size_gb += size_gb
        self.total_cost_ms += cost_ms
        self.num_events += 1

    @property
    def ms_per_gb(self) -> float:
        if self.total_size_gb == 0:
            return 0.0
        return self.total_cost_ms / self.total_size_gb


lmcache_stats = LMCacheAggregates()
lmcache_events: list[LMCacheEvent] = []
lmcache_stats_request = LMCacheAggregates()
lmcache_events_request: list[LMCacheEvent] = []


class LMCacheLogHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        global lmcache_stats, lmcache_events
        raw = record.getMessage()
        cleaned = re.sub(r"\x1b\[[0-9;]*m", "", raw).lower()
        match = re.search(r"size:\s*([0-9]+(?:\.[0-9]+)?)\s*gb[,\s]+cost[:\s]+([0-9]+(?:\.[0-9]+)?)\s*ms", cleaned, re.IGNORECASE)
        if not match:
            return
        try:
            size_gb = float(match.group(1))
            cost_ms = float(match.group(2))
            lmcache_stats.add(size_gb=size_gb, cost_ms=cost_ms)
            lmcache_events.append(LMCacheEvent(size_gb=size_gb, cost_ms=cost_ms))
            lmcache_stats_request.add(size_gb=size_gb, cost_ms=cost_ms)
            lmcache_events_request.append(LMCacheEvent(size_gb=size_gb, cost_ms=cost_ms))
        except ValueError:
            pass


def attach_lmcache_logger() -> None:
    handler = LMCacheLogHandler()
    handler.setLevel(logging.DEBUG)

    def _ensure(logger: logging.Logger) -> None:
        if not any(isinstance(h, LMCacheLogHandler) for h in logger.handlers):
            logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = True

    _ensure(logging.getLogger("lmcache"))
    for name, logger in logging.Logger.manager.loggerDict.items():
        if not isinstance(logger, logging.Logger):
            continue
        if name == "lmcache" or name.startswith("lmcache."):
            _ensure(logger)


def reset_lmcache_counters_global() -> None:
    global lmcache_stats, lmcache_events
    lmcache_stats = LMCacheAggregates()
    lmcache_events = []

def reset_lmcache_counters_request() -> None:
    global lmcache_stats_request, lmcache_events_request
    lmcache_stats_request = LMCacheAggregates()
    lmcache_events_request = []


def extract_prompt(obj: Dict) -> str:
    key = "problem"
    if key in obj and isinstance(obj[key], str) and obj[key].strip():
        return obj[key].strip()
    return ""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate AIME24 predictions with Qwen-8B (vLLM).")
    p.add_argument("--input", type=str, required=True, help="Path to input JSONL with AIME24 examples.")
    p.add_argument("--output", type=str, required=True, help="Path to write output JSONL results.")
    p.add_argument("--model", type=str, default="Qwen/Qwen3-8B", help="Model name/path for vLLM.")
    
    # NEW ARGUMENT FOR BATCHING
    p.add_argument("--batch-size", type=int, default=1, help="Number of prompts to process in parallel.")

    p.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature.")
    p.add_argument("--top-p", type=float, default=1.0, help="Top-p sampling.")
    p.add_argument("--top-k", type=int, default=0, help="Top-k sampling.")
    p.add_argument("--repetition-penalty", type=float, default=1.05, help="Repetition penalty.")
    p.add_argument("--greedy", action="store_true", help="Force greedy decoding.")
    p.add_argument("--max-model-len", type=int, default=16384, help="Model context window for vLLM.")
    p.add_argument("--limit", type=int, default=0, help="If >0, only process this many examples.")
    p.add_argument("--enable-lmcache", action="store_true", help="Enable LMCache CPU offload.")
    p.add_argument("--cpu-budget-gb", type=float, default=1.0, help="LMCache CPU budget in GB.")
    p.add_argument("--kv-chunk-size", type=int, default=256, help="LMCache chunk size.")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90, help="GPU memory utilization (0-1).")
    return p.parse_args()


def open_llm(model: str, max_model_len: int) -> LLM:
    return LLM(model=model, max_model_len=max_model_len)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    args = parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    logging.info("Loading model %s", args.model)

    kv_cfg = None
    if getattr(args, "enable_lmcache", False):
        logging.info("Enabling LMCache offload: cpu_budget_gb=%s, kv_chunk_size=%s", args.cpu_budget_gb, args.kv_chunk_size)
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        os.environ["LMCACHE_LOCAL_CPU"] = "True"
        os.environ["LMCACHE_MAX_LOCAL_CPU_SIZE"] = str(args.cpu_budget_gb)
        os.environ["LMCACHE_CHUNK_SIZE"] = str(args.kv_chunk_size)
        attach_lmcache_logger()
        kv_cfg = KVTransferConfig(kv_connector="LMCacheConnectorV1", kv_role="kv_both")

    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        kv_transfer_config=kv_cfg,
        gpu_memory_utilization=getattr(args, "gpu_memory_utilization", None),
        enable_prefix_caching=True,
    )
    if getattr(args, "enable_lmcache", False):
        attach_lmcache_logger()
    
    tokenizer = llm.get_tokenizer()

    base_kwargs = {}
    if args.greedy:
        base_kwargs = {"temperature": 0.0, "top_k": 1}
        if args.repetition_penalty and args.repetition_penalty > 1.0:
            base_kwargs["repetition_penalty"] = args.repetition_penalty
    else:
        base_kwargs = {"temperature": args.temperature, "top_p": args.top_p}
        if args.top_k and args.top_k > 0:
            base_kwargs["top_k"] = args.top_k
        if args.repetition_penalty and args.repetition_penalty > 1.0:
            base_kwargs["repetition_penalty"] = args.repetition_penalty

    overall_start = time.perf_counter()
    
    # --- UPDATED BATCH PROCESSING LOOP ---
    
    # 1. Read all lines first
    with open(args.input, "r") as fin:
        lines = fin.readlines()

    if args.limit > 0:
        lines = lines[:args.limit]

    total_examples = len(lines)
    processed_count = 0

    with open(args.output, "w") as fout:
        # Process in chunks of args.batch_size
        for i in range(0, total_examples, args.batch_size):
            chunk_lines = lines[i : i + args.batch_size]
            
            batch_prompts = []
            batch_metadata = [] 
            
            # Prepare batch
            for line in chunk_lines:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                    
                prompt_body = extract_prompt(obj)
                if not prompt_body: continue

                query = MATH_QUERY_TEMPLATE.replace("{Question}", prompt_body).replace("{Response}", "")
                
                prefix_chat = [{"role": "user", "content": query}]
                prefix_length = len(tokenizer.apply_chat_template(prefix_chat, tokenize=True, add_generation_prompt=True))
                
                # Simple check for context limit
                if prefix_length >= args.max_model_len:
                    skip_rec = {
                        "model": args.model, "query": query, "skip_reason": "prefix_exceeds_context",
                        "prefix_length": prefix_length
                    }
                    fout.write(json.dumps(skip_rec) + "\n")
                    continue

                batch_prompts.append(query)
                batch_metadata.append({
                    "obj": obj,
                    "query": query,
                    "prefix_length": prefix_length
                })

            if not batch_prompts:
                continue

            # Set sampling parameters for the batch
            # We use max_model_len to allow vLLM to manage the remaining capacity dynamically
            sampling = SamplingParams(max_tokens=args.max_model_len, **base_kwargs)

            if getattr(args, "enable_lmcache", False):
                reset_lmcache_counters_request()

            # GENERATE BATCH
            t0 = time.perf_counter()
            outputs = llm.generate(batch_prompts, sampling)
            t1 = time.perf_counter()

            # Wait for logs if needed
            if getattr(args, "enable_lmcache", False):
                stable_rounds = 0
                last_events = lmcache_stats_request.num_events
                for _ in range(8):
                    time.sleep(0.01)
                    if lmcache_stats_request.num_events == last_events:
                        stable_rounds += 1
                    else:
                        stable_rounds = 0
                        last_events = lmcache_stats_request.num_events
                    if stable_rounds >= 2: break

            # Process outputs
            for j, out in enumerate(outputs):
                meta = batch_metadata[j]
                text = out.outputs[0].text
                gen_token_len = len(out.outputs[0].token_ids)
                
                choices = []
                if "solution" in meta["obj"]:
                    cleaned_sol = re.sub(r"\\boxed|\\begin\{.*?\}|\\end\{.*?\}", "", meta["obj"]["solution"]).replace("$", "").strip().strip("{} ")
                    if cleaned_sol: choices = [cleaned_sol]
                
                id_val = meta["obj"].get("id")

                rec = {
                    "model": args.model,
                    "query": meta["query"],
                    "prediction": [text],
                    "choices": choices,
                    "prefix_length": meta["prefix_length"],
                    "token_length": gen_token_len,
                    "id": id_val,
                    "latency_s": (t1 - t0), # Batch latency
                    "batch_size": len(batch_prompts),
                    "max_model_len": args.max_model_len,
                }

                if getattr(args, "enable_lmcache", False):
                    # Note: LMCache stats are aggregated for the whole batch
                    req_gb = lmcache_stats_request.total_size_gb
                    req_cost = lmcache_stats_request.total_cost_ms
                    rec["lmcache_offload_gb"] = req_gb
                    rec["lmcache_offload_cost_ms"] = req_cost
                    rec["lmcache_source"] = "logged_batch_aggregate"
                else:
                    rec["lmcache_offload_gb"] = None
                
                fout.write(json.dumps(rec) + "\n")
                processed_count += 1
            
            logging.info(f"Batch processed. Total count: {processed_count}")

    dur = time.perf_counter() - overall_start
    logging.info("Done. Wrote results to %s. Examples processed: %d. Time: %.2fs", args.output, processed_count, dur)


if __name__ == "__main__":
    main()