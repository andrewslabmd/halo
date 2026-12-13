"""Collect direct provider responses with durable receipts and a shared per-model spending cap."""

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import batched, islice
from uuid import uuid4

import httpx

from .eval_data import iter_inputs, png_data
from .eval_records import read_records, save_json
from .evaluate import ANSWER_TOKENS

# Standard input/output prices in microdollars per token.
RATES = {"opus": (4, 20), "astra": (10, 50)}


def endpoint(name):
    if name == "opus":
        return "https://api.anthropic.com/v1/messages", "/count_tokens", {
            "x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
        }
    return "https://api.openai.com/v1/responses", "/input_tokens", {
        "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
    }


def payload(name, model, messages, image):
    png = png_data(image)
    chat = []
    data = {"model": model}
    for message in messages:
        content = []
        if name == "opus" and message["role"] == "system":
            data["system"] = message["content"]
            continue
        for part in message["content"]:
            if part["type"] == "text":
                content.append({"type": "text" if name == "opus" else "input_text", "text": part["text"]})
            elif name == "opus":
                content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}})
            else:
                content.append({"type": "input_image", "image_url": "data:image/png;base64," + png})
        chat.append({"role": message["role"], "content": content})
    if name == "opus":
        return data | {"messages": chat}, {"max_tokens": ANSWER_TOKENS, "output_config": {"effort": "low"}}
    return data | {"input": chat}, {"max_output_tokens": ANSWER_TOKENS, "reasoning": {"effort": "low"}, "store": False}


def parse_response(name, response):
    usage = response["usage"]
    if name == "opus":
        parts = response["content"]
        stop = response["stop_reason"]
        truncated, refusal = stop == "max_tokens", stop == "refusal"
    else:
        if response["status"] not in ("completed", "incomplete"):
            raise ValueError("Provider did not produce a completed or limited response")
        parts = [part for item in response["output"] if item["type"] == "message" for part in item["content"]]
        stop = (response.get("incomplete_details") or {}).get("reason") or response["status"]
        truncated = stop == "max_output_tokens"
        refusal = stop == "content_filter" or any(p["type"] == "refusal" for p in parts)
    raw = "".join(p["text"] for p in parts if p["type"] in ("text", "output_text"))
    return {"raw": raw, "stop": stop, "refusal": refusal, "truncated": truncated,
            "response_id": response["id"], "served_model": response["model"], "usage": usage,
            "input_tokens": usage["input_tokens"], "generated_tokens": usage["output_tokens"]}


def append(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


class Spend:
    """Retain worst-case charges for requests whose billing status is unknown after an interruption."""

    def __init__(self, output, budget):
        self.lock = threading.Lock()
        self.limit = int(budget * 1_000_000)
        self.ledger = output / "charges.jsonl"
        self.charges = {}
        if self.ledger.exists():
            for line in self.ledger.read_text().splitlines():
                entry = json.loads(line)
                self.charges[entry["attempt"]] = entry["microdollars"]

    def charge(self, key, amount, attempt=None):
        with self.lock:
            if not attempt and sum(self.charges.values()) + amount > self.limit:
                raise RuntimeError("API budget reached. Incomplete answers retained.")
            attempt = attempt or uuid4().hex
            append(self.ledger, {"id": key, "attempt": attempt, "microdollars": amount})
            self.charges[attempt] = amount
            return attempt


def collect_api(args, release, assets, keys):
    model = json.loads((args.output / "run.json").read_text())["model"]
    name = args.model
    endpoint_url, count_path, headers = endpoint(name)
    output = args.output / "predictions.jsonl"
    saved = [json.loads(line)["id"] for line in output.read_text().splitlines()] if output.exists() else []
    if saved:
        read_records(output, saved)
    if not set(saved) <= set(keys):
        raise ValueError("Saved answers extend beyond this stage")
    missing = set(keys) - set(saved)
    pricing = Spend(args.output, args.budget)
    input_rate, output_rate = RATES[name]
    started = time.monotonic()

    def one(task):
        key, messages, image = task
        data, settings = payload(name, model, messages, image)
        for retry in range(3):
            try:
                count = client.post(endpoint_url + count_path, json=data)
                count.raise_for_status()
                reserve = input_rate * (count.json()["input_tokens"] + 128) + output_rate * ANSWER_TOKENS
                attempt = pricing.charge(key, reserve)
                response = client.post(endpoint_url, json=data | settings)
                if 400 <= response.status_code < 500:
                    pricing.charge(key, 0, attempt)
                response.raise_for_status()
                record = parse_response(name, response.json())
                cost = record["input_tokens"] * input_rate + record["generated_tokens"] * output_rate
                with pricing.lock:
                    append(output, record | {"id": key, "attempt": attempt, "microdollars": cost})
                pricing.charge(key, cost, attempt)
                return
            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                with pricing.lock:
                    append(args.output / "errors.jsonl", {"id": key, "status": status, "exception": type(exc).__name__})
                if retry == 2 or (status and status < 500 and status != 429):
                    raise
                time.sleep(2 ** (retry + 1))

    jobs = ((row["id"], messages, image) for row, (messages, image) in
            zip(release["rows"], iter_inputs(release, assets), strict=True) if row["id"] in missing)
    with httpx.Client(headers=headers, timeout=180) as client, ThreadPoolExecutor(max_workers=4) as pool:
        for batch in batched(islice(jobs, len(missing)), 4):
            list(pool.map(one, batch))
    records = read_records(output, keys)
    cost = sum(r["microdollars"] for r in records.values()) / 1_000_000
    summary = {"stage": args.stage, "count": len(keys), "seconds": time.monotonic() - started,
               "input_tokens": sum(r["input_tokens"] for r in records.values()),
               "output_tokens": sum(r["generated_tokens"] for r in records.values()),
               "reasoning_tokens": sum(r["usage"].get("output_tokens_details", {}).get("reasoning_tokens", 0)
                                       for r in records.values()) if name == "astra" else None,
               "truncated": sum(r["truncated"] for r in records.values()),
               "refusals": sum(r["refusal"] for r in records.values()),
               "nominal_usd": cost, "reserved_usd": sum(pricing.charges.values()) / 1_000_000,
               "projected_full_usd": cost * len(release["rows"]) / len(records)}
    save_json(args.output / (args.stage + ".json"), summary)
    return summary
