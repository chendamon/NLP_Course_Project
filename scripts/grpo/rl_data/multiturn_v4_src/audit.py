"""Replay every target with the v4 simulator and official local Qwen FC handler."""

import sys, hashlib, json, copy, os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from environment import (
    V3,
    parser,
    key,
    ROOT,
    SRC,
    V2,
    DATA,
    MODEL,
    Session,
    show,
    msg,
    system,
    single_score,
)
from protocol import parse_output, VERSION
from build_v4 import bucket
import jsonschema

os.environ["TOKENIZERS_PARALLELISM"] = "false"
from transformers import AutoTokenizer

repo = ROOT / "gorilla/berkeley-function-call-leaderboard"
sys.path.insert(0, str(repo))
from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def load():
    global handler, tok
    handler = object.__new__(QwenFCHandler)
    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)


def audit(pair):
    t, r = pair
    counts = Counter()
    max_input = 0
    initial = None

    def one(messages, tools, text):
        nonlocal max_input, initial
        prompt = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        assert prompt == handler._format_prompt(messages[1:], tools), t["id"]
        n = len(tok.encode(prompt, add_special_tokens=False))
        assert n <= 12288 and len(tok.encode(text, add_special_tokens=False)) + 1 <= 1024, (t["id"], n)
        if initial is None and t["kind"] == "multi":
            initial = n
        max_input = max(max_input, n)
        kind, v = parse_output(text)
        assert kind != "invalid", t["id"]
        calls = v if kind == "call" else []
        assert handler._extract_tool_calls(text) == calls, t["id"]
        if calls:
            assert handler.decode_ast(text, "Python", True) == [
                {u["name"]: u["arguments"]} for u in calls
            ]
            assert len(handler.decode_execute(text, True)) == len(calls)
        counts["decisions"] += 1
        counts["calls"] += len(calls)

    if t["kind"] == "single":
        text = show(t["calls"]) or t["answer"]
        one([system(t["tools"]), msg("user", t["user"])], t["tools"], text)
        assert single_score(t, text) == (1.0, True, None)
        for c in t["calls"]:
            tool = next(u for u in t["tools"] if u["name"] == c["name"])
            jsonschema.validate(c["arguments"], tool["parameters"])
        if len(t["calls"]) > 1:
            assert not single_score(t, show(t["calls"][:1]))[1]
    else:
        assert len(t["tools"]) == len({s["name"] for s in t["tools"]})
        assert len(t["turns"]) == len(r["turns"]) and 3 <= len(t["turns"]) <= 7
        for alt in [None, *r["alternatives"]]:
            ep = Session(t, tok)
            for j, turn in enumerate(r["turns"]):
                seq = r["alternatives"][alt] if str(j) == alt else turn
                assert len(seq) <= 12 and ep.point == j and not ep.done
                for text in seq:
                    prompt = ep.prompt()
                    one(prompt, ep.tools(), text)
                    ep.respond(text)
                    assert not ep.failure, (
                        t["id"],
                        t["mode"],
                        j,
                        ep.failure,
                        ep.log[-1:] if t["family"] != "long" else "",
                    )
            specs = {x["name"]: x for x in t["tools"]}
            for record in ep.log:
                if "error" not in record["result"]:
                    parser(key(specs[record["call"]["name"]]["response"])).validate(record["result"])
            assert ep.done and ep.success and ep.score() == 1.0 and ep.steps <= 48, (t["id"], ep.score())
            assert ep.errors == 0 and len(ep.log) == t["budget"]
            counts["paths"] += 1
            counts["alternatives"] += int(alt is not None)
            counts["compacted_episodes"] += bool(ep.ctx.compactions)
            if t["family"] in ("long", "dev_history"):
                counts["long_compacted"] += bool(ep.ctx.compactions)
        # Omitting a required turn is not a valid plan.
        ep = Session(t, tok)
        ep.respond("Completed.")
        assert ep.done and not ep.success
    return counts, max_input, initial


def main():
    if not __debug__:
        raise ValueError("Run without -O")
    records = {}
    files = ["report.json"]
    report = json.loads((DATA / "report.json").read_text())
    assert report["splits"]["rl"]["families"] == dict(
        basic=120, chain=240, information=160, tools=120, repair=90, long=80, bridge=300
    )
    with ProcessPoolExecutor(max_workers=16, initializer=load) as pool:
        for split in ["rl", "dev"]:
            files.extend([split + "/tasks.jsonl", split + "/reference.jsonl"])
            rows = list(map(json.loads, (DATA / files[-2]).open()))
            refs = {r["id"]: r for r in map(json.loads, (DATA / files[-1]).open())}
            assert set(refs) == {r["id"] for r in rows if r["kind"] == "multi"}
            assert Counter(map(bucket, rows)) == report["splits"][split]["groups"]
            totals = Counter()
            peak = 0
            lengths = []
            for i, (cs, n, first) in enumerate(
                pool.map(audit, [(t, refs.get(t["id"])) for t in rows], chunksize=4)
            ):
                if first is not None:
                    lengths.append(first)
                totals.update(cs)
                peak = max(peak, n)
                if i % 200 == 199:
                    print(split, i + 1, flush=True)
            from statistics import median

            records[split] = dict(
                totals,
                max_input=peak,
                multi_first_prompt_median=median(lengths),
                multi_first_prompt_max=max(lengths),
            )
            print(split, records[split], flush=True)
    paths = [
        *SRC.glob("*.py"),
        *(V3 / n for n in ["world.py", "scenes.py", "refine.py"]),
        *(V2 / n for n in ["tasks.py", "protocol.py", "context.py"]),
        repo / "bfcl_eval/model_handler/local_inference/qwen_fc.py",
    ]
    result = dict(
        status="passed",
        protocol=VERSION,
        counts=records,
        data_sha256={p: digest(DATA / p) for p in files},
        code_sha256={str(p): digest(p) for p in sorted(paths)},
    )
    tmp = DATA / "protocol_validation.tmp"
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(DATA / "protocol_validation.json")


if __name__ == "__main__":
    main()
