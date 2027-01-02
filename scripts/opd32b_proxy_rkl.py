import os
import asyncio, collections, hashlib, json, sys
from pathlib import Path
from aiohttp import web, ClientSession, ClientTimeout, TCPConnector

JOB_DIR = Path(os.environ.get('PROJECT_ROOT', '.')) / 'experiments/qwen3-lora-sft/opd_32b_rkl/dev_eval'
cfg = json.loads((JOB_DIR / "config.json").read_text())

def save(f, x):
    p = f.with_suffix(f.suffix + ".tmp")
    p.write_text(json.dumps(x, indent=2) + "\n")
    p.replace(f)

async def serve():
    async with ClientSession(
        connector=TCPConnector(limit=600, limit_per_host=128),
        timeout=ClientTimeout(total=2100),
    ) as cli:
        async def route(req):
            j = req.app["job"]
            host = f"http://127.0.0.1:{j['vllm_port']}"
            if (req.method, req.path) == ("GET", "/v1/models"):
                async with cli.get(host + req.path) as r:
                    return web.Response(body=await r.read(), status=r.status, content_type="application/json")
            if (req.method, req.path) != ("POST", "/v1/completions"):
                raise web.HTTPNotFound()
            body = await req.json()
            prompt = body["prompt"]
            state = req.app["stats"]
            suffix = "<|im_start|>assistant\n<think>\n"
            if body["model"] != j["alias"] or not prompt.endswith(suffix) or not (0 < body["max_tokens"] <= 4096):
                state["misroute"] += 1
                save(Path(j["root"]) / "requests.json", dict(state))
                raise web.HTTPBadRequest(text=f"Unexpected model/prompt: {body.get('model')} vs {j['alias']}")
            common = prompt.removesuffix("<think>\n")
            body["seed"] = int(hashlib.sha256(("20261214|" + common).encode()).hexdigest()[:7], 16)
            try:
                async with cli.post(host + req.path, json=body) as r:
                    data = await r.read()
                    if r.status == 200:
                        z = json.loads(data)
                        assert z["model"] == body["model"]
                        state["ok"] += 1
                        state["output_tokens"] += z["usage"]["completion_tokens"]
                    else:
                        state["http_" + str(r.status)] += 1
                    save(Path(j["root"]) / "requests.json", dict(state))
                    return web.Response(body=data, status=r.status, content_type="application/json")
            except Exception:
                state["exception"] += 1
                save(Path(j["root"]) / "requests.json", dict(state))
                raise

        runners = []
        for j in cfg["jobs"]:
            app = web.Application(client_max_size=16 * 1024 ** 2)
            app["job"] = j
            app["stats"] = collections.Counter()
            app.router.add_route("*", "/{path:.*}", route)
            runner = web.AppRunner(app, access_log=None)
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", j["proxy_port"]).start()
            runners.append(runner)
        print("proxy_ready", flush=True)
        await asyncio.Event().wait()

asyncio.run(serve())
