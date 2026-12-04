"""One release, served (docs/deploy.md): the engine its gate measured, behind Modal's proxy auth.

    ARC_RELEASE_FILE=runs/<rid>/releases/<id>/release.json ARC_RESIN_SRC=<checkout at its engine commit> \\
    ARC_JOB_GPU=H200:1 modal deploy -m infra.launcher.serve_app        (arc.release.modal_deploy runs this)

The image is the `resin` job's (resin_app's builder over the release's engine source), so the served bytes are the
measured ones. The worker is resin_worker.py in serve mode: no fidelity, accuracy or profiling passes, the model's own
recipe (it stops at end of sequence; the measured server ignored it for the harness), listening for Modal's server.
Its config is the one the gate's job ran (`measured_config` in the release). The app is `arc-<release id>`, so each
release has its own URL.

Auth. It is a Modal Server (`app.server`), which refuses a request without credentials on every path, /health included
(`unauthenticated=False`). It accepts a Modal proxy token (Modal-Key and Modal-Secret headers) or a short-lived token
made from the operator's own Modal login (arc/serving_auth.py); both were checked on 2026-12-03 (docs/live_loop.md).

Size. The release's serving.min_containers, serving.max_containers and serving.scaledown_s when it names them (the
launch endpoint's releases do: launch.py), else ARC_SERVE_MIN and ARC_SERVE_MAX from the deployer's environment (0 and
1 by default: it stops when idle, and one GPU lease covers it) and a 15-minute idle window.

Traffic recording (lane L1, docs/telemetry_schema.md) is on: one folder per engine line, /telemetry/<line> on the
volume arc-resin-telemetry; RESIN_SETTINGS_ID and RESIN_ENGINE_COMMIT name the release in every record. Two settings,
read from the deployer's environment: RESIN_TELEMETRY=0 turns recording off, and ARC_TELEMETRY_SALT_SECRET names a
Modal secret holding RESIN_TELEMETRY_SALT (hashes then compare across restarts). The salt is never in the image.
Content recording (RESIN_TELEMETRY_CONTENT) is not passed through. A record file is closed every
ARC_TELEMETRY_ROTATE_S seconds (60 here; the engine's own default is 300), so a reader gets complete files soon.

The launch endpoint (ARC_SERVE_GATEWAY=1 in the deployer's environment; infra/launcher/launch.py deploys it): the
per-key front door infra/launcher/gateway.py takes the served port and the engine moves to loopback. Modal's proxy
auth is off for that app (unauthenticated=True) because every path but /health and /v1/pricing needs one of the
endpoint's own keys (sha256 in the modal.Dict `arc-launch-keys`); the door opens only once the engine's /health
answers. Usage records go to /gateway/usage/<container>.jsonl on the volume `arc-launch-gateway`, committed every 15 s
and at exit. ARC_SERVE_PRICE (JSON, gateway.cost_card) is the cost card it serves; the owner's price, when set
(modal.Dict `arc-launch-price`, launch.py `price-set`), is read once a minute and is what requests are charged at.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

if modal.is_local():
    _REL = json.loads(Path(os.environ["ARC_RELEASE_FILE"]).read_text())
    _CONF = {k: _REL[k] for k in ("version", "model", "resin_model", "checkpoint_revision", "engine_commit",
                                  "measured_config", "line")}
    # Decided here and baked in, not read again in the container: Modal refuses to start a container whose volumes
    # and secrets differ from the deployed ones.
    _CONF["telemetry"] = os.environ.get("RESIN_TELEMETRY", "1") != "0"
    _CONF["salt_secret"] = os.environ.get("ARC_TELEMETRY_SALT_SECRET") or None
    _CONF["rotate_s"] = int(os.environ.get("ARC_TELEMETRY_ROTATE_S") or 60)
    _size = _REL.get("serving") or {}  # the release's own size (launch.py: warm when launchable, else idle-short)
    _CONF["min_containers"] = int(_size["min_containers"] if "min_containers" in _size
                                  else os.environ.get("ARC_SERVE_MIN") or 0)
    _CONF["max_containers"] = int(_size["max_containers"] if "max_containers" in _size
                                  else os.environ.get("ARC_SERVE_MAX") or 1)
    _CONF["scaledown_s"] = int(_size.get("scaledown_s") or 15 * 60)
    if os.environ.get("ARC_SERVE_NO_WAKE") == "1":  # a no-wake deploy (launch.py deploy_only): nothing warm, whatever
        _CONF["min_containers"] = 0                  # the release says (a warm one started a container with no lease)
    _CONF["gateway"] = os.environ.get("ARC_SERVE_GATEWAY") == "1"
    _CONF["public_url"] = os.environ.get("ARC_SERVE_PUBLIC_URL") or None  # the stable URL, for the landing page's links
    _CONF["price"] = json.loads(os.environ["ARC_SERVE_PRICE"]) if _CONF["gateway"] else None
    _CONF["launchable"] = _REL.get("launchable")
    # the app's name: the release's own (arc-<release id>, a private test), or a launch's stable name per model
    # (ARC_SERVE_APP, launch.py roll_out: its URL never changes; a redeploy under it moves traffic once the new version
    # is up and lets requests in flight finish on the old one)
    _CONF["app"] = (os.environ.get("ARC_SERVE_APP") or f"arc-{_CONF['version']}")[:63]
    os.environ["ARC_JOB_APP"] = _CONF["app"]  # resin_app names its own app from this
else:
    _CONF = json.loads(os.environ["ARC_RELEASE_CONF"])

from infra.launcher import resin_app as R  # noqa: E402  (the measured image, volumes and paths)

APP = _CONF.get("app") or f"arc-{_CONF['version']}"[:63]
READY_S = 3600  # Modal waits this long for the port: weights, graph capture and warm-up on a cold start
STOP_S = 60  # a stopped container has this long to drain and to close its record files
app = modal.App(APP)
TELEMETRY = "/telemetry"
VOLUMES = dict(R.VOLUMES)
SECRETS = []
GATEWAY_DIR, ENGINE_PORT = "/gateway", 18101  # gateway on: the engine listens on loopback at ENGINE_PORT
GATEWAY_VOLUME, KEYS_DICT, PRICE_DICT = "arc-launch-gateway", "arc-launch-keys", "arc-launch-price"
LIMITS_DICT = "arc-launch-limits"  # per-key counts behind the limits (gateway.Limits): a restart goes on from them
POOL_READ_S = 15.0  # how often the router reads its replica pool (autoscale.POOL_READ_S)
CANARY_READ_S = 60.0  # how often the door reads its canary's config (launch.py waits longer before stopping a canary)
PUBLIC_BEHIND_KEYS = bool(_CONF.get("gateway"))  # Modal's own auth off only with the key door on (gateway.py)
if _CONF.get("gateway"):
    VOLUMES[GATEWAY_DIR] = modal.Volume.from_name(GATEWAY_VOLUME, create_if_missing=True, version=2)
if _CONF["telemetry"]:
    VOLUMES[TELEMETRY] = modal.Volume.from_name("arc-resin-telemetry", create_if_missing=True, version=2)
    if _CONF["salt_secret"]:
        SECRETS = [modal.Secret.from_name(_CONF["salt_secret"], required_keys=["RESIN_TELEMETRY_SALT"])]
# The release's identity reaches the container as an environment variable of the server, not of the image: the image
# mounts local files last, and Modal refuses a build step after those.
ENV = {"ARC_RELEASE_CONF": json.dumps(_CONF, sort_keys=True)}


def host_tier_mib(conf: dict) -> int:
    """The host prefix tier the release's measured config pins (prefix_cache_storage_gb), in MiB: the container is asked
    for it on top of its usual memory, as the scored load's container was (resin_app.MEMORY, job.py)."""
    return int(float((conf.get("measured_config") or {}).get("prefix_cache_storage_gb") or 0) * 1024)


MEMORY = (65536 * R.NGPU + host_tier_mib(_CONF), 196608 * R.NGPU + host_tier_mib(_CONF))


def container_memory() -> dict:
    """The memory this container may use, from the kernel's own files (cgroup v2, else v1), in GB."""
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = Path(path).read_text().strip()
        except OSError:
            continue
        return {"limit_gb": None if raw == "max" else round(int(raw) / 2**30, 1), "source": path}
    return {"limit_gb": None, "source": None}


def worker_config(conf: dict, checkpoint: str, work: str) -> tuple[dict, dict]:
    """(worker config, environment) for resin_worker.py in serve mode, from a release's measured config."""
    measured = dict(conf["measured_config"])
    env = {str(k): str(v) for k, v in (measured.pop("env", None) or {}).items()}
    gw = bool(conf.get("gateway"))
    cfg = {"model": conf["resin_model"], "checkpoint": checkpoint, "engine": measured,
           "port": ENGINE_PORT if gw else R.PORT, "host": "127.0.0.1" if gw else "0.0.0.0", "serve_only": True, "lib": R.LIB, "status": f"{work}/status.json",
           "result": f"{work}/result.json", "oracle_dir": None, "gsm8k": {}, "profile": False, "k": 20,
           "flags": dict(env)}  # the engine reads back each measured switch as this process has it
    env.update(RESIN_SETTINGS_ID=conf["version"], RESIN_ENGINE_COMMIT=conf["engine_commit"])
    if conf["telemetry"]:  # one folder per line: L2 reads one folder and tells releases apart by settings id
        env.update(RESIN_TELEMETRY="1", RESIN_TELEMETRY_DIR=f"{TELEMETRY}/{conf['line']}",
                   RESIN_TELEMETRY_ROTATE_S=str(conf.get("rotate_s", 60)))
    else:
        env.update(RESIN_TELEMETRY="0")
    return cfg, env


@app.server(image=R.image, env=ENV, gpu=R.GPU, cpu=8.0 * R.NGPU, memory=MEMORY, name="engine",
            port=R.PORT, unauthenticated=PUBLIC_BEHIND_KEYS, startup_timeout=READY_S, exit_grace_period=STOP_S,
            scaledown_window=_CONF.get("scaledown_s") or 15 * 60, min_containers=_CONF.get("min_containers") or None,
            max_containers=_CONF.get("max_containers") or 1, target_concurrency=64, routing_region="us-east",
            volumes=VOLUMES, secrets=SECRETS)
class Engine:
    @modal.enter()
    def start(self) -> None:
        import sys
        sys.path.insert(0, f"{R.LIVE}/resin_deploy")
        from deploy.jit_cache import ensure_kernel_cache_dirs, install_flashinfer_hash_cache, scope_host_object_caches

        scope_host_object_caches(R.KERNEL_MOUNT)
        ensure_kernel_cache_dirs()
        install_flashinfer_hash_cache()
        work = self.work = "/tmp/release"
        os.makedirs(work, exist_ok=True)
        cfg, env = worker_config(_CONF, R._snapshot(_CONF["model"], _CONF["checkpoint_revision"]), work)
        Path(f"{work}/worker.json").write_text(json.dumps(cfg))
        # its output is the container's own (`modal app logs arc-<release id>` shows it)
        self.worker = subprocess.Popen(
            [R.VENV_PY, f"{R.LIB}/resin_worker.py", "--config", f"{work}/worker.json"],
            env={**os.environ, **env, "PYTHONPATH": os.environ.get("PYTHONPATH", "") + f":{R.LIB}"}, cwd="/tmp",
            start_new_session=True)
        print(f"[serve] {APP}: worker started", flush=True)
        if _CONF.get("gateway"):
            self._gateway()

    def _gateway(self) -> None:
        """The per-key front door on the served port, opened once the engine answers; the usage volume committed."""
        import sys
        import threading
        import time
        sys.path.insert(0, R.LIB)
        import gateway as G

        keys = modal.Dict.from_name(KEYS_DICT, create_if_missing=True)
        vol = VOLUMES[GATEWAY_DIR]
        container = os.environ.get("MODAL_TASK_ID") or os.uname().nodename
        meter = G.Meter(f"{GATEWAY_DIR}/usage/{container}.jsonl")
        text_log = G.TextLog(f"{GATEWAY_DIR}/text/{container}.jsonl")  # only keys that opted in (launch keys capture)
        info = {"model": _CONF["model"], "version": _CONF["version"], "engine_commit": _CONF["engine_commit"]}
        prices = modal.Dict.from_name(PRICE_DICT, create_if_missing=True)
        seen = {"t": 0.0, "price": None}

        def card() -> dict:  # the cost card (a live one for this release when recorded), with the owner's price now
            if time.time() - seen["t"] > 60:
                try:
                    seen["price"], seen["card"] = prices.get("price"), prices.get(f"card:{_CONF['version']}")
                except Exception:  # noqa: BLE001 - the last read stands
                    pass
                seen["t"] = time.time()
            return {**(seen.get("card") or _CONF["price"]), "price": seen["price"] or _CONF["price"].get("price")}
        status = {"t": 0.0, "value": None}
        canary = {"t": 0.0, "value": None}

        pool = {"t": 0.0, "value": None}

        def pool_conf() -> list | None:  # this app's other replicas (launch.py scale_up/scale_down), read every 15 s
            if time.time() - pool["t"] > POOL_READ_S:
                try:
                    pool["value"] = prices.get(f"replicas:{APP}")
                except Exception:  # noqa: BLE001 - the last read stands
                    pass
                pool["t"] = time.time()
            return pool["value"]

        def canary_conf() -> dict | None:  # a canary of this app (launch.py canary), read once a minute
            if time.time() - canary["t"] > CANARY_READ_S:
                try:
                    canary["value"] = prices.get(f"canary:{APP}")
                except Exception:  # noqa: BLE001 - the last read stands
                    pass
                canary["t"] = time.time()
            return canary["value"]

        def health_info() -> dict:  # the release's launch status as recorded now (launch.py mark), read once a minute
            if time.time() - status["t"] > 60:
                try:
                    status["value"] = prices.get(f"status:{_CONF['version']}")
                except Exception:  # noqa: BLE001 - the last status read stands
                    pass
                status["t"] = time.time()
            return {**info, **(status["value"] or {"launch_candidate": _CONF.get("launchable")}), "engine": engine_read(),
                    "replicas": [{k: r.get(k) for k in ("name", "version", "cold_start_s", "since", "draining")}
                                 for r in (pool_conf() or []) if isinstance(r, dict)]}

        def engine_read() -> dict:  # what the engine itself reads back (resin_worker read_back, the host tier's counters)
            try:
                r = json.loads(Path(f"{self.work}/result.json").read_text())
            except (OSError, ValueError):
                r = {}
            return {"read_back": r.get("read_back"), "host_tier": r.get("host_tier"), "ready_s": r.get("ready_s"),
                    "container_memory": container_memory(), "asked_memory_mib": list(MEMORY)}
        self.limits = G.Limits(modal.Dict.from_name(LIMITS_DICT, create_if_missing=True))
        self.limits.run_flusher()
        gw = G.Gateway(("127.0.0.1", ENGINE_PORT), G.Keys(keys.get), meter, card, health_info,
                       public_url=_CONF.get("public_url"), limits=self.limits, canary=canary_conf, pool=pool_conf,
                       text_log=text_log)
        self.volume = vol

        def door() -> None:
            t0 = time.time()
            while not gw.engine_ok():
                if self.worker.poll() is not None or time.time() - t0 > READY_S:
                    print(f"[serve] {APP}: engine never answered; the door stays shut", flush=True)
                    return
                time.sleep(2)
            print(f"[serve] {APP}: engine up after {time.time() - t0:.0f} s; gateway on :{R.PORT}", flush=True)
            gw.server("0.0.0.0", R.PORT).serve_forever()

        def commit() -> None:
            while True:
                time.sleep(15)
                try:
                    vol.commit()
                except Exception as e:  # noqa: BLE001 - the next commit carries the records
                    print(f"[serve] usage commit failed: {type(e).__name__}: {e}", flush=True)
        threading.Thread(target=door, daemon=True).start()
        threading.Thread(target=commit, daemon=True).start()

    @modal.exit()
    def stop(self) -> None:
        """SIGTERM drains the engine and closes its record files; without it the last ones stay half-written."""
        self.worker.terminate()
        try:
            self.worker.wait(STOP_S - 10)
        except subprocess.TimeoutExpired:
            self.worker.kill()
        if getattr(self, "limits", None) is not None:  # the last per-key counts
            try:
                self.limits.flush()
            except Exception:  # noqa: BLE001
                pass
        if getattr(self, "volume", None) is not None:  # the last usage records
            try:
                self.volume.commit()
            except Exception:  # noqa: BLE001
                pass
