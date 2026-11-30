"""Preparación y verificación de los pesos fijados para inferencia offline."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from infraestructura import cluster
from infraestructura.inference_offline_protocol import MODEL_ID, REVISION

MODEL_CACHE = "models--" + MODEL_ID.replace("/", "--")
INDEX = "model.safetensors.index.json"
SHARDS = tuple(f"model-{part:05d}-of-00030.safetensors" for part in range(1, 31))
METADATA = ("config.json", "generation_config.json", INDEX, "special_tokens_map.json",
            "tokenizer.json", "tokenizer_config.json")
FILES = METADATA + SHARDS
DEADLINE_SECONDS = 10_800
HUB = "https://huggingface.co"

# Las comprobaciones de contenido y stat se ejecutan con CPython en cada host.
HOST_PROGRAM = r'''
import hashlib
import json
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import socket
import stat
import sys
import tempfile

request = json.load(sys.stdin)
root = Path(request["root"]).resolve()
repo = root / request["model_cache"]
blobs = repo / "blobs"
snapshot = repo / "snapshots" / request["revision"]
records = root / ".ipre-offline" / request["revision"]
transfer = records / "transfer"
receipt_path = records / "receipt.json"
hostname = socket.gethostname().split(".")[0]
identity = {key: request[key] for key in ("node_id", "model_id", "revision",
                                         "tokenizer_id", "tokenizer_revision")}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def checked_layout(paths):
    for path in paths:
        require(path.resolve() == path, "ruta interna redirigida: " + str(path))
        require(not path.exists() or path.is_dir(), "ruta interna no es un directorio: " + str(path))

def observed(path, wanted, allowed, *, do_hash):
    actual = path.resolve(strict=True)
    require(actual in allowed, "ruta inesperada: " + path.name)
    first = actual.stat()
    require(stat.S_ISREG(first.st_mode) and first.st_size == wanted["size_bytes"],
            "tamaño o tipo incorrecto: " + path.name)
    result = {"realpath": str(actual), "device": first.st_dev, "inode": first.st_ino,
              "mtime_ns": first.st_mtime_ns, "ctime_ns": first.st_ctime_ns,
              "size_bytes": first.st_size}
    if do_hash:
        sha256 = hashlib.sha256()
        git = hashlib.sha1(usedforsecurity=False)
        git.update(("blob %d\0" % first.st_size).encode())
        with actual.open("rb") as source:
            for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
                sha256.update(chunk)
                if wanted["hub_algorithm"] == "git-sha1":
                    git.update(chunk)
        sha = sha256.hexdigest()
        hub_oid = sha if wanted["hub_algorithm"] == "lfs-sha256" else git.hexdigest()
        require(hub_oid == wanted["hub_oid"], "contenido incompatible con el Hub: " + path.name)
        require(result == observed(path, wanted, allowed, do_hash=False),
                "archivo cambió durante verificación: " + path.name)
        result["sha256"] = sha
    return result

def fingerprint(files):
    content = {key: value for key, value in identity.items() if key != "node_id"}
    content["files"] = {name: {key: values[key] for key in
                        ("size_bytes", "sha256", "hub_algorithm", "hub_oid")}
                        for name, values in files.items()}
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def verify_snapshot():
    shards = set(request["shards"])
    weight_map = json.loads((snapshot / request["index"]).read_text(encoding="utf-8"))["weight_map"]
    require(isinstance(weight_map, dict) and set(weight_map.values()) == shards,
            "índice Safetensors incompatible")
    require(not {p.name for p in snapshot.iterdir() if p.suffix in {".bin", ".pth", ".pt",
                  ".safetensors", ".gguf"}} - shards, "pesos adicionales en snapshot")

def check():
    require(receipt_path.is_file() and not receipt_path.is_symlink(), "recibo de pesos ausente")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    require(receipt["schema_version"] == 1 and receipt["hostname"] == hostname
            and receipt["snapshot"] == str(snapshot) and
            all(receipt[key] == value for key, value in identity.items()), "identidad de recibo incompatible")
    files = receipt["files"]
    require(set(files) == set(request["files"]), "archivos de recibo incompatibles")
    for name, saved in files.items():
        require(saved["hub_algorithm"] in {"lfs-sha256", "git-sha1"}
                and (name not in request["shards"] or saved["hub_algorithm"] == "lfs-sha256"),
                "algoritmo de Hub incompatible: " + name)
        require(len(saved["sha256"]) == 64 and all(c in "0123456789abcdef" for c in saved["sha256"])
                and len(saved["hub_oid"]) == (64 if saved["hub_algorithm"] == "lfs-sha256" else 40)
                and all(c in "0123456789abcdef" for c in saved["hub_oid"]),
                "hash de recibo incompatible: " + name)
        if saved["hub_algorithm"] == "lfs-sha256":
            require(saved["sha256"] == saved["hub_oid"], "hash LFS incompatible: " + name)
        path = snapshot / name
        current = observed(path, saved, {path, blobs / saved["hub_oid"]},
                           do_hash=name not in request["shards"])
        require(all(saved[key] == value for key, value in current.items()), "archivo cambió: " + name)
    require(receipt["fingerprint_sha256"] == fingerprint(files), "huella de recibo incompatible")
    verify_snapshot()
    return receipt

def preflight(expected):
    pending = set()
    missing_bytes = 0
    for name, wanted in expected.items():
        path = snapshot / name
        blob = blobs / wanted["hub_oid"]
        if path.exists():
            observed(path, wanted, {path, blob}, do_hash=False)
        elif blob.exists() or blob.is_symlink():
            observed(blob, wanted, {blob}, do_hash=False)
        elif wanted["hub_oid"] not in pending:
            pending.add(wanted["hub_oid"])
            staged = transfer / wanted["hub_oid"]
            staged_size = staged.stat().st_size if staged.is_file() and not staged.is_symlink() else 0
            if request["node_id"] == "pegasus":
                partial = staged.with_suffix(".incomplete")
                if partial.is_file() and not partial.is_symlink():
                    staged_size = max(staged_size, partial.stat().st_size)
            missing_bytes += max(0, wanted["size_bytes"] - staged_size)
    require(transfer.stat().st_dev == blobs.stat().st_dev, "transfer y blobs requieren el mismo filesystem")
    free = shutil.disk_usage(transfer).free
    require(free >= missing_bytes, f"disco insuficiente (faltan {missing_bytes} bytes, libres {free})")
    return {"pending": sorted(pending), "missing_bytes": missing_bytes, "free_bytes": free}

def publish(expected):
    files = {}
    for name, wanted in expected.items():
        path = snapshot / name
        blob = blobs / wanted["hub_oid"]
        if not path.exists():
            if not blob.exists():
                staged = transfer / wanted["hub_oid"]
                observed(staged, wanted, {staged}, do_hash=True)
                try:
                    os.link(staged, blob)
                except FileExistsError:
                    pass
                staged.unlink()
            try:
                path.symlink_to(os.path.relpath(blob, snapshot))
            except FileExistsError:
                pass
        current = observed(path, wanted, {path, blob}, do_hash=True)
        files[name] = {**wanted, **current}
    verify_snapshot()
    receipt = {**identity, "schema_version": 1, "hostname": hostname, "snapshot": str(snapshot),
               "verified_utc": datetime.now(timezone.utc).isoformat(), "files": files,
               "fingerprint_sha256": fingerprint(files)}
    with tempfile.NamedTemporaryFile(mode="w", dir=records, prefix=".receipt-",
                                     encoding="utf-8", delete=False) as output:
        json.dump(receipt, output, sort_keys=True)
        output.flush()
        os.fsync(output.fileno())
    os.replace(output.name, receipt_path)
    return receipt

def run():
    require(hostname == request["hostname"], "host observado distinto del inventario")
    checked_layout((repo, blobs, snapshot, records, transfer, transfer / ".rsync-partial"))
    if request["mode"] == "check":
        return check()
    for path in (blobs, snapshot, transfer):
        path.mkdir(parents=True, exist_ok=True)
    if request["mode"] == "preflight":
        return preflight(request["expected"])
    return publish(request["expected"])

try:
    print(json.dumps({"result": run()}))
except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
    print(json.dumps({"error": str(exc)}))
'''


def _cache_root(config):
    model, = config["models"]
    if (model["id"], model["revision"], model["tokenizer_id"], model["tokenizer_revision"]) != (
            MODEL_ID, REVISION, MODEL_ID, REVISION):
        raise ValueError("la preparación requiere el modelo y tokenizer de 70B fijados")
    root = Path(config["paths"]["hf_hub"])
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError("hf_hub debe ser una ruta absoluta")
    return root


def _remaining(deadline, cap=DEADLINE_SECONDS):
    seconds = min(deadline - time.monotonic(), cap)
    if seconds <= 0:
        raise TimeoutError("plazo de preparación/verificación agotado")
    return seconds


def _host_environment():
    return {key: value for key, value in os.environ.items() if key not in {"HF_TOKEN", "HF_TOKEN_PATH"}}


def _call(node, root, mode, deadline, expected=None):
    request = {"root": str(root), "node_id": node["node_id"], "hostname": node["expected_hostname"],
               "model_cache": MODEL_CACHE, "model_id": MODEL_ID, "revision": REVISION, "index": INDEX,
               "tokenizer_id": MODEL_ID, "tokenizer_revision": REVISION, "files": FILES,
               "shards": SHARDS, "mode": mode, "expected": expected}
    command = cluster.ssh_command(node, ["python3", "-B", "-c", HOST_PROGRAM])
    try:
        cap = 25 if mode in {"check", "preflight"} else 7200
        # Acota también el proceso remoto si se pierde la conexión SSH.
        if not node["local"]:
            command[-1] = shlex.join(["timeout", "--kill-after=3", str(_remaining(deadline, cap)),
                                      "python3", "-B", "-c", HOST_PROGRAM])
        result = subprocess.run(command, input=json.dumps(request), text=True,
                                capture_output=True, timeout=_remaining(deadline, cap), check=False,
                                env=_host_environment())
        if result.returncode != 0:
            raise RuntimeError(f"subproceso con salida {result.returncode}")
        response = json.loads(result.stdout)
        if "error" in response:
            raise ValueError(response["error"])
        return response["result"]
    except subprocess.TimeoutExpired:
        raise TimeoutError(f"{node['node_id']} {mode}: plazo agotado") from None
    except (OSError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{node['node_id']} {mode}: {exc}") from None


def read_receipts(inventory, config, deadline):
    """Comprueba identidad, metadatos y stat, sin releer los shards de 141 GB."""
    root = _cache_root(config)
    nodes = cluster.selected_nodes(inventory, "four")
    with ThreadPoolExecutor(max_workers=len(nodes)) as executor:
        work = {node["node_id"]: executor.submit(_call, node, root, "check", deadline) for node in nodes}
        results = {node_id: future.result() for node_id, future in work.items()}
    if len({receipt["fingerprint_sha256"] for receipt in results.values()}) != 1:
        raise ValueError("los nodos tienen huellas de checkpoint distintas")
    return results


class _HubRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("el Hub devolvió una redirección sin HTTPS")
        redirected = super().redirect_request(request, fp, code, msg, headers, newurl)
        if redirected is not None and urlsplit(newurl).netloc != urlsplit(HUB).netloc:
            redirected.remove_header("Authorization")
        return redirected


def _hub_open(url, token, deadline, offset=0):
    headers = {"Authorization": "Bearer " + token, "Accept-Encoding": "identity",
               "User-Agent": "ipre-inference-offline-assets/1"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    return build_opener(_HubRedirect()).open(Request(url, headers=headers),
                                            timeout=_remaining(deadline, 30))


def _token():
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        hf_home = Path(os.environ.get("HF_HOME", Path(os.environ.get(
            "XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface")).expanduser()
        path = Path(os.environ.get("HF_TOKEN_PATH", hf_home / "token")).expanduser()
        try:
            token = path.read_text(encoding="utf-8").strip()
        except OSError:
            pass
    if not re.fullmatch(r"hf_[A-Za-z0-9]+", token):
        raise ValueError("se requiere acceso de lectura al modelo gated mediante autenticación local de HF")
    return token


def _parse_tree(tree):
    expected = {}
    for entry in tree:
        name = entry.get("path")
        if name not in FILES:
            continue
        length = entry.get("size")
        lfs = entry.get("lfs")
        oid = lfs.get("oid") if lfs else entry.get("oid")
        if (entry.get("type") != "file" or name in expected or type(length) is not int or length <= 0
                or (name in SHARDS and not lfs) or (lfs and lfs.get("size") != length)
                or not isinstance(oid, str) or not re.fullmatch(r"[0-9a-f]{%d}" % (64 if lfs else 40), oid)):
            raise ValueError(f"metadatos del Hub incompatibles: {name}")
        expected[name] = {"size_bytes": length, "hub_oid": oid,
                          "hub_algorithm": "lfs-sha256" if lfs else "git-sha1"}
    if set(expected) != set(FILES):
        raise ValueError(f"metadatos del Hub incompletos: {sorted(set(FILES) - set(expected))}")
    return {name: expected[name] for name in FILES}


def _tree(token, deadline):
    try:
        with _hub_open(f"{HUB}/api/models/{MODEL_ID}/tree/{REVISION}", token, deadline) as response:
            body = response.read(1_000_000)
        return _parse_tree(json.loads(body))
    except (OSError, ValueError, http.client.HTTPException) as exc:
        if isinstance(exc, HTTPError):
            raise RuntimeError(f"árbol de revisión del Hub: HTTP {exc.code}") from None
        raise RuntimeError(f"no se pudo validar el árbol del Hub: {type(exc).__name__}") from None


def _download_matches(path, wanted, deadline):
    if wanted["hub_algorithm"] == "lfs-sha256":
        digest = hashlib.sha256()
    else:
        digest = hashlib.sha1(usedforsecurity=False)
        digest.update(f"blob {wanted['size_bytes']}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            _remaining(deadline)
            digest.update(block)
    return digest.hexdigest() == wanted["hub_oid"]


def _download(name, wanted, transfer, token, deadline):
    destination = transfer / wanted["hub_oid"]
    if destination.is_file() and not destination.is_symlink():
        if destination.stat().st_size == wanted["size_bytes"]:
            return
        raise ValueError(f"archivo de transferencia previo incompatible: {name}")
    partial = destination.with_suffix(".incomplete")
    for attempt in range(4):
        try:
            if partial.is_symlink() or destination.is_symlink():
                raise ValueError(f"archivo de transferencia redirigido: {name}")
            offset = partial.stat().st_size if partial.exists() else 0
            total = wanted["size_bytes"]
            if offset > total:
                raise ValueError(f"archivo parcial supera el tamaño esperado: {name}")
            if offset < total:
                url = f"{HUB}/{MODEL_ID}/resolve/{REVISION}/{name}"
                with _hub_open(url, token, deadline, offset) as response:
                    if offset and response.status == 206:
                        if response.headers.get("Content-Range") != f"bytes {offset}-{total - 1}/{total}":
                            raise ValueError(f"rango inesperado del Hub: {name}")
                    elif response.status == 200:
                        offset = 0
                    else:
                        raise ValueError(f"estado de descarga inesperado: {name}")
                    mode = "ab" if offset else "wb"
                    with partial.open(mode) as output:
                        while chunk := response.read(4 * 1024 * 1024):
                            _remaining(deadline)
                            offset += len(chunk)
                            if offset > total:
                                raise ValueError(f"respuesta supera el tamaño esperado: {name}")
                            output.write(chunk)
                        if offset != total:
                            raise http.client.IncompleteRead(b"")
                        output.flush()
                        os.fsync(output.fileno())
            if not _download_matches(partial, wanted, deadline):
                # Solamente descarta el archivo parcial del descargador.
                partial.unlink()
                if attempt == 3:
                    raise ValueError(f"descarga incompatible con el Hub: {name}")
                continue
            os.replace(partial, destination)
            return
        except (URLError, OSError, http.client.HTTPException) as exc:
            if isinstance(exc, HTTPError) and 400 <= exc.code < 500 and exc.code not in {408, 429}:
                raise RuntimeError(f"descarga de {name}: HTTP {exc.code}") from None
            if attempt == 3:
                raise RuntimeError(f"descarga de {name} agotó los reintentos ({type(exc).__name__})") from None
            time.sleep(min(2 ** attempt, _remaining(deadline)))


def _copy(node, root, pending, source_receipt, deadline):
    # Se transfieren exclusivamente las rutas verificadas, renombradas al OID si
    # se reutilizó un snapshot plano. Cada argumento de origen es un archivo.
    by_oid = {value["hub_oid"]: value for value in source_receipt["files"].values()}
    destination = root / ".ipre-offline" / REVISION / "transfer"
    records = Path(source_receipt["snapshot"]).parents[2] / ".ipre-offline" / REVISION
    ssh = cluster.ssh_command(node, ["true"])
    if not pending:
        return
    with tempfile.TemporaryDirectory(prefix="rsync-", dir=records) as directory:
        staging = Path(directory)
        sources = []
        for oid in pending:
            link = staging / oid
            link.symlink_to(by_oid[oid]["realpath"])
            sources.append(str(link))
        try:
            result = subprocess.run(["rsync", "--copy-links", "--checksum",
                "--partial-dir=.rsync-partial", "--timeout=90", "--protect-args", "-e",
                shlex.join(ssh[:-2]), *sources, f"{ssh[-2]}:{destination}/"],
                capture_output=True, check=False, timeout=_remaining(deadline), env=_host_environment())
            if result.returncode != 0:
                raise RuntimeError(f"{node['node_id']}: rsync terminó con código {result.returncode}")
        except subprocess.TimeoutExpired:
            raise TimeoutError(f"{node['node_id']}: rsync agotó el plazo") from None


def _progress(node, step, **fields):
    print(json.dumps({"node_id": node["node_id"], "step": step, **fields}), file=sys.stderr,
          flush=True)


def _try_receipt(node, root, deadline):
    try:
        return _call(node, root, "check", deadline)
    except ValueError:
        return None


def prepare(inventory, config, deadline):
    root = _cache_root(config)
    nodes = cluster.selected_nodes(inventory, "four")
    source = nodes[0]
    if (not source["local"] or source["node_id"] != "pegasus"
            or socket.gethostname().split(".")[0] != source["expected_hostname"]):
        raise ValueError("ejecutar la preparación desde Pegasus")
    return _prepare_locked(nodes, source, root, deadline)


def _prepare_locked(nodes, source, root, deadline):
    records = root.resolve() / ".ipre-offline" / REVISION
    if records.resolve() != records:
        raise ValueError("ruta de preparación redirigida")
    records.mkdir(parents=True, exist_ok=True)
    fd = os.open(records / "prepare.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("ya existe una preparación activa en Pegasus") from None
        source_receipt = _try_receipt(source, root, deadline)
        if source_receipt:
            expected = {name: {key: item[key] for key in ("size_bytes", "hub_oid", "hub_algorithm")}
                        for name, item in source_receipt["files"].items()}
        else:
            token = _token()
            expected = _tree(token, deadline)

        ready = {node["node_id"]: _try_receipt(node, root, deadline) for node in nodes[1:]}
        ready[source["node_id"]] = source_receipt
        pending = {node["node_id"]: _call(node, root, "preflight", deadline, expected)
                   for node in nodes if not ready[node["node_id"]]}
        for node in nodes:
            _progress(node, "preflight", reusable=bool(ready[node["node_id"]]),
                      **pending.get(node["node_id"], {}))

        if not source_receipt:
            transfer = records / "transfer"
            oids = set(pending[source["node_id"]]["pending"])
            for name, wanted in expected.items():
                if wanted["hub_oid"] in oids:
                    _progress(source, "download", file=name)
                    _download(name, wanted, transfer, token, deadline)
            source_receipt = _call(source, root, "publish", deadline, expected)
            ready[source["node_id"]] = source_receipt
            _progress(source, "verified", fingerprint_sha256=source_receipt["fingerprint_sha256"])

        for node in nodes[1:]:
            node_id = node["node_id"]
            if not ready[node_id]:
                _progress(node, "copy", file_count=len(pending[node_id]["pending"]))
                _copy(node, root, pending[node_id]["pending"], source_receipt, deadline)
                ready[node_id] = _call(node, root, "publish", deadline, expected)
                _progress(node, "verified", fingerprint_sha256=ready[node_id]["fingerprint_sha256"])
        if len({receipt["fingerprint_sha256"] for receipt in ready.values()}) != 1:
            raise ValueError("los nodos tienen huellas de checkpoint distintas")
        return ready


def main(argv=None):
    from infraestructura.inference_offline_protocol import DEFAULT_CONFIG, load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "prepare"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--deadline-seconds", type=int, default=DEADLINE_SECONDS)
    args = parser.parse_args(argv)
    if args.action == "prepare" and not args.execute:
        parser.error("prepare requiere --execute y autorización explícita de la preparación")
    if not 1 <= args.deadline_seconds <= DEADLINE_SECONDS:
        parser.error(f"--deadline-seconds debe estar entre 1 y {DEADLINE_SECONDS}")
    try:
        config, inventory, _ = load_config(args.config)
        root = _cache_root(config)
        if args.action == "plan":
            output = {"model_id": MODEL_ID, "revision": REVISION, "tokenizer_id": MODEL_ID,
                      "tokenizer_revision": REVISION, "files": FILES, "budget_seconds": args.deadline_seconds,
                      "source": "pegasus", "destinations": cluster.TOPOLOGIES["four"][1:],
                      "snapshot": str(root / MODEL_CACHE / "snapshots" / REVISION),
                      "receipt_per_host": str(root / ".ipre-offline" / REVISION / "receipt.json"),
                      "estimated_bytes_per_host": 141_000_000_000,
                      "actions": ["consultar árbol del Hub y espacio por host", "descargar una copia",
                                  "distribuir vía rsync/SSH", "verificar y registrar SHA-256 en cada host"],
                      "gpu": False}
        else:
            output = prepare(inventory, config, time.monotonic() + args.deadline_seconds)
        print(json.dumps(output, ensure_ascii=False, indent=2))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
