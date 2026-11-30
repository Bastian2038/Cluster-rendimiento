"""Plan, calificación, medición y cierre de inferencia offline de Llama 3.1 70B."""

import argparse
import json
from pathlib import Path
import signal
import sys

from infraestructura import inference, inference_offline_protocol as protocol, inference_runtime
from infraestructura.rutas import REPO_ROOT


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "preflight", "pilot", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("--config", type=Path, default=protocol.DEFAULT_CONFIG)
        if name in ("plan", "preflight"):
            sub.add_argument("--output", type=Path, help="archivo JSON nuevo, o salida estándar")
        if name == "plan":
            sub.add_argument("--stage", choices=("pilot", "matrix"), default="pilot")
            sub.add_argument("--pilot-dir", type=Path, help="cierre para estimar el presupuesto de matriz")
        if name == "preflight":
            sub.add_argument("--live", action="store_true", help="consulta autorizada de los cuatro nodos")
        if name in ("pilot", "run"):
            sub.add_argument("--execute", action="store_true", help="ejecutar la etapa autorizada")
            sub.add_argument("--session-limit-seconds", type=int, default=7200 if name == "pilot" else None,
                             required=name == "run", help="tiempo de pared autorizado, incluido el cierre")
        if name == "run":
            sub.add_argument("--pilot-dir", type=Path, required=True)
    report = commands.add_parser("report")
    report.add_argument("directory", type=Path, help="directorio de campaña cerrado")
    report.add_argument("--output", required=True, type=Path, help="base nueva de los derivados")
    args = parser.parse_args(argv)
    try:
        output = getattr(args, "output", None)
        if output and any(output.resolve().is_relative_to((REPO_ROOT / root).resolve())
                          for root in ("resultados/raw", "datos")):
            raise ValueError("los derivados se publican fuera de raw y datos")
        if args.command == "report":
            from infraestructura import inference_offline_report as reports
            reports.write_report(output, reports.build_report(args.directory))
            return 0
        config, inventory, _ = protocol.load_config(args.config)
        if args.command == "plan":
            result = protocol.make_plan(config, inventory, args.stage)
            if args.pilot_dir:
                if args.stage != "matrix":
                    raise ValueError("--pilot-dir requiere --stage matrix")
                from infraestructura import inference_offline_report as reports
                pilot = reports.build_report(args.pilot_dir)
                if pilot["stage"] != "pilot":
                    raise ValueError("se esperaba el cierre de un piloto")
                result["pilot"] = {key: pilot[key] for key in (
                    "campaign_id", "campaign_sha256", "status", "qualified_groups",
                    "estimated_matrix_seconds", "projection",
                )}
                result["pilot_qualified_both_groups"] = (
                    pilot["status"] == "complete" and pilot["qualified_groups"] == list(protocol.GROUPS)
                )
        elif args.command == "preflight":
            if args.live:
                from infraestructura import inference_offline_runner as runner
                result = runner.live_preflight(args.config)
            else:
                model = config["models"][0]
                snapshot = Path(config["paths"]["hf_hub"]) / inference_runtime.snapshot_subdir(model)
                result = {"scope": "local", "protocol_id": protocol.PROTOCOL,
                          "snapshot": str(snapshot), "snapshot_directory_present": snapshot.is_dir(),
                          "errors": [] if snapshot.is_dir() else ["snapshot local pendiente de preparación"]}
        else:
            if not args.execute:
                raise ValueError(f"{args.command} requiere la autorización de esta etapa y --execute")
            stage = "pilot" if args.command == "pilot" else "matrix"
            limit = args.session_limit_seconds
            if limit <= config["measurement"]["cleanup_reserve_seconds"] or (stage == "pilot" and limit > 7200):
                raise ValueError("el presupuesto debe cubrir el cierre y respetar el tope del piloto")
            from infraestructura import inference_offline_runner as runner

            def stop(_signal, _frame):
                raise KeyboardInterrupt("retirada solicitada")

            previous = signal.signal(signal.SIGTERM, stop)
            try:
                directory = runner.run_campaign(args.config, stage, limit,
                                                pilot_dir=getattr(args, "pilot_dir", None))
            finally:
                signal.signal(signal.SIGTERM, previous)
            status = inference.read_json(directory / "campaign.json")["status"]
            print(json.dumps({"event": "campaign_closed", "directory": str(directory), "status": status}))
            return 0 if status == "complete" else 2
        if output:
            inference.write_new(output, result)
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 2 if result.get("errors") else 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"inferencia offline: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
