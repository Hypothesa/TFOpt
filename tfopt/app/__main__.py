"""``tfopt-app`` / ``python -m tfopt.app`` / ``tfopt app``: start the GUI server and open it in the browser."""
from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path


def main(argv=None) -> int:
    """Start the GUI for a working folder; stop with Ctrl+C.

    Args:
        argv (list[str] | None): Arguments (default: ``sys.argv[1:]``).

    Returns:
        int: Exit status.
    """
    from tfopt.app.backend import DEFAULT_MAX_UPLOAD_BYTES, Session
    from tfopt.app.server import make_server, url

    p = argparse.ArgumentParser(prog="tfopt-app", description="TFOpt's guided GUI in the browser (local only).")
    p.add_argument("--workdir", type=Path, default=Path("tfopt-app"),
                   help="working folder: uploads and runs are written only here (default ./tfopt-app)")
    p.add_argument("--port", type=int, default=0, help="port on 127.0.0.1 (default: a free port)")
    p.add_argument("--max-upload-mb", type=float, default=DEFAULT_MAX_UPLOAD_BYTES / 2**20,
                   help="largest accepted upload in MB (default 50)")
    p.add_argument("--config", type=Path, default=None,
                   help="config.toml whose settings (not its inputs) pre-fill the configuration "
                        "(default: TFOPT_CONFIG, or in a clone the repository's config.toml; without one, "
                        "TFOpt's defaults)")
    p.add_argument("--no-browser", action="store_true", help="only print the URL")
    args = p.parse_args(argv)

    config = args.config
    if config is None:
        import config_loader
        found = config_loader.config_path()
        config = found if found.is_file() else None
    try:
        session = Session(args.workdir, max_upload_bytes=int(args.max_upload_mb * 2**20), config=config)
    except (OSError, ValueError) as exc:
        print(f"tfopt-app: cannot use the configuration {config}: {exc}", file=sys.stderr)
        return 2
    httpd = make_server(session, port=args.port)
    link = url(httpd, session)
    print(f"TFOpt app, working folder {session.workdir}")
    print(f"Settings from {session.config}" if session.config else
          "No config.toml found: TFOpt's default settings (or pass --config)")
    print(f"Open (the link contains this session's token; do not share it): {link}")
    print("Stop with Ctrl+C.", flush=True)
    if not args.no_browser:
        webbrowser.open(link)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for run in session.runs():
            if run["state"] == "running":
                session.cancel(run["run"])
        httpd.server_close()
    return 0


def console_main() -> None:
    """Console script ``tfopt-app``: `main` with a clean exit (``tfopt._exit.run_and_exit``)."""
    from tfopt._exit import run_and_exit
    run_and_exit(main)

if __name__ == "__main__":
    console_main()
