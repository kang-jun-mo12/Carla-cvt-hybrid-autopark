"""Standalone multiprocessing-connection server for CARLA Python 3.7."""

from __future__ import annotations

import argparse
import traceback
from multiprocessing.connection import Listener

from .worker_api import HOPETown05WorkerAPI


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5011)
    parser.add_argument("--authkey", default="hope-town05")
    args = parser.parse_args()
    api = HOPETown05WorkerAPI(args.checkpoint, args.device)
    listener = Listener((args.host, args.port), authkey=args.authkey.encode("utf-8"))
    print("[HOPE worker] {} listening on {}:{}".format(api.status(), args.host, args.port), flush=True)
    running = True
    try:
        while running:
            connection = listener.accept()
            try:
                while True:
                    try:
                        request = connection.recv()
                    except EOFError:
                        break
                    command = request.get("cmd")
                    if command == "ping":
                        connection.send(api.status())
                    elif command == "hope_town05_plan":
                        try:
                            connection.send(api.plan(request))
                        except Exception as error:
                            connection.send({
                                "ok": False, "error": str(error),
                                "traceback": traceback.format_exc(),
                            })
                    elif command in ("close", "shutdown"):
                        connection.send({"ok": True})
                        running = command != "shutdown"
                        break
                    else:
                        connection.send({"ok": False, "error": "unknown command {}".format(command)})
            finally:
                connection.close()
    finally:
        listener.close()


if __name__ == "__main__":
    main()

