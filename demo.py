"""Open the offline viewer or run actual prediction on the target machine."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--checkpoint")
    parser.add_argument("--image")
    parser.add_argument("--output", default="artifacts/demo_prediction")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.checkpoint:
        image = Path(args.image) if args.image else root/"assets/real_imagery/qd_original_01.png"
        subprocess.run([sys.executable, str(root/"run.py"), "predict", "--checkpoint", args.checkpoint,
                        "--image", str(image), "--output", args.output, "--device", args.device], check=True)
        subprocess.run([sys.executable, str(root/"tools/embed_prediction.py"), "--image", str(Path(args.output)/"input.png"),
                        "--detections", str(Path(args.output)/"detections.json"),
                        "--output", str(Path(args.output)/"demo.html")], check=True)
    elif args.serve:
        if not 1 <= args.port <= 65535:
            parser.error("Port must be in 1..65535")
        server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(SimpleHTTPRequestHandler, directory=str(root)))
        print(f"http://127.0.0.1:{args.port}/demo.html", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    else:
        print(root/"demo.html")


if __name__ == "__main__":
    main()
