"""Embed a user-provided input and actual exported boxes in the offline viewer."""
import argparse
import base64
import io
import json
from pathlib import Path
import re
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--detections", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with Image.open(args.image) as opened:
        image = opened.convert("RGB")
    result = json.loads(Path(args.detections).read_text(encoding="utf-8"))
    if image.size != (result["width"], result["height"]):
        raise ValueError("Input image and exported box dimensions disagree")
    if max(image.size) > 4096:
        raise ValueError("Viewer supports up to 4096 pixels per side")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    payload = {"samples": [{"id": "user", "name": "User-provided input",
                            "caption": "User-provided input and imported detector output; no browser inference.",
                            "image_url": encoded, "prediction": result}]}
    html = (Path(__file__).resolve().parents[1]/"demo.html").read_text(encoding="utf-8")
    raw = json.dumps(payload, ensure_ascii=True).replace("<", "\\u003c")
    html, count = re.subn(r'(<script id="demo-data" type="application/json">).*?(</script>)',
                          lambda match: match[1] + raw + match[2], html, count=1, flags=re.S)
    if count != 1:
        raise ValueError("Demo payload marker missing")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(output.resolve())


if __name__ == "__main__":
    main()
