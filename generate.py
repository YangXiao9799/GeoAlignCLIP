"""Reference implementation for the four RSFG annotation prompts (Python 3.10+).

Reads one local image and runs only the requested task. A network request is
made only with --run. See README.md for input conventions and examples.
"""
import argparse
import base64
import json
import os
from pathlib import Path
import sys
from urllib import error, request

ROOT = Path(__file__).resolve().parent
MODEL = "gpt-4o-mini"
TASKS = {
    "scene": {"brief_caption", "detailed_caption"},
    "region_caption": {"region_caption"},
    "region_description": {"region_description"},
    "hard_negatives": {"negative_region_descriptions"},
}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=[*TASKS, "all"])
    parser.add_argument("image", type=Path, help="local PNG or JPEG")
    parser.add_argument("--objects", nargs="+", help="object labels in the image")
    parser.add_argument("--box", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                        help="normalized corners, measured from the upper left")
    parser.add_argument("--label", help="target class for the specified box")
    parser.add_argument("--positive", help="verified positive phrase for hard_negatives")
    parser.add_argument("--run", action="store_true",
                        help="send the inputs to OpenAI (billable), otherwise preview locally")
    args = parser.parse_args()
    if args.task in ("scene", "region_caption", "all"):
        if not args.objects or any(not item.strip() for item in args.objects):
            parser.error("provide the scene object list with --objects")
    if args.task != "scene":
        if not args.box:
            parser.error("provide --box X1 Y1 X2 Y2")
        x1, y1, x2, y2 = args.box
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            parser.error("box corners must satisfy 0 <= min < max <= 1 on both axes")
    if args.task in ("region_description", "hard_negatives", "all"):
        if not (args.label or "").strip():
            parser.error("provide a target class with --label")
    if args.task == "hard_negatives" and not (args.positive or "").strip():
        parser.error("provide --positive for a standalone hard-negative request")
    if args.positive is not None and args.task != "hard_negatives":
        parser.error("--positive is only for the standalone hard_negatives task")
    return args


def read_image(path):
    if not path.is_file() or path.stat().st_size > 20 * 1024**2:
        raise ValueError("use a local image no larger than 20 MiB")
    data = path.read_bytes()
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    else:
        raise ValueError("expected PNG or JPEG image bytes")
    return "data:" + mime + ";base64," + base64.b64encode(data).decode("ascii")


def task_input(task, args, positive):
    fields = {}
    if task in ("scene", "region_caption"):
        fields["detected_objects"] = args.objects
    if task != "scene":
        fields["box_xyxy"] = args.box
        fields["coordinates"] = "Normalized to [0,1], origin at top left, x right, y down."
    if task in ("region_description", "hard_negatives"):
        fields["object_class"] = args.label
    if task == "hard_negatives":
        fields["ground_truth_region_description"] = positive
    return fields


def payload(task, fields, image):
    template = (ROOT / (task + ".txt")).read_text(encoding="utf-8")
    text = template + "\nInput for this image (JSON):\n" + json.dumps(fields, ensure_ascii=False)
    return {
        "model": MODEL,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": image}},
        ]}],
    }


def generate(body):
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("set OPENAI_API_KEY before using --run")
    req = request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    try:
        with request.urlopen(req, timeout=120) as response:
            choice = json.load(response)["choices"][0]
    except error.HTTPError as exc:
        raise ValueError(f"OpenAI returned HTTP {exc.code}") from None
    if choice.get("finish_reason") != "stop" or not choice["message"].get("content"):
        raise ValueError("the model did not return a complete annotation")
    return json.loads(choice["message"]["content"])


def normalized(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("all captions and descriptions must be nonempty strings")
    return " ".join(text.casefold().split())


def validate(task, result, positive=None):
    if not isinstance(result, dict) or set(result) != TASKS[task]:
        raise ValueError("unexpected output fields for " + task)
    if task == "hard_negatives":
        items = result["negative_region_descriptions"]
        if not isinstance(items, dict) or set(items) != {str(i) for i in range(10)}:
            raise ValueError("expected ten negatives keyed by '0' through '9'")
        texts = {normalized(s) for s in items.values()}
        if len(texts) != 10 or normalized(positive) in texts:
            raise ValueError("duplicate negative or positive/negative collision")
    else:
        for text in result.values():
            normalized(text)


def main():
    args = arguments()
    image = read_image(args.image)
    tasks = list(TASKS) if args.task == "all" else [args.task]
    positive = args.positive
    output = {}
    for task in tasks:
        fields = task_input(task, args, positive)
        body = payload(task, fields, image)
        if not args.run:
            output[task] = {"prompt_file": task + ".txt", "input": fields}
            if task == "region_description":
                positive = "<output of region_description>"
            continue
        result = generate(body)
        validate(task, result, positive)
        output.update(result)
        if task == "region_description":
            positive = result["region_description"]
    if not args.run:
        output = {"preview_only": True, "model": MODEL, "tasks": output}
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        sys.exit(f"Annotation failed: {exc}")
