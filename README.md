# GeoAlignCLIP · RSFG annotation prompts

Four prompt templates for constructing Remote Sensing Fine-Grained (RSFG) annotations accompany a Python reference implementation of the generation workflow.

## Prompts

| Task | Inputs in addition to the image | JSON fields |
| --- | --- | --- |
| [Scene captions](scene.txt) | Detected object labels | `brief_caption`, `detailed_caption` |
| [Region caption](region_caption.txt) | Object labels and target box | `region_caption` |
| [Region description](region_description.txt) | Target box and object class | `region_description` |
| [Hard negatives](hard_negatives.txt) | Target box, object class, and positive description | `negative_region_descriptions`, a dictionary keyed by `"0"` through `"9"` |

The text files provide cleaned reference prompt templates aligned with the JSON inputs and validation checks in `generate.py`. The hard-negative template includes a complete 10-entry example (`"0"` through `"9"`).

## Reference implementation

[generate.py](generate.py) is a reconstruction for reproducibility. It uses GPT-4o-mini and appends the supplied input fields to the templates. The original generation run used GPT-4o-mini. The exact batch runner and generated dataset are outside the scope of this release. A new run may produce different wording.

Use Python 3.10 or newer. The script uses only the Python standard library. Provide a local PNG or JPEG. Box coordinates are normalized to the full image as `x1 y1 x2 y2`, measured from the upper left. Replace the example labels and coordinates with annotations for your own image.

### Preview locally

```sh
python generate.py all aerial.png --objects warehouse road --box 0.2 0.1 0.6 0.5 --label warehouse
```

By default the script lists the planned tasks and input fields without sending a request. The `all` mode handles one image and one target region. It passes the generated region description to the hard-negative step. Run each task separately if you want to review the positive phrase first.

### Generate annotations

Set `OPENAI_API_KEY` in your environment. Add `--run` only when you are ready to send the image, prompt and input annotations to the OpenAI API. Calls incur charges. Each individual task sends one request. The full sequence sends four.

```sh
python generate.py scene aerial.png --objects warehouse road --run
python generate.py region_caption aerial.png --objects warehouse road --box 0.2 0.1 0.6 0.5 --run
python generate.py region_description aerial.png --box 0.2 0.1 0.6 0.5 --label warehouse --run
python generate.py hard_negatives aerial.png --box 0.2 0.1 0.6 0.5 --label warehouse --positive "A rectangular warehouse with a white roof" --run
```

The script prints JSON to standard output. It checks box bounds, expected fields, nonempty text, negative count, distinctness and collisions with the positive phrase. These checks concern structure and text. Inspect visual correctness and the plausibility of negative examples separately.
