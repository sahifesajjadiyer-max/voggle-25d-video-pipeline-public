# The 38-Minute War (sample short)

This folder is empty until the render job runs. The demo builder creates original illustrated backgrounds, green-screen character plates, narration, music, captions and `project.json` for the Voggle 2.5D pipeline:

```bash
python scripts/build_demo_project.py --out build/demo --render
```

Outputs:

- `build/demo/final.mp4` — 1080x1920 H.264/AAC short
- `build/demo/qa_sheet.jpg` — 6-frame contact sheet
- `build/demo/project.json` — manifest accepted by `scripts/render_project.py`

You can also point the builder at your own story JSON:

```bash
python scripts/build_demo_project.py --out build/custom --config path/to/story.json --render
```

Scene names in a custom story refer to the generated plates (`harbor.png`, `interior.png`, `ships.png`, `bombardment.png`, `finale.png`) and character ids are `sultan` and `admiral`.
