## Mossleaf example-card builder

This note shows a tiny helper used to assemble the cards in Mossleaf's theme catalogue. The example is displayed as code on the documentation page. A heading-shaped comment within the example belongs to the sample, while the real headings around it divide the explanatory text.

```python
from pathlib import Path

def card_caption(image_name, description):
    stem = Path(image_name).stem
    return f"{stem}: {description}"

## This comment belongs to the displayed Python example
pictures = [
    ("fern-sketch.svg", "A curled fern beside a smooth stone"),
    ("seed-tray.svg", "Small seedlings in a shallow wooden tray"),
]

captions = []
for image_name, description in pictures:
    caption = card_caption(image_name, description)
    captions.append(caption)

for caption in captions:
    print(caption)
```

## Explaining the sample

The helper joins an image stem to an authored description. It does not inspect the picture or invent a caption. The documentation places the output beside the sample so a new contributor can see which part came from the filename and which part was supplied by the author.

The two illustrations deliberately have different name lengths. Their cards should align by their image frames, while each caption wraps naturally below its own frame. A theme author can replace either drawing without changing how the helper accepts the caption text.

## Checking the rendered page

Open the generated page and follow its contents links. The displayed example stays inside one code block, including its heading-shaped comment. The explanatory headings remain available as navigation targets, and the code sample can be copied without pulling surrounding prose into the copied text.
