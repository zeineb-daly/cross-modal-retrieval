"""Contact sheets of results/failure_sample.json: expected image, then the top 3 of CLIP."""
import json
from pathlib import Path

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

BOX_W, BOX_H, GAP, HEAD = 290, 215, 14, 62
GREEN, BLACK, GREY = "#1a7f37", "#111111", "#c8c8c8"
bold = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), 19)
small = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 14)
cases = json.load(open("results/failure_sample.json"))
images = Path("data/Flicker8k_Dataset")


def draw_sheet(group, path):
    sheet = Image.new("RGB", (4 * BOX_W + 5 * GAP, len(group) * (HEAD + BOX_H + 22) + GAP), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (number, c) in enumerate(group):
        y = GAP + r * (HEAD + BOX_H + 22)
        draw.text((GAP, y), f"{number}. {c['caption']}", fill=BLACK, font=bold)
        cells = [(c["expected"], f"EXPECTED, rank {c['rank']}  ({c['expected_score']:.3f})")]
        cells += [(n, f"CLIP #{k + 1}  ({s:.3f})") for k, (n, s) in enumerate(zip(c["top3"], c["top3_scores"]))]
        for k, (name, title) in enumerate(cells):
            x = GAP + k * (BOX_W + GAP)
            good = name == c["expected"]
            draw.text((x, y + 34), title, fill=GREEN if good else BLACK, font=small)
            im = Image.open(images / name).convert("RGB")
            im.thumbnail((BOX_W - 10, BOX_H - 10))
            px, py = x + (BOX_W - im.width) // 2, y + HEAD + (BOX_H - im.height) // 2
            draw.rectangle([x, y + HEAD - 4, x + BOX_W, y + HEAD + BOX_H + 4], outline=GREEN if good else GREY, width=4 if good else 1)
            sheet.paste(im, (px, py))
    sheet.save(path, quality=88)


numbered = list(enumerate(cases, start=1))
for page in range(0, len(cases), 5):
    draw_sheet(numbered[page:page + 5], f"figures/failures_{page // 5 + 1}.jpg")
analysed = [t["case"] for t in json.load(open("configs/failure_tests.json"))]
draw_sheet([numbered[n - 1] for n in analysed], "figures/five_failures.jpg")
