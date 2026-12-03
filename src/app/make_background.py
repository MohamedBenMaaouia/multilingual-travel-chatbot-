"""Make the pixel-art background of the chat: the plane silhouette (seen from above), pixelated, in blue.
    src/app/static/plane_silhouette.png  (the user's picture, black plane on white)
        -> src/app/static/pixel_plane.png (transparent background, used by ui.py)

Pixelating = shrink the picture to a small grid (CELLS squares wide): each square is "plane" if it is dark enough,
then enlarge it again with "nearest neighbour" (no smoothing), so every square stays a crisp block.
    python -m src.app.make_background
"""
from pathlib import Path

from PIL import Image

STATIC = Path(__file__).resolve().parent / "static"
SOURCE, OUT = STATIC / "plane_silhouette.png", STATIC / "pixel_plane.png"
CELLS = 48                     # squares across the wingspan: fewer = bigger pixels
BLOCK = 16                     # each square becomes 16 x 16 screen pixels
# Colours that show on BOTH themes (light blue page and navy page): bright blue, partly see-through
EDGE = (37, 99, 235, 190)      # outline             (red, green, blue, opacity 0-255)
FILL = (59, 130, 246, 85)      # inside, see-through so the chat stays readable


def draw():
    picture = Image.open(SOURCE).convert("RGBA")                   # the picture's background is transparent:
    white = Image.new("RGBA", picture.size, "white")               # put it on white first, otherwise the
    grey = Image.alpha_composite(white, picture).convert("L")      # transparent pixels count as black
    #                                                                0 = black (plane) ... 255 = white
    plane = grey.point(lambda v: 255 if v < 128 else 0)            # 255 where the plane is
    plane = plane.crop(plane.getbbox())                            # cut the white margins
    w, h = plane.size
    small = plane.resize((CELLS, round(CELLS * h / w)), Image.BOX) # each square = average of its area
    on = lambda x, y: 0 <= x < small.width and 0 <= y < small.height and small.getpixel((x, y)) >= 110

    pixels = Image.new("RGBA", small.size, (0, 0, 0, 0))           # transparent
    for y in range(small.height):
        for x in range(small.width):
            if on(x, y):
                edge = not all(on(x + dx, y + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))
                pixels.putpixel((x, y), EDGE if edge else FILL)
    return pixels.resize((small.width * BLOCK, small.height * BLOCK), Image.NEAREST)


if __name__ == "__main__":
    draw().save(OUT)
    print("saved", OUT)
