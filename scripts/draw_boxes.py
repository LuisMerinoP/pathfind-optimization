"""Interactive rectangle editor for the robot path-planning assignment.

Usage:
    python draw_scenario.py                       # start empty, save to scenario.csv
    python draw_scenario.py file.csv              # load + save to same file
    python draw_scenario.py in.csv out.csv        # load in.csv, save to out.csv

Mouse:
    LMB drag     draw a rectangle
    RMB          delete the rectangle under the cursor
    MMB drag     pan
    Wheel        zoom

Keys:
    S            save to the output file
    U            undo (remove the last rectangle)
    C            clear all rectangles
    Q / Esc      quit
"""

import csv
import os
import sys
import pygame

# --- configuration --------------------------------------------------------
WINDOW = (1000, 700)
DEFAULT_VIEW = (-3.0, 13.0, -8.0, 8.0)  # xmin, xmax, ymin, ymax
SNAP_STEP = 0.25  # world-space snapping
START = (0.0, 0.0)
GOAL = (10.0, 0.0)

BG = (255, 255, 255)
GRID = (232, 232, 232)
AXIS = (205, 205, 205)
BOX_FACE = (180, 180, 180)
BOX_EDGE = (90, 90, 90)
TMP_FACE = (205, 225, 255)
TMP_EDGE = (60, 110, 200)
START_COLOR = (35, 155, 75)
GOAL_COLOR = (60, 90, 200)
TEXT = (35, 35, 35)
OK_COLOR = (35, 155, 75)


# --- camera ---------------------------------------------------------------
class Camera:
    def __init__(self, size):
        self.w, self.h = size
        self.x0, self.x1, self.y0, self.y1 = DEFAULT_VIEW
        self._recompute()

    def _recompute(self):
        ww, wh = self.x1 - self.x0, self.y1 - self.y0
        self.scale = min(self.w / ww, self.h / wh)
        self.ox = -self.scale * self.x0 + (self.w - self.scale * ww) / 2
        self.oy = self.scale * self.y1 + (self.h - self.scale * wh) / 2

    def resize(self, size):
        self.w, self.h = size
        self._recompute()

    def w2s(self, x, y):
        return (self.ox + x * self.scale, self.oy - y * self.scale)

    def s2w(self, sx, sy):
        return ((sx - self.ox) / self.scale, (self.oy - sy) / self.scale)

    def zoom(self, factor, screen_point):
        cx, cy = self.s2w(*screen_point)
        self.x0 = cx + (self.x0 - cx) * factor
        self.x1 = cx + (self.x1 - cx) * factor
        self.y0 = cy + (self.y0 - cy) * factor
        self.y1 = cy + (self.y1 - cy) * factor
        self._recompute()

    def pan(self, dx, dy):
        self.x0 += dx
        self.x1 += dx
        self.y0 += dy
        self.y1 += dy
        self._recompute()


def snap(p, step=SNAP_STEP):
    return (round(p[0] / step) * step, round(p[1] / step) * step)


def make_box(xa, ya, xb, yb):
    return (min(xa, xb), max(xa, xb), min(ya, yb), max(ya, yb))


def in_box(p, box):
    x, y = p
    return box[0] <= x <= box[1] and box[2] <= y <= box[3]


def load_boxes(path):
    boxes = []
    if not path or not os.path.exists(path):
        return boxes
    with open(path, newline="") as f:
        for line in csv.reader(f):
            try:
                vals = [float(v) for v in line if v.strip()]
            except ValueError:  # header / comment
                continue
            if len(vals) == 4:
                boxes.append(tuple(vals))
    return boxes


def save_boxes(boxes, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x1", "x2", "y1", "y2"])
        for b in boxes:
            w.writerow([f"{v:.2f}" for v in b])
    print(f"saved {len(boxes)} rectangle(s) -> {path}")


def draw_grid(screen, cam):
    for xi in range(int(cam.x0) - 1, int(cam.x1) + 2):
        sx, _ = cam.w2s(xi, 0)
        pygame.draw.line(screen, AXIS if xi == 0 else GRID, (sx, 0), (sx, cam.h), 1)
    for yi in range(int(cam.y0) - 1, int(cam.y1) + 2):
        _, sy = cam.w2s(0, yi)
        pygame.draw.line(screen, AXIS if yi == 0 else GRID, (0, sy), (cam.w, sy), 1)


def draw_box(screen, cam, box, face, edge, width=2):
    x1, x2, y1, y2 = box
    sx, sy = cam.w2s(x1, y2)  # top-left in screen space
    rect = pygame.Rect(int(sx), int(sy), int((x2 - x1) * cam.scale), int((y2 - y1) * cam.scale))
    pygame.draw.rect(screen, face, rect)
    pygame.draw.rect(screen, edge, rect, width)


def draw_marker(screen, cam, world, color):
    sx, sy = cam.w2s(*world)
    pygame.draw.circle(screen, color, (int(sx), int(sy)), 7)
    pygame.draw.circle(screen, (255, 255, 255), (int(sx), int(sy)), 3)


def draw_text(screen, font, txt, pos, color=TEXT):
    screen.blit(font.render(txt, True, color), pos)


def main():
    args = sys.argv[1:]
    if len(args) >= 2:
        input_path, output = args[0], args[1]
    elif len(args) == 1:
        input_path = output = args[0]
    else:
        input_path, output = None, "scenario.csv"

    boxes = load_boxes(input_path)

    pygame.init()
    screen = pygame.display.set_mode(WINDOW, pygame.RESIZABLE)
    pygame.display.set_caption(f"Scenario editor - {output}")
    font = pygame.font.SysFont("consolas", 14)
    clock = pygame.time.Clock()

    cam = Camera(screen.get_size())
    drag_start = None  # world coords of current box's first corner
    mid_anchor = None  # screen coords for panning
    flash_until = 0.0

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.VIDEORESIZE:
                screen = pygame.display.set_mode((ev.w, ev.h), pygame.RESIZABLE)
                cam.resize((ev.w, ev.h))
            elif ev.type == pygame.MOUSEBUTTONDOWN:
                if ev.button == 1:
                    drag_start = snap(cam.s2w(*ev.pos))
                elif ev.button == 3:
                    p = cam.s2w(*ev.pos)
                    for i in range(len(boxes) - 1, -1, -1):
                        if in_box(p, boxes[i]):
                            del boxes[i]
                            break
                elif ev.button == 2:
                    mid_anchor = ev.pos
            elif ev.type == pygame.MOUSEBUTTONUP:
                if ev.button == 1 and drag_start is not None:
                    p = snap(cam.s2w(*ev.pos))
                    if abs(p[0] - drag_start[0]) > 1e-9 and abs(p[1] - drag_start[1]) > 1e-9:
                        boxes.append(make_box(drag_start[0], drag_start[1], p[0], p[1]))
                    drag_start = None
                elif ev.button == 2:
                    mid_anchor = None
            elif ev.type == pygame.MOUSEMOTION and mid_anchor is not None:
                dx = ev.pos[0] - mid_anchor[0]
                dy = ev.pos[1] - mid_anchor[1]
                cam.pan(-dx / cam.scale, dy / cam.scale)
                mid_anchor = ev.pos
            elif ev.type == pygame.MOUSEWHEEL:
                cam.zoom(0.9**ev.y, pygame.mouse.get_pos())
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif ev.key == pygame.K_s:
                    save_boxes(boxes, output)
                    flash_until = pygame.time.get_ticks() / 1000.0 + 1.5
                elif ev.key == pygame.K_u and boxes:
                    boxes.pop()
                elif ev.key == pygame.K_c:
                    boxes.clear()

        # --- render ------------------------------------------------------
        screen.fill(BG)
        draw_grid(screen, cam)
        for b in boxes:
            draw_box(screen, cam, b, BOX_FACE, BOX_EDGE)
        if drag_start is not None:
            p = snap(cam.s2w(*pygame.mouse.get_pos()))
            preview = make_box(drag_start[0], drag_start[1], p[0], p[1])
            draw_box(screen, cam, preview, TMP_FACE, TMP_EDGE, width=1)
        draw_marker(screen, cam, START, START_COLOR)
        draw_marker(screen, cam, GOAL, GOAL_COLOR)

        for i, txt in enumerate(
            [
                f"{output}    boxes: {len(boxes)}",
                "LMB drag: add    RMB: delete    MMB drag: pan    wheel: zoom",
                "S: save    U: undo    C: clear    Q/Esc: quit",
            ]
        ):
            draw_text(screen, font, txt, (10, 10 + 18 * i))

        wx, wy = cam.s2w(*pygame.mouse.get_pos())
        status = f"({wx:+.2f}, {wy:+.2f})"
        if drag_start is not None:
            status += f"    from ({drag_start[0]:+.2f}, {drag_start[1]:+.2f})"
        draw_text(screen, font, status, (10, cam.h - 24))

        if pygame.time.get_ticks() / 1000.0 < flash_until:
            msg = font.render("saved", True, OK_COLOR)
            screen.blit(msg, (cam.w - msg.get_width() - 12, cam.h - 24))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
