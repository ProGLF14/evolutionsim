"""Playback controls shared by the globe, microscope and growth views."""

from math import log

import pyglet
from pyglet.window import key

from microscope import distance_label


SPEEDS = (1, 2, 4, 8, 50, 100, 1000)
HEIGHT = 39


def timestamp(seconds):
    hours, remainder = divmod(int(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class Timeline:
    def __init__(self):
        self.speed = 1
        self.paused = False
        self.batch = pyglet.graphics.Batch()
        self.background = pyglet.shapes.Rectangle(0, 0, 1, HEIGHT, color=(10, 17, 26))
        self.clock = pyglet.text.Label("", font_size=11, weight="bold", x=12, y=14,
                                       batch=self.batch)
        self.stage = pyglet.text.Label("", font_size=10, anchor_x="right", y=15, batch=self.batch)
        self.buttons = []
        for value in (0, *SPEEDS):
            button = pyglet.shapes.Rectangle(0, 6, 1, 27, color=(31, 45, 59))
            label = pyglet.text.Label(f"{value}×" if value else "Ⅱ", font_size=10,
                                      anchor_x="center", y=14, batch=self.batch)
            self.buttons.append((value, button, label))
        self.progress = pyglet.shapes.Rectangle(0, HEIGHT - 2, 0, 2, color=(87, 222, 189))

    def select(self, value):
        if value == 0:
            self.paused = not self.paused
        else:
            self.paused = False
            self.speed = value

    def key_press(self, symbol):
        if symbol == key.P:
            self.select(0)
        elif key._1 <= symbol <= key._7:
            self.select(SPEEDS[symbol - key._1])
        else:
            return False
        return True

    def click(self, x, y):
        if y >= HEIGHT:
            return False
        for value, button, _ in self.buttons:
            if button.x <= x < button.x + button.width:
                self.select(value)
                break
        return True

    def draw(self, width, seconds, subject):
        self.background.width = width
        self.background.draw()
        self.clock.text = timestamp(seconds)
        x = self.clock.content_width + 25
        for value, button, label in self.buttons:
            button.x = x
            button.width = (32 if value == 0 else 48 if value < 100 else 60) if width >= 800 else (
                26 if value == 0 else 37 if value < 100 else 51)
            active = (value == 0 if self.paused else value == self.speed)
            button.color = (53, 186, 160) if active else (31, 45, 59)
            label.color = (7, 24, 24, 255) if active else (225, 236, 248, 255)
            label.x = x + button.width / 2
            if value == 0:
                label.text = "▶" if self.paused else "Ⅱ"
            button.draw()
            x += button.width + 4
        self.stage.x = width - 13
        if subject:
            size = distance_label(subject.length_m)
            self.stage.text = f"C  {subject.stage}   {size}" if width >= 800 else f"C  {size}"
            # A logarithmic scale keeps the early microscopic stages visible.
            maximum = getattr(subject, "limit_m", 6.0)
            self.progress.width = width * min(1, max(0, log(subject.length_m / 0.00001) / log(maximum / 0.00001)))
        else:
            self.stage.text = "C  Cells"
            self.progress.width = 0
        self.progress.draw()
        self.batch.draw()
