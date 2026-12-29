"""Explore the rocky world and its interior."""

import tkinter as tk
from math import hypot

from PIL import Image, ImageTk

from render import COLORS, render
from world import World


BACKGROUND = "#10151d"
TEXT = "#f3f1ec"
MUTED = "#a6b2c0"
PANEL = "#1c2632"


class Viewer(tk.Tk):
    def __init__(self, world: World):
        super().__init__()
        self.world = world
        self.title("Evolution Simulator")
        self.configure(bg=BACKGROUND)
        self.geometry("1000x680")
        self.minsize(760, 500)
        self.cutaway = True
        self.images = render(world, 600)

        sidebar = tk.Frame(self, bg=BACKGROUND)
        sidebar.pack(side="right", padx=(10, 36))
        tk.Label(sidebar, text="Rocky world", font=("Segoe UI", 23, "bold"),
                 fg=TEXT, bg=BACKGROUND).pack(anchor="w")
        tk.Label(sidebar, text=f"Radius  {world.radius_km:,.0f} km",
                 font=("Segoe UI", 11), fg=MUTED, bg=BACKGROUND).pack(anchor="w")
        self.toggle = tk.Button(sidebar, text="Show surface", command=self.switch_view,
                                bg=TEXT, fg=BACKGROUND, relief="flat", cursor="hand2",
                                font=("Segoe UI", 11, "bold"), pady=5)
        self.toggle.pack(fill="x", pady=18)

        self.rows = []
        top = 0
        for layer, color in zip(world.layers, COLORS, strict=True):
            bottom = top + layer.thickness_km
            row = tk.Frame(sidebar, bg=BACKGROUND)
            row.pack(fill="x", ipady=5)
            tk.Frame(row, bg=color, width=12, height=12).pack(side="left", padx=8)
            name = tk.Label(row, text=layer.name, bg=BACKGROUND, fg=TEXT,
                            font=("Segoe UI", 11))
            name.pack(side="left")
            interval = tk.Label(row, text=f"{top:,.0f}–{bottom:,.0f} km",
                                bg=BACKGROUND, fg=MUTED, font=("Segoe UI", 10))
            interval.pack(side="right", padx=(16, 8))
            self.rows.append((row, name, interval))
            top = bottom

        self.readout = tk.Label(sidebar, bg=BACKGROUND, fg=MUTED, font=("Segoe UI", 11))
        self.readout.pack(anchor="w", pady=(16, 0))
        self.clear_depth()
        self.canvas = tk.Canvas(self, bg=BACKGROUND, highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True, padx=24, pady=24)
        self.globe = self.canvas.create_image(0, 0)
        self.canvas.bind("<Configure>", self.draw)
        self.canvas.bind("<Motion>", self.inspect)
        self.canvas.bind("<Leave>", self.clear_depth)
        self.bind("<space>", self.switch_view)

    def switch_view(self, event=None):
        self.cutaway = not self.cutaway
        self.toggle.config(text="Show surface" if self.cutaway else "Show cutaway")
        self.clear_depth()
        self.draw()

    def draw(self, event=None):
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.size = min(width, height, 800)
        self.center = width // 2, height // 2
        image = self.images[self.cutaway].resize((self.size, self.size), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(image)
        self.canvas.coords(self.globe, *self.center)
        self.canvas.itemconfigure(self.globe, image=self.photo)

    def inspect(self, event):
        x = event.x - self.center[0]
        y = event.y - self.center[1]
        distance = hypot(x, y) / (self.size / 2)
        if distance > 1:
            self.clear_depth()
            return
        depth = self.world.radius_km * (1 - distance) if self.cutaway and x >= 0 else 0
        self.readout.config(text=f"Depth  {depth:,.1f} km")
        self.highlight(self.world.layer_at_depth(depth))

    def clear_depth(self, event=None):
        self.readout.config(text="Move over the globe to inspect")
        self.highlight(None)

    def highlight(self, selected):
        for layer, widgets in zip(self.world.layers, self.rows):
            color = PANEL if layer == selected else BACKGROUND
            for widget in widgets:
                widget.config(bg=color)


if __name__ == "__main__":
    Viewer(World()).mainloop()
