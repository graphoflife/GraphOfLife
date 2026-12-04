"""The video's colours, as text, for both painters: manim (style.py) and cairo (screen.py)."""
STAGE = "#050917"            # a deep blue night, not black
PANEL = "#0c1430"
INK = "#eaf0ff"
SOFT = "#8fa3d9"
ACCENT = "#4cc9f0"           # the video's own colour: a clear blue
BLUE = "#4d7cff"
VIOLET = "#9d6bff"
PINK = "#ff5fa2"
MINT = "#5ef2c0"
WARN = "#ff5a6e"
GOLD = "#ffd166"
RAMPS = {                    # from nothing to much, for pictures made of numbers
    "ice": ["#050917", "#1b2a80", "#4d7cff", "#4cc9f0", "#f2fdff"],
    "ember": ["#050917", "#3a1c9c", "#c13fd0", "#ff5fa2", "#ffd166"],
    "aurora": ["#050917", "#1d3a8a", "#2fb8d6", "#5ef2c0", "#fff7c2"],
}
MONO = "DejaVu Sans Mono"
SERIF = "DejaVu Serif"


def rgb(colour):
    """'#4cc9f0' as three numbers between 0 and 1."""
    return tuple(int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
