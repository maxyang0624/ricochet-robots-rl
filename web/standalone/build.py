"""Make one web page that holds the whole game and the trained agent, and needs no server.

Run from the project root: python web/standalone/build.py
It writes web/standalone/ricochet.html, made from web/index.html, engine.js, engine.c and the
agent's weights. Needs clang."""
import argparse
import base64
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ABOUT = ("A playable Ricochet Robots board game: slide four robots around a 16 by 16 walled board to get the blue one to stop on the star. "
         "Move pieces by hand, set up your own puzzle, or ask a trained AI agent for a solution and watch it play. Everything runs in the browser.")
sys.path.insert(0, str(ROOT))  # the saved agent needs the ricochet package


def number(value):
    """A number the way WebAssembly files store it (LEB128)."""
    out = bytearray()
    while True:
        value, low = value >> 7, value & 127
        out.append(low | (128 if value else 0))
        if not value:
            return bytes(out)


class Reader:
    def __init__(self, data):
        self.data, self.at = data, 0

    def number(self):
        value = shift = 0
        while True:
            byte = self.data[self.at]
            self.at += 1
            value |= (byte & 127) << shift
            shift += 7
            if byte < 128:
                return value

    def take(self, size):
        self.at += size
        return self.data[self.at - size:self.at]

    def left(self):
        return self.at < len(self.data)


def compile_engine(wanted=("evaluate", "shortest")):
    """engine.c as WebAssembly. clang writes a file that a linker would normally finish. With
    a single source file, all that is missing is the list of functions the page may call."""
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "engine.o"
        subprocess.run(["clang", "--target=wasm32", "-O3", "-msimd128", "-mbulk-memory", "-ffreestanding", "-Wall",
                        "-Wno-unknown-pragmas", "-Wno-unused-function", "-I", HERE / "shim", "-c", HERE / "engine.c", "-o", out], check=True)
        file = Reader(out.read_bytes())
    head, sections, found = file.take(8), [], {}
    while file.left():
        kind = file.take(1)[0]
        body = file.take(file.number())
        if kind:
            sections.append((kind, body))
            continue
        note = Reader(body)
        if note.take(note.number()) != b"linking":
            continue
        note.number()  # format version
        while note.left():
            part, inside = note.take(1)[0], Reader(note.take(note.number()))
            if part != 8:  # 8 is the table of names
                continue
            for _ in range(inside.number()):
                what, flags = inside.take(1)[0], inside.number()
                undefined, named = flags & 0x10, flags & 0x40
                if what == 1:  # data
                    inside.take(inside.number())
                    if not undefined:
                        inside.number(), inside.number(), inside.number()
                elif what == 3:  # section
                    inside.number()
                else:
                    index = inside.number()
                    if not undefined or named:
                        name = inside.take(inside.number()).decode()
                        if what == 0:
                            found[name] = index
    exports = number(len(wanted)) + b"".join(number(len(n)) + n.encode() + b"\0" + number(found[n]) for n in wanted)
    place = next(i for i, (kind, _) in enumerate(sections) if kind > 7)  # sections come in a fixed order
    sections.insert(place, (7, exports))
    return head + b"".join(bytes([kind]) + number(len(body)) + body for kind, body in sections)


def read_weights(path):
    """The agent's weights as one list, in the order that `evaluate` in engine.c reads them."""
    from stable_baselines3 import PPO
    net = {k: v.numpy().astype(np.float32) for k, v in PPO.load(path, device="cpu").policy.features_extractor.state_dict().items()}
    ch = net["norm.weight"].size
    assert ch == 64 and "blocks.3.out.bias" in net and "blocks.4.out.bias" not in net, "engine.c is written for 64 channels and 4 blocks"

    def grouped(w):  # [output, source, input] to [output / 8, source, input, 8 outputs]
        return w.reshape(ch // 8, 8, -1, ch).transpose(0, 2, 3, 1)

    near = lambda w: w.reshape(*w.shape[:2], 9).transpose(0, 2, 1)  # [output, neighbour, input]
    parts = [near(net["first.weight"]).transpose(1, 2, 0), net["first.bias"]]
    for b in range(4):
        block = {k: net[f"blocks.{b}.{k}"] for k in ("norm.weight", "norm.bias", "near.weight", "near.bias", "far.weight", "far.bias", "out.weight", "out.bias")}
        sources = np.concatenate([near(block["near.weight"]), block["far.weight"].reshape(ch, 4, ch)], 1)
        parts += [block["norm.weight"], block["norm.bias"], grouped(sources), block["near.bias"] + block["far.bias"],
                  grouped(block["out.weight"][:, None]), block["out.bias"]]
    parts += [net["norm.weight"], net["norm.bias"]]
    for head in ("score", "value"):
        parts += [net[f"{head}.0.weight"].T, net[f"{head}.0.bias"], net[f"{head}.2.weight"], net[f"{head}.2.bias"]]
    return np.concatenate([p.ravel() for p in parts])


def build(model, out):
    text = lambda data: base64.b64encode(data).decode()
    weights = read_weights(model).astype("<f2")  # half precision: half the size, and close enough
    page = (ROOT / "web/index.html").read_text()
    script = (HERE / "engine.js").read_text()
    for name, value in (("ENGINE", text(compile_engine())), ("WEIGHTS", text(weights.tobytes()))):
        assert script.count(f'"{name}"') == 1
        script = script.replace(f'"{name}"', f'"{value}"')
    assert page.count("\n<script>\n") == 1 and page.count("</title>\n") == 1
    page = page.replace("</title>\n", f'</title>\n<meta name="claude:search" content="{ABOUT}">\n')
    page = page.replace("\n<script>\n", f"\n<script>\n{script}</script>\n\n<script>\n")
    out.write_text(page)
    print(f"Wrote {out} ({len(page) / 1e6:.1f} MB)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=ROOT / "runs/az_seed0/final.zip")
    p.add_argument("--out", type=Path, default=HERE / "ricochet.html")
    args = p.parse_args()
    build(args.model, args.out)
