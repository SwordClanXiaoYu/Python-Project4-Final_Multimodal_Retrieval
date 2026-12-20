import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
from pathlib import Path
import io, json, base64, uuid
import numpy as np
from PIL import Image, ImageOps
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from matplotlib.figure import Figure
from clip import CLIP
import uvicorn

root = Path(__file__).resolve().parent
data = root / "demo_data"
local = root / "web_gallery"
local.mkdir(exist_ok=True)
model = CLIP()
rows = []
removed_file = local / "removed.ids"
removed = set(removed_file.read_text().splitlines()) if removed_file.exists() else set()
revision = uuid.uuid4().hex

def register(path, caption, key):
    if key in removed:
        return
    cache = local / (key + ".npz")
    if not cache.exists():
        tmp = cache.with_suffix(".tmp.npz")
        np.savez(tmp, image=model.encode_image(path), text=model.encode_text(caption))
        tmp.replace(cache)
    with np.load(cache) as f:
        rows.append((path, caption, f["image"], f["text"], key))

for item in json.loads((data / "cases.json").read_text(encoding="utf8"))["gallery"]:
    register(data / item["image"], item["text"], item["article_id"])
for record in sorted(local.glob("*.json")):
    register(record.with_suffix(".jpg"), json.loads(record.read_text(encoding="utf8")), record.stem)

app = FastAPI()

@app.get("/")
def home():
    return FileResponse(root / "index.html")

@app.get("/gallery")
def gallery():
    return dict(items=[row[1] for row in rows], revision=revision)

@app.post("/remove")
async def remove(request: Request, ids: list[int]):
    global revision
    if request.headers.get("x-gallery") != "1":
        raise HTTPException(403)
    if request.headers.get("x-version") != revision:
        raise HTTPException(409, "图库已更新，请刷新后重新选择")
    if not ids or min(ids)<0 or max(ids)>=len(rows):
        raise HTTPException(400, "请选择有效图片")
    keys = {rows[i][4] for i in ids}
    tmp = removed_file.with_suffix(".tmp")
    tmp.write_text("\n".join(sorted(removed | keys)))
    tmp.replace(removed_file)
    removed.update(keys)
    rows[:] = [r for r in rows if r[4] not in keys]
    revision = uuid.uuid4().hex
    return gallery()

@app.get("/photo/{i}")
def photo(i: int):
    if not 0 <= i < len(rows):
        raise HTTPException(404)
    return FileResponse(rows[i][0], headers={"Cache-Control":"no-store"})

def chart(ids, scores):
    fig = Figure(figsize=(9, 2.3), tight_layout=True)
    ax = fig.subplots()
    bars = ax.bar([f"#{i+1:02}" for i in ids], scores[ids],
                  color=["#ec592f"] + ["#a8bfc0"]*(len(ids)-1), width=.62)
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.margins(y=.26)
    ax.axhline(0, color="#899999", lw=.6)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_yticks([])
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=125)
    return base64.b64encode(buf.getvalue()).decode()

@app.post("/search")
async def search(request: Request, mode: str, q: str = "", k: int = 5):
    if request.headers.get("x-gallery") != "1" or mode not in ("text","image","add"):
        raise HTTPException(400)
    global revision
    if mode != "add" and not rows:
        raise HTTPException(400, "图库为空，请先加入图片")
    if mode != "add" and request.headers.get("x-version") != revision:
        raise HTTPException(409, "图库已更新，请刷新页面")
    q = q.strip()
    if mode != "image" and not 0 < len(q) <= 400:
        raise HTTPException(400, "请输入英文描述")
    if mode == "text":
        scores = model.similarity(np.vstack([r[2] for r in rows]), model.encode_text(q))[:,0]
    else:
        raw = bytearray()
        async for chunk in request.stream():
            raw.extend(chunk)
            if len(raw) > 10485760:
                raise HTTPException(413, "图片不能超过 10 MB")
        try:
            with Image.open(io.BytesIO(raw)) as im:
                if im.width*im.height > 25000000 or max(im.size)>20*min(im.size):
                    raise ValueError()
                image = ImageOps.exif_transpose(im).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            raise HTTPException(400, "请换一张尺寸适中的有效图片")
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=95)
        if mode == "add":
            key = uuid.uuid4().hex
            path = local / (key+".jpg")
            path.write_bytes(buf.getvalue())
            register(path, q, key)
            path.with_suffix(".json").write_text(json.dumps(q),encoding="utf8")
            revision = uuid.uuid4().hex
            return gallery()
        scores = model.similarity(model.encode_image(buf), np.vstack([r[3] for r in rows]))[0]
    ids = np.argsort(-scores)
    return dict(matches=[[int(i),float(scores[i])] for i in ids[:max(1,k)]], chart=chart(ids,scores))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8040)
