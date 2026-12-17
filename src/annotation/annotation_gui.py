import tkinter as tk
from tkinter import messagebox
from collections import Counter
from PIL import Image, ImageTk
from .annotation_manager import BASE, RAW, OUT, read, write, confirm


def launch(rows, history, args):
    feedback = args.task == "feedback-lens"
    predictions = {}
    if feedback:
        predictions = read(OUT / args.model_version / "predictions/all.json", {})
        if not predictions:
            raise ValueError("请先运行 detect-lens")
    ids = [i for i, r in enumerate(rows) if not feedback or r["split"] == "train"]
    cursor = BASE / (
        (args.task + args.model_version if feedback else args.task) + ".json"
    )
    pos = read(cursor, 0) % len(ids)
    root = tk.Tk()
    root.title("晶状体整体可见边界 · " + args.task)
    label = tk.Label(root)
    label.pack()
    bar = tk.Frame(root)
    bar.pack()
    canvas = tk.Canvas(
        root,
        bg="#16191c",
        width=min(1250, root.winfo_screenwidth() - 60),
        height=min(800, root.winfo_screenheight() - 220),
    )
    canvas.pack()
    root.update()
    box = pred = photo = drag = None
    undo = []
    sx = sy = 1

    def paint():
        canvas.delete("box")
        if box:
            x, y, w, h = box
            canvas.create_rectangle(
                x * sx,
                y * sy,
                (x + w) * sx,
                (y + h) * sy,
                outline="lime",
                width=2,
                tags="box",
            )
            for a in (x, x + w):
                for b in (y, y + h):
                    canvas.create_rectangle(
                        a * sx - 4,
                        b * sy - 4,
                        a * sx + 4,
                        b * sy + 4,
                        fill="lime",
                        tags="box",
                    )

    def show(delta=0):
        nonlocal pos, box, pred, photo, sx, sy, drag
        pos = (pos + delta) % len(ids)
        write(cursor, pos)
        r = rows[ids[pos]]
        pred = predictions.get(r["file_name"])
        if feedback and (not pred or pred["sha"] != r["image_sha256"]):
            raise ValueError("预测与原图不匹配，请重新推理")
        undo.clear()
        drag = None
        box = (pred or r)["bbox"]
        with Image.open(RAW / r["file_name"]) as im:
            im.thumbnail((canvas.winfo_width() - 4, canvas.winfo_height() - 4))
            sx, sy = im.width / r["width"], im.height / r["height"]
            photo = ImageTk.PhotoImage(im)
        canvas.delete("all")
        canvas.create_image(0, 0, image=photo, anchor="nw")
        counts = Counter(rows[j]["annotation_status"] for j in ids)
        info = f"{pos + 1}/{len(ids)}  {r['file_name']}  {r['split']}  {r['annotation_status']}  已确认 {sum(rows[j]['reviewed'] for j in ids)} 未标 {counts['UNLABELED']} 待复核 {counts['NEEDS_REVIEW']}"
        if pred:
            info += f"  {pred['model']} {pred['status']} {pred['score']:.3f}"
            if pred["bbox"]:
                x, y, w, h = pred["bbox"]
                canvas.create_rectangle(
                    x * sx, y * sy, (x + w) * sx, (y + h) * sy, outline="red", width=4
                )
        label.config(text=info)
        paint()

    def point(e):
        r = rows[ids[pos]]
        return max(0, min(round(e.x / sx), r["width"])), max(
            0, min(round(e.y / sy), r["height"])
        )

    def start(e):
        nonlocal drag
        a, b = point(e)
        undo.append(box)
        mode = "draw"
        if box:
            x, y, w, h = box
            for u in (x, x + w):
                for v in (y, y + h):
                    if abs(a - u) * sx < 9 and abs(b - v) * sy < 9:
                        drag = ("draw", 2 * x + w - u, 2 * y + h - v)
                        return
            if x <= a <= x + w and y <= b <= y + h:
                mode = "move"
        drag = (mode, a, b)

    def motion(e):
        nonlocal box
        if not drag:
            return
        mode, a, b = drag
        u, v = point(e)
        if mode == "move":
            x, y, w, h = undo[-1]
            r = rows[ids[pos]]
            box = [
                max(0, min(x + u - a, r["width"] - w)),
                max(0, min(y + v - b, r["height"] - h)),
                w,
                h,
            ]
        elif u != a and v != b:
            box = [min(a, u), min(b, v), abs(a - u), abs(b - v)]
        paint()

    def edit(clear):
        nonlocal box
        if clear:
            undo.append(box)
            box = None
        elif undo:
            box = undo.pop()
        paint()

    def commit(status):
        r = rows[ids[pos]]
        if (r["reviewed"] or status == "INVISIBLE") and not messagebox.askyesno(
            "人工确认", "确认保存 " + status + " 并替换当前记录？"
        ):
            return
        try:
            confirm(
                rows,
                history,
                ids[pos],
                box,
                status,
                args.annotator,
                pred or r.get("prediction"),
            )
        except ValueError as exc:
            messagebox.showwarning("检查标注", str(exc))
            return
        show(1)

    for title, fn in [
        ("上一张", lambda: show(-1)),
        ("下一张", lambda: show(1)),
        ("删除重画", lambda: edit(True)),
        ("撤销", lambda: edit(False)),
        ("确认当前框并继续", lambda: commit("MANUAL")),
        ("待复核", lambda: commit("NEEDS_REVIEW")),
        ("不可见", lambda: commit("INVISIBLE")),
    ]:
        tk.Button(bar, text=title, command=fn).pack(side="left")
    canvas.bind("<Button-1>", start)
    canvas.bind("<B1-Motion>", motion)
    show()
    root.mainloop()
