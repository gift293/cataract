from .annotation_validator import eligible, validate


def coco(rows):
    annotations = []
    for r in rows:
        if r["bbox"]:
            validate(r["bbox"], r)
        if eligible(r) and r["bbox"]:
            annotations.append(
                dict(
                    id=r["annotation_id"],
                    image_id=r["id"],
                    category_id=1,
                    bbox=r["bbox"],
                    area=r["area"],
                    iscrowd=0,
                )
            )
    return dict(
        images=rows, annotations=annotations, categories=[dict(id=1, name="lens")]
    )
