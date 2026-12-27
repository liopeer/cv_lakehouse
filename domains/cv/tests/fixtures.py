#
# SPDX-License-Identifier: MIT
# Copyright (c) 2025–2026 Lionel Peer
#
"""Miniature copies of every bronze dataset, so a test never downloads anything.

Each copy has the layout of a real download, archives left out as a link allows. Every
required path that holds no test data is an empty stand-in, so each copy is complete.
"""

import gzip
import json
from pathlib import Path

from PIL import Image as PILImage
from upath import UPath

from lakehouse_cv.sources.source_registry import SOURCE_BY_NAME
from lakehouse_cv.transforms.class_tables import CONFIG_CSV_DIR, ClassDecisions

WIDER_GT_TRAIN = """0--Parade/a.jpg
2
10 20 30 40 0 0 0 0 0 0
50 60 5 5 0 0 0 1 0 0
1--Handshaking/b.jpg
0
0 0 0 0 0 0 0 0 0 0
2--Demonstration/c.jpg
1
0 0 0 0 0 0 0 0 0 0
"""

WIDER_GT_VAL = """3--Riot/d.jpg
1
5 5 20 20 0 0 0 0 0 0
"""

# The header that Open Images publishes for validation and test. The train file adds
# the XClick columns, which no reader uses.
OPEN_IMAGES_HEADER = (
    "ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,"
    "IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside"
)


def _image(path: Path, size: tuple[int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    PILImage.new(mode="RGB", size=size).save(path)


def _open_images_row(
    *, image_id: str, mid: str, box: str, group_of: str = "0", depiction: str = "0"
) -> str:
    """One CSV row. `box` is `XMin,XMax,YMin,YMax`."""
    return f"{image_id},xclick,{mid},1,{box},0,0,{group_of},{depiction},0"


def complete_with_stand_ins(root: Path, name: str) -> Path:
    """Create every required path of a source that the test data left out."""
    for published_file in SOURCE_BY_NAME[name].published_files:
        path = root / (published_file.unpacked_path or published_file.path)
        if path.exists():
            continue
        if published_file.unpacked_path is not None:
            path.mkdir(parents=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    return root


def make_pp4av(root: Path) -> UPath:
    """PP4AV, as its Hugging Face repository unpacks."""
    for city in ("zurich", "fisheye"):
        _image(path=root / "data" / "images" / city / "a.png", size=(200, 100))
    labels = root / "data" / "annotations"
    (labels / "zurich").mkdir(parents=True)
    (labels / "fisheye").mkdir(parents=True)
    (labels / "zurich" / "a.txt").write_text("0 0.5 0.5 0.1 0.2\n1 0.25 0.5 0.5 0.5\n")
    (labels / "fisheye" / "a.txt").write_text("0 0.5 0.5 0.5 0.5\n")
    # The unfiltered labels hold one more face. No reader takes them.
    soiling = root / "data" / "soiling_annotations" / "zurich"
    soiling.mkdir(parents=True)
    (soiling / "a.txt").write_text(
        "0 0.5 0.5 0.1 0.2\n0 0.1 0.1 0.1 0.1\n1 0.25 0.5 0.5 0.5\n"
    )
    return UPath(complete_with_stand_ins(root=root, name="pp4av"))


def make_wider_face(root: Path) -> UPath:
    """WIDER FACE, with the zero count block and an annotator rejected box."""
    for event, name in (
        ("0--Parade", "a.jpg"),
        ("1--Handshaking", "b.jpg"),
        ("2--Demonstration", "c.jpg"),
    ):
        _image(path=root / "WIDER_train" / "images" / event / name, size=(200, 150))
    _image(path=root / "WIDER_val" / "images" / "3--Riot" / "d.jpg", size=(100, 100))

    split = root / "wider_face_split"
    split.mkdir(parents=True)
    (split / "wider_face_train_bbx_gt.txt").write_text(WIDER_GT_TRAIN)
    (split / "wider_face_val_bbx_gt.txt").write_text(WIDER_GT_VAL)
    return UPath(complete_with_stand_ins(root=root, name="wider_face"))


def make_coco(root: Path) -> UPath:
    """COCO, with a crowd box, a cat and an image without a box."""
    _image(path=root / "train2017" / "000000000001.jpg", size=(100, 80))
    _image(path=root / "train2017" / "000000000002.jpg", size=(60, 60))
    _image(path=root / "val2017" / "000000000003.jpg", size=(50, 50))
    annotations = root / "annotations_trainval2017" / "annotations"
    annotations.mkdir(parents=True)
    categories = [{"id": 1, "name": "person"}, {"id": 17, "name": "cat"}]
    train = {
        "images": [
            {"id": 1, "file_name": "000000000001.jpg", "width": 100, "height": 80},
            {"id": 2, "file_name": "000000000002.jpg", "width": 60, "height": 60},
        ],
        "annotations": [
            _coco_box(box_id=10, image_id=1, category_id=1, bbox=[10, 20, 30, 40]),
            _coco_box(box_id=11, image_id=1, category_id=17, bbox=[0, 0, 5, 5]),
            _coco_box(
                box_id=12, image_id=1, category_id=1, bbox=[0, 0, 100, 80], iscrowd=1
            ),
        ],
        "categories": categories,
    }
    val = {
        "images": [
            {"id": 3, "file_name": "000000000003.jpg", "width": 50, "height": 50}
        ],
        "annotations": [
            _coco_box(box_id=13, image_id=3, category_id=1, bbox=[5, 5, 20, 20])
        ],
        "categories": categories,
    }
    (annotations / "instances_train2017.json").write_text(json.dumps(train))
    (annotations / "instances_val2017.json").write_text(json.dumps(val))
    return UPath(complete_with_stand_ins(root=root, name="coco"))


def make_objects365(root: Path) -> UPath:
    """Objects365, with a crowd, a fake and a reflected box.

    The boxes of the train images are not in the order of the images.
    """
    _image(path=root / "train" / "patch0" / "objects365_v1_00000001.jpg", size=(90, 70))
    _image(
        path=root / "train" / "patch16" / "objects365_v2_00900002.jpg", size=(60, 60)
    )
    _image(
        path=root / "val" / "images" / "v1" / "patch0" / "objects365_v1_00000003.jpg",
        size=(50, 50),
    )
    categories = [{"id": 1, "name": "Person"}, {"id": 140, "name": "Cat"}]
    train = {
        "images": [
            _objects365_image(
                image_id=1, folder="v1/patch0", name="v1_00000001", size=(90, 70)
            ),
            _objects365_image(
                image_id=900002, folder="v2/patch16", name="v2_00900002", size=(60, 60)
            ),
            # The labels name this image, but no archive holds it.
            _objects365_image(
                image_id=320532, folder="v1/patch6", name="v1_00320532", size=(50, 50)
            ),
        ],
        "annotations": [
            _objects365_box(image_id=900002, category_id=140, bbox=[1.5, 2, 10, 10]),
            _objects365_box(
                image_id=1, category_id=1, bbox=[10, 20, 30, 40], isreflected=1
            ),
            _objects365_box(image_id=1, category_id=1, bbox=[0, 0, 80, 60], iscrowd=1),
            _objects365_box(image_id=1, category_id=140, bbox=[5, 5, 9, 9], isfake=1),
            _objects365_box(image_id=320532, category_id=1, bbox=[5, 5, 9, 9]),
        ],
        # The published file lists its categories after its boxes.
        "categories": categories,
    }
    val = {
        "images": [
            _objects365_image(
                image_id=3, folder="v1/patch0", name="v1_00000003", size=(50, 50)
            )
        ],
        "annotations": [
            _objects365_box(image_id=3, category_id=1, bbox=[5, 5, 20, 20])
        ],
        "categories": categories,
    }
    labels = root / "train" / "zhiyuan_objv2_train"
    labels.mkdir(parents=True)
    (labels / "zhiyuan_objv2_train.json").write_text(json.dumps(train))
    (root / "val" / "zhiyuan_objv2_val.json").write_text(json.dumps(val))
    return UPath(complete_with_stand_ins(root=root, name="objects365"))


def _objects365_image(
    *, image_id: int, folder: str, name: str, size: tuple[int, int]
) -> dict[str, object]:
    return {
        "id": image_id,
        "file_name": f"images/{folder}/objects365_{name}.jpg",
        "width": size[0],
        "height": size[1],
    }


def _objects365_box(
    *,
    image_id: int,
    category_id: int,
    bbox: list[float],
    iscrowd: int = 0,
    isfake: int = 0,
    isreflected: int = 0,
) -> dict[str, object]:
    return {
        "image_id": image_id,
        "category_id": category_id,
        "bbox": bbox,
        "iscrowd": iscrowd,
        "isfake": isfake,
        "isreflected": isreflected,
    }


def make_lvis(root: Path) -> UPath:
    """LVIS on the images of the COCO fixture. Its val split takes a train2017 image.

    The train image boxes its persons in part. The val image holds no licence plate.
    """
    categories = [
        {"id": 642, "name": "license_plate", "synset": "license_plate.n.01"},
        {"id": 793, "name": "person", "synset": "person.n.01"},
    ]
    train = {
        "images": [
            _lvis_image(
                image_id=1,
                folder="train2017",
                size=(100, 80),
                not_exhaustive_category_ids=(793,),
            )
        ],
        "annotations": [
            _lvis_box(box_id=1, image_id=1, category_id=642, bbox=[50, 50, 20, 10]),
            _lvis_box(box_id=2, image_id=1, category_id=793, bbox=[10, 20, 30, 40]),
        ],
        "categories": categories,
    }
    val = {
        "images": [
            _lvis_image(
                image_id=2,
                folder="train2017",
                size=(60, 60),
                neg_category_ids=(642,),
            )
        ],
        "annotations": [],
        "categories": categories,
    }
    for split, content in (("train", train), ("val", val)):
        folder = root / f"lvis_v1_{split}.json"
        folder.mkdir(parents=True)
        (folder / f"lvis_v1_{split}.json").write_text(json.dumps(content))
    return UPath(complete_with_stand_ins(root=root, name="lvis"))


def make_coco_wholebody(root: Path) -> UPath:
    """COCO-WholeBody on the COCO fixture: one face, one face that is not annotated."""
    root.mkdir(parents=True, exist_ok=True)
    train = {
        "images": [
            _coco_wholebody_image(image_id=1, folder="train2017", size=(100, 80))
        ],
        "annotations": [
            _coco_box(box_id=10, image_id=1, category_id=1, bbox=[10, 20, 30, 40])
            | _parts(face_box=[15, 22, 8, 8], face_valid=True),
            _coco_box(box_id=12, image_id=1, category_id=1, bbox=[60, 5, 30, 40])
            | _parts(face_box=[0, 0, 0, 0], face_valid=False),
        ],
        "categories": [{"id": 1, "name": "person"}],
    }
    val = {
        "images": [_coco_wholebody_image(image_id=3, folder="val2017", size=(50, 50))],
        "annotations": [],
        "categories": [{"id": 1, "name": "person"}],
    }
    (root / "coco_wholebody_train_v1.0.json").write_text(json.dumps(train))
    (root / "coco_wholebody_val_v1.0.json").write_text(json.dumps(val))
    return UPath(complete_with_stand_ins(root=root, name="coco_wholebody"))


def make_textocr(root: Path) -> UPath:
    """TextOCR, with a word that no one can read and an image without a word."""
    images = root / "train_val_images" / "train_images"
    for image_id in ("aaa", "bbb", "ccc"):
        _image(path=images / f"{image_id}.jpg", size=(100, 50))
    train = {
        "imgs": {
            image_id: _textocr_image(image_id=image_id) for image_id in ("aaa", "bbb")
        },
        "anns": {
            "aaa_1": _textocr_word(image_id="aaa", bbox=[10, 10, 20, 10], text="HI"),
            "aaa_2": _textocr_word(image_id="aaa", bbox=[40, 10, 20, 10], text="."),
        },
        "imgToAnns": {"aaa": ["aaa_1", "aaa_2"], "bbb": []},
    }
    val = {
        "imgs": {"ccc": _textocr_image(image_id="ccc")},
        "anns": {},
        "imgToAnns": {"ccc": []},
    }
    (root / "TextOCR_0.1_train.json").write_text(json.dumps(train))
    (root / "TextOCR_0.1_val.json").write_text(json.dumps(val))
    return UPath(complete_with_stand_ins(root=root, name="textocr"))


def _textocr_image(*, image_id: str) -> dict[str, object]:
    """Every image names a file in train/, also an image of the val split."""
    return {
        "id": image_id,
        "width": 100,
        "height": 50,
        "set": "train",
        "file_name": f"train/{image_id}.jpg",
    }


def _textocr_word(*, image_id: str, bbox: list[int], text: str) -> dict[str, object]:
    return {
        "id": f"{image_id}_{bbox[0]}",
        "image_id": image_id,
        "bbox": bbox,
        "utf8_string": text,
        "points": [0, 0, 1, 0, 1, 1, 0, 1],
        "area": bbox[2] * bbox[3],
    }


def make_hiertext(root: Path) -> UPath:
    """HierText. One train line holds a printed word and a word that no one can read."""
    train_words = [
        _hiertext_word(vertices=[[10, 10], [30, 12], [30, 20], [10, 18]]),
        _hiertext_word(
            vertices=[[40, 10], [60, 10], [60, 20], [40, 20]],
            legible=False,
            handwritten=True,
        ),
    ]
    annotations = {
        "train": [_hiertext_image(image_id="ddd", words=train_words)],
        "validation": [{**_hiertext_image(image_id="eee", words=[]), "paragraphs": []}],
        "test": [
            _hiertext_image(
                image_id="fff",
                words=[
                    _hiertext_word(
                        vertices=[[5, 5], [15, 5], [15, 40], [5, 40]], vertical=True
                    )
                ],
            )
        ],
    }
    gt = root / "gt"
    gt.mkdir(parents=True)
    for split, images in annotations.items():
        _image(path=root / split / f"{images[0]['image_id']}.jpg", size=(80, 60))
        with gzip.open(gt / f"{split}.jsonl.gz", mode="wt") as handle:
            json.dump({"info": {"version": "v1.0"}, "annotations": images}, handle)
    return UPath(complete_with_stand_ins(root=root, name="hiertext"))


def _hiertext_image(
    *, image_id: str, words: list[dict[str, object]]
) -> dict[str, object]:
    line = {"vertices": [], "legible": True, "words": words}
    return {
        "image_id": image_id,
        "image_width": 80,
        "image_height": 60,
        "paragraphs": [{"vertices": [], "legible": True, "lines": [line]}],
    }


def _hiertext_word(
    *,
    vertices: list[list[int]],
    legible: bool = True,
    handwritten: bool = False,
    vertical: bool = False,
) -> dict[str, object]:
    return {
        "vertices": vertices,
        "text": "word",
        "legible": legible,
        "handwritten": handwritten,
        "vertical": vertical,
    }


def _coco_url(*, image_id: int, folder: str) -> str:
    return f"http://images.cocodataset.org/{folder}/{image_id:012d}.jpg"


def _lvis_image(
    *,
    image_id: int,
    folder: str,
    size: tuple[int, int],
    neg_category_ids: tuple[int, ...] = (),
    not_exhaustive_category_ids: tuple[int, ...] = (),
) -> dict[str, object]:
    """An LVIS image names no file, only its COCO URL."""
    return {
        "id": image_id,
        "coco_url": _coco_url(image_id=image_id, folder=folder),
        "width": size[0],
        "height": size[1],
        "neg_category_ids": list(neg_category_ids),
        "not_exhaustive_category_ids": list(not_exhaustive_category_ids),
    }


def _coco_wholebody_image(
    *, image_id: int, folder: str, size: tuple[int, int]
) -> dict[str, object]:
    return {
        "id": image_id,
        "file_name": f"{image_id:012d}.jpg",
        "coco_url": _coco_url(image_id=image_id, folder=folder),
        "width": size[0],
        "height": size[1],
    }


def _lvis_box(
    *, box_id: int, image_id: int, category_id: int, bbox: list[int]
) -> dict[str, object]:
    return {
        "id": box_id,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": bbox,
        "segmentation": [[0, 0, 1, 0, 1, 1]],
    }


def _parts(*, face_box: list[int], face_valid: bool) -> dict[str, object]:
    """The part boxes of one person. The hands are never annotated here."""
    return {
        "face_box": face_box,
        "face_valid": face_valid,
        "lefthand_box": [0, 0, 0, 0],
        "lefthand_valid": False,
        "righthand_box": [0, 0, 0, 0],
        "righthand_valid": False,
        "keypoints": [0] * 51,
    }


def _coco_box(
    *, box_id: int, image_id: int, category_id: int, bbox: list[int], iscrowd: int = 0
) -> dict[str, object]:
    return {
        "id": box_id,
        "image_id": image_id,
        "category_id": category_id,
        "bbox": bbox,
        "iscrowd": iscrowd,
        "segmentation": [[0, 0, 1, 0, 1, 1]],
    }


def make_open_images(root: Path) -> UPath:
    """Open Images. Bronze keeps every class, so the CSV holds a non PII row too."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "validation-annotations-bbox.csv").write_text(
        "\n".join(
            [
                OPEN_IMAGES_HEADER,
                _open_images_row(
                    image_id="aaa", mid="/m/0dzct", box="0.1,0.2,0.25,0.5"
                ),
                _open_images_row(
                    image_id="aaa", mid="/m/01jfm_", box="0.5,1.0,0.5,1.0"
                ),
                # A cat. Silver keeps it, the PII view drops it.
                _open_images_row(image_id="aaa", mid="/m/01yrx", box="0.0,0.3,0.0,0.3"),
                # A crowd of faces, then a drawing of one. The reader drops both.
                _open_images_row(
                    image_id="aaa", mid="/m/0dzct", box="0.0,1.0,0.0,1.0", group_of="1"
                ),
                _open_images_row(
                    image_id="aaa", mid="/m/0dzct", box="0.0,1.0,0.0,1.0", depiction="1"
                ),
                # No image. The reader skips it.
                _open_images_row(image_id="bbb", mid="/m/0dzct", box="0.0,1.0,0.0,1.0"),
            ]
        )
        + "\n"
    )
    (root / "test-annotations-bbox.csv").write_text(
        "\n".join(
            [
                OPEN_IMAGES_HEADER,
                _open_images_row(
                    image_id="ccc", mid="/m/01jfm_", box="0.2,0.4,0.2,0.4"
                ),
            ]
        )
        + "\n"
    )
    (root / "oidv6-train-annotations-bbox.csv").write_text(
        "\n".join(
            [
                OPEN_IMAGES_HEADER,
                _open_images_row(image_id="d1e", mid="/m/0dzct", box="0.1,0.5,0.1,0.5"),
            ]
        )
        + "\n"
    )
    # Not sorted by ImageID, as the published files are not either.
    (root / "validation-annotations-human-imagelabels-boxable.csv").write_text(
        "ImageID,Source,LabelName,Confidence\n"
        "bbb,verification,/m/0dzct,1\n"
        "aaa,verification,/m/0dzct,1\n"
        "aaa,verification,/m/01jfm_,1\n"
        "aaa,verification,/m/04yx4,0\n"
        # A class that no synset names. Its claim drops.
        "aaa,verification,/m/0unmapped,1\n"
    )
    (root / "test-annotations-human-imagelabels-boxable.csv").write_text(
        "ImageID,Source,LabelName,Confidence\n"
    )
    (root / "train-annotations-human-imagelabels-boxable.csv").write_text(
        "ImageID,Source,LabelName,Confidence\nd1e,verification,/m/0dzct,1\n"
    )
    _image(path=root / "validation" / "aaa.jpg", size=(100, 200))
    _image(path=root / "test" / "ccc.jpg", size=(50, 50))
    _image(path=root / "train_d" / "d1e.jpg", size=(40, 40))
    (root / "bbox_labels_600_hierarchy.json").write_text(
        json.dumps(
            {
                "LabelName": "/m/0bl9f",
                "Subcategory": [
                    {
                        "LabelName": "/m/01g317",
                        "Subcategory": [{"LabelName": "/m/0dzct"}],
                    },
                    {"LabelName": "/m/01jfm_"},
                ],
            }
        )
    )
    return UPath(complete_with_stand_ins(root=root, name="open_images"))


# A few synsets in the format of WordNet 3.0. The offsets are made up.
WORDNET_SYNSETS = {
    "00000001": ("entity", (), "that which exists"),
    "00000002": ("person", ("00000001",), "a human being"),
    "00000003": ("face", ("00000001",), "the front of the human head"),
    "00000004": ("head", ("00000001",), "the upper part of the human body"),
    "00000005": ("license_plate", ("00000001",), "a plate with a registration number"),
    "00000006": ("man", ("00000002",), "an adult male person"),
    "00000007": ("cat", ("00000001",), "a feline mammal"),
    "00000008": ("word", ("00000001",), "a unit of language"),
}

# The class of each category that a fixture boxes. LVIS names its synsets itself.
FIXTURE_SOURCE_CLASS_MAP = """dataset,source_class,class_name,mapped_by
coco,cat,cat.n.01,lvis_name
coco,person,person.n.01,lvis_name
coco_wholebody,face,face.n.01,manual
coco_wholebody,person,person.n.01,manual
hiertext,word,word.n.01,manual
objects365,cat,cat.n.01,lvis_name
objects365,person,person.n.01,lvis_name
open_images,/m/01g317,person.n.01,lvis_name
open_images,/m/01jfm_,license_plate.n.01,manual
open_images,/m/01yrx,cat.n.01,manual
open_images,/m/04yx4,man.n.01,manual
open_images,/m/0dzct,face.n.01,lvis_name
pp4av,face,face.n.01,manual
pp4av,license_plate,license_plate.n.01,manual
textocr,word,word.n.01,manual
wider_face,face,face.n.01,manual
"""

FIXTURE_TARGET_CLASSES = (
    "face.n.01",
    "head.n.01",
    "license_plate.n.01",
    "person.n.01",
    "word.n.01",
)


def make_wordnet(root: Path) -> UPath:
    """WordNet 3.0 as its archive unpacks, with a licence line on top of each file."""
    dict_dir = root / "WordNet-3.0" / "dict"
    dict_dir.mkdir(parents=True)
    licence = "  1 This software and database is being provided to you\n"
    (dict_dir / "index.noun").write_text(
        licence
        + "".join(
            f"{lemma} n 1 0 1 0 {offset}\n"
            for offset, (lemma, _, _) in sorted(
                WORDNET_SYNSETS.items(), key=lambda item: item[1][0]
            )
        )
    )
    (dict_dir / "data.noun").write_text(
        licence
        + "".join(
            f"{offset} 03 n 01 {lemma} 0 {len(hypernyms):03d}"
            + "".join(f" @ {target} n 0000" for target in hypernyms)
            + f" | {gloss}\n"
            for offset, (lemma, hypernyms, gloss) in WORDNET_SYNSETS.items()
        )
    )
    return UPath(root)


def write_class_decisions(csv_dir: Path) -> Path:
    """Write decision CSV files that fit the WordNet and bronze fixtures."""
    csv_dir.mkdir(parents=True)
    (csv_dir / "source_class_map.csv").write_text(FIXTURE_SOURCE_CLASS_MAP)
    (csv_dir / "custom_classes.csv").write_text(
        "class_name,display_name,description,parent\n"
        "other.n.01,other,A source category that no class names,entity.n.01\n"
    )
    (csv_dir / "part_of_edges.csv").write_text("child,parent\nface.n.01,head.n.01\n")
    (csv_dir / "target_classes.csv").write_text(
        "class_name\n" + "".join(f"{name}\n" for name in FIXTURE_TARGET_CLASSES)
    )
    return csv_dir


def read_class_by_source(dataset: str) -> dict[str, str]:
    """Return the class of each category of a source, as config/classes maps it."""
    if dataset == "lvis":
        return {"license_plate": "license_plate.n.01", "person": "person.n.01"}
    decisions = ClassDecisions.read_csv_files(CONFIG_CSV_DIR)
    return {
        row["source_class"]: row["class_name"]
        for row in decisions.source_class_map
        if row["dataset"] == dataset
    }


BUILDERS = {
    "open_images": make_open_images,
    "wider_face": make_wider_face,
    "pp4av": make_pp4av,
    "coco": make_coco,
    "lvis": make_lvis,
    "coco_wholebody": make_coco_wholebody,
    "textocr": make_textocr,
    "hiertext": make_hiertext,
    "objects365": make_objects365,
}


def make_all(root: Path) -> dict[str, UPath]:
    """Build every dataset, WordNet and the class decisions, and return the paths."""
    return {
        **{name: build(root / name) for name, build in BUILDERS.items()},
        "wordnet": make_wordnet(root / "wordnet"),
        "class_decisions": UPath(write_class_decisions(root / "class_decisions")),
    }
