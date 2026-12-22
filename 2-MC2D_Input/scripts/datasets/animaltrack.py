"""AnimalTrack species IDs shared by both detectors and COCO evaluation."""

from operator import index

# Source GT column 8 and COCO category_id are 1-based. Both detectors use 0-based IDs.
CLASS_NAMES = (
    "chicken", "deer", "dolphin", "duck", "goose",
    "horse", "penguin", "pig", "rabbit", "zebra",
)


def to_model_id(category_id: int) -> int:
    """Convert an AnimalTrack/COCO category ID to a foreground label."""
    category_id = index(category_id)
    if not 1 <= category_id <= len(CLASS_NAMES):
        raise ValueError(f"Unknown AnimalTrack category: {category_id}")
    return category_id - 1


def to_category_id(model_id: int) -> int:
    """Convert a predicted foreground label back to its original category."""
    model_id = index(model_id)
    if not 0 <= model_id < len(CLASS_NAMES):
        raise ValueError(f"Unknown AnimalTrack foreground label: {model_id}")
    return model_id + 1


def coco_categories() -> list[dict]:
    return [{"id": to_category_id(i), "name": name} for i, name in enumerate(CLASS_NAMES)]
