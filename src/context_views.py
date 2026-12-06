"""Published center-crop geometry with fixed alternative long-axis locations."""

from torchvision import transforms as T
from torchvision.transforms import functional as F


class LongAxisCrop:
    def __init__(self, size, view):
        if view not in ('low', 'high'):
            raise ValueError('Context view must be low or high')
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        if len(self.size) != 2 or min(self.size) < 1:
            raise ValueError('Context crop size must contain two positive dimensions')
        self.view = view

    def __call__(self, image):
        _, height, width = F.get_dimensions(image)
        crop_height, crop_width = self.size
        if height < crop_height or width < crop_width:
            raise ValueError('Published resize is smaller than the requested crop')
        top, left = int(round((height-crop_height)/2)), int(round((width-crop_width)/2))
        if width >= height:
            left = 0 if self.view == 'low' else width-crop_width
        else:
            top = 0 if self.view == 'low' else height-crop_height
        return F.crop(image, top, left, crop_height, crop_width)


def context_transform(transform, view=None):
    if view is None:
        return transform
    layers = list(transform.transforms)
    indexes = [index for index, layer in enumerate(layers) if isinstance(layer, T.CenterCrop)]
    if len(indexes) != 1:
        raise ValueError('Context inference requires exactly one published CenterCrop')
    index = indexes[0]
    layers[index] = LongAxisCrop(layers[index].size, view)
    return T.Compose(layers)
