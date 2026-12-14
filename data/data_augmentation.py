from torchvision import transforms


def rotate(degrees, image):
    return transforms.RandomRotation(degrees=degrees)(image)


def flip_vertical(image):
    return transforms.RandomVerticalFlip(p=1)(image)


def flip_horizon(image):
    return transforms.RandomHorizontalFlip(p=1)(image)


def rotate_and_flip(degree, image):
    return flip_vertical(rotate(degree, image))


def augmentation(image, mode):
    if mode == 0:
        return image
    if mode == 1:
        return flip_horizon(image)
    if mode == 2:
        return flip_vertical(image)
    if mode == 3:
        return rotate((90, 90), image)
    if mode == 4:
        return rotate((180, 180), image)
    if mode == 5:
        return rotate((270, 270), image)
    if mode == 6:
        return rotate_and_flip((90, 90), image)
    if mode == 7:
        return rotate_and_flip((270, 270), image)
