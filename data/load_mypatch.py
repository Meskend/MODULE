import glob
import os

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ToTensor

from data.data_augmentation import augmentation


def _image_files(directory):
    return sorted(glob.glob(os.path.join(directory, "*.*")))


def _check_aligned(files, message):
    filenames = [[os.path.basename(path) for path in group] for group in files]
    if any(names != filenames[0] for names in filenames[1:]):
        raise AssertionError(message)


class PatchLoading(Dataset):
    def __init__(self, opts, use_augmentation=True):
        self.use_augmentation = use_augmentation
        self.transform = ToTensor()
        self.files_low_ir = _image_files(opts.patch_low_ir)
        self.files_low_vi = _image_files(opts.patch_low_vi)
        self.files_high_ir = _image_files(opts.patch_high_ir)
        self.files_high_vi = _image_files(opts.patch_high_vi)
        files = (
            self.files_low_ir,
            self.files_low_vi,
            self.files_high_ir,
            self.files_high_vi,
        )
        if len({len(group) for group in files}) != 1:
            raise AssertionError(
                "Mismatched image counts: "
                f"IR({len(self.files_low_ir)}), VIS({len(self.files_low_vi)}), "
                f"HIGH_IR({len(self.files_high_ir)}), HIGH_VIS({len(self.files_high_vi)})"
            )
        _check_aligned(files, "File names in the four directories do not match.")

    def __getitem__(self, index):
        paths = (
            self.files_low_ir[index],
            self.files_low_vi[index],
            self.files_high_ir[index],
            self.files_high_vi[index],
        )
        images = [
            Image.open(path).convert(mode)
            for path, mode in zip(paths, ("L", "RGB", "L", "RGB"))
        ]
        if self.use_augmentation:
            mode = int(np.random.randint(0, 8))
            images = [augmentation(image, mode) for image in images]

        low_ir, low_vi, high_ir, high_vi = (
            self.transform(image) for image in images
        )
        return {
            "low_ir_img": low_ir,
            "low_vi_img": low_vi,
            "high_ir_img": high_ir,
            "high_vi_img": high_vi,
        }

    def __len__(self):
        return len(self.files_low_ir)


class EvalLoading(Dataset):
    def __init__(self, opts):
        self.transform = ToTensor()
        self.files_low_ir = _image_files(opts.eval_low_ir)
        self.files_low_vi = _image_files(opts.eval_low_vi)
        self.files_high_ir = _image_files(opts.eval_high_ir)
        self.files_high_vi = _image_files(opts.eval_high_vi)
        files = (
            self.files_low_ir,
            self.files_low_vi,
            self.files_high_ir,
            self.files_high_vi,
        )
        if len({len(group) for group in files}) != 1:
            raise AssertionError(
                "Mismatched image counts: "
                f"IR({len(self.files_low_ir)}), VIS({len(self.files_low_vi)}), "
                f"HIGH_IR({len(self.files_high_ir)}), HIGH_VIS({len(self.files_high_vi)})"
            )
        _check_aligned(files, "File names in the four directories do not match.")

    def __getitem__(self, index):
        paths = (
            self.files_low_ir[index],
            self.files_low_vi[index],
            self.files_high_ir[index],
            self.files_high_vi[index],
        )
        images = [
            self.transform(Image.open(path).convert(mode))
            for path, mode in zip(paths, ("L", "RGB", "L", "RGB"))
        ]
        low_ir, low_vi, high_ir, high_vi = images
        return {
            "low_ir": low_ir,
            "low_vi": low_vi,
            "high_ir": high_ir,
            "high_vi": high_vi,
        }

    def __len__(self):
        return len(self.files_low_ir)


class TestLoading(Dataset):
    def __init__(self, opts):
        self.transform = ToTensor()
        self.files_low_ir = _image_files(opts.test_low_ir)
        self.files_low_vi = _image_files(opts.test_low_vi)
        self.has_high_quality = bool(
            getattr(opts, "test_high_ir", "")
            and getattr(opts, "test_high_vi", "")
        )
        if self.has_high_quality:
            self.files_high_ir = _image_files(opts.test_high_ir)
            self.files_high_vi = _image_files(opts.test_high_vi)
            files = (
                self.files_low_ir,
                self.files_low_vi,
                self.files_high_ir,
                self.files_high_vi,
            )
            _check_aligned(
                files,
                "Test file names in the directories do not match.",
            )
        else:
            files = (self.files_low_ir, self.files_low_vi)
            _check_aligned(
                files,
                "Test file names in IR and VIS directories do not match.",
            )

    def __getitem__(self, index):
        low_ir = self.transform(
            Image.open(self.files_low_ir[index]).convert("L")
        )
        low_vi = self.transform(
            Image.open(self.files_low_vi[index]).convert("RGB")
        )
        sample = {"low_ir": low_ir, "low_vi": low_vi}

        if self.has_high_quality:
            sample["high_ir"] = self.transform(
                Image.open(self.files_high_ir[index]).convert("L")
            )
            sample["high_vi"] = self.transform(
                Image.open(self.files_high_vi[index]).convert("RGB")
            )

        sample["filename"] = os.path.splitext(
            os.path.basename(self.files_low_ir[index])
        )[0]
        return sample

    def __len__(self):
        return len(self.files_low_ir)
