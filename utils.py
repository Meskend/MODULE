import time

import torchvision


def save_TensorImg(img_tensor, path, nrow=1):
    torchvision.utils.save_image(img_tensor, path, nrow=nrow)


def save_TensorImg_Normalize(img_tensor, path, nrow=1):
    torchvision.utils.save_image(img_tensor, path, nrow=nrow, normalize=True)


def write_loss(writer, loss, epoch):
    writer.add_scalars("loss", loss, epoch)


def write_config(writer, config):
    for key, value in config.items():
        writer.add_text(key, str(value), 0)


def write_config_to_file(config, file_path):
    with open(file_path, "w") as file:
        file.write(time.asctime(time.localtime(time.time())) + "\n")
        for key, value in config.items():
            file.write(f"{key}       {value}\n")
