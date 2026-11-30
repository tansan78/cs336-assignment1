from pathlib import Path, PurePosixPath

import modal

(DATA_PATH := Path("data_output")).mkdir(exist_ok=True)

SUNET_ID = "santan"

app = modal.App(f"basics-{SUNET_ID}")
user_volume = modal.Volume.from_name(f"basics-{SUNET_ID}", create_if_missing=True, version=2)


def build_image(*, include_tests: bool = False) -> modal.Image:
    image = modal.Image.debian_slim(python_version="3.12").apt_install("wget", "gzip")
    image = image.pip_install_from_pyproject("pyproject.toml")
    image = image.add_local_python_source("cs336_basics", "tests", "scripts")
    image = image.add_local_dir("tests/fixtures", remote_path="/root/tests/fixtures")
    image = image.add_local_file(
        local_path="data/TinyStoriesV2-GPT4-valid.bin", 
        remote_path="/root/data/TinyStoriesV2-GPT4-valid.bin"
    )
    return image


VOLUME_MOUNTS: dict[str | PurePosixPath, modal.Volume | modal.CloudBucketMount] = {
    f"/root/{DATA_PATH}": user_volume,
}
