"""Shared definitions (portable version). Set OR_DS to the unpacked package folder (the one that contains images/, manifest.csv, colmap/).
OR_SRC (folder with the original 'Dataset 1', 'Dataset 2', 'Dataset_3'), OR_FFMPEG_BIN and OR_HEIF are only needed to re-extract images."""
import os
DS = os.environ.get("OR_DS", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
W = os.environ.get("OR_W", DS)
SRC = os.environ.get("OR_SRC", "")
FF = os.environ.get("OR_FFMPEG_BIN", "")
HEIF = os.environ.get("OR_HEIF", "")
IMG = os.environ.get("OR_IMAGES", DS + "/images")      # images that match the model (images/ or images_2mp/)
