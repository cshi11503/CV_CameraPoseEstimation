"""Estimate camera poses with VGGT for the strides in configs/experiment.yaml.

Run from the repo root:
python -m methods.vggt.run --device cuda
"""

import argparse
import csv
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

# Shared project utilities
from shared.build_frame_list import build_frame_list
from shared.pose_utils import run_filename, write_tum

# VGGT utilities
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

MODEL_NAME = "facebook/VGGT-1B"


def load_model(device):
    """Load the pretrained VGGT model."""

    model = VGGT.from_pretrained(MODEL_NAME)
    model = model.to(device)
    model.eval()

    return model


