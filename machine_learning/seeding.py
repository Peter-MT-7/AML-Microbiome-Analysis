"""Lazy TensorFlow import and global seeding."""
import os
import random

import numpy as np

from machine_learning.config import warn

TF_STATE = {}


def get_tf():
    if not TF_STATE:
        import tensorflow as tf
        from tensorflow import keras
        TF_STATE.update(tf=tf, keras=keras)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception as exc:
            warn(f"could not enable TF op determinism: {exc}")
    return TF_STATE["tf"], TF_STATE["keras"]


def set_global_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if TF_STATE:
        TF_STATE["tf"].keras.utils.set_random_seed(seed)
