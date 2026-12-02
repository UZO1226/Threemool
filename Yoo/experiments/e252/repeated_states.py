"""Evaluate identical ensemble inputs once per step, retaining all trajectory rows."""
import numpy as np


def reuse_identical_predictions(env):
    predict = env.dyn.predict

    def predict_once(x, member):
        key = np.ascontiguousarray(np.column_stack([x, member]))
        row_type = np.dtype((np.void, key.itemsize*key.shape[1]))
        _, indices, inverse = np.unique(key.view(row_type).ravel(), return_index=True, return_inverse=True)
        return predict(x[indices], member[indices])[inverse]

    env.dyn.predict = predict_once
