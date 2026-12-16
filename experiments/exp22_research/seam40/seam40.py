"""Frozen experimental raw-row companion to Prime05 v1. One instance per scan.
The output is a ranking score for the official threshold. Never backdate a trigger.
"""
from collections import deque
import numpy as np

def combine_score(prime05_score, support):
    if support >= 40.0:
        return max(float(prime05_score), support / (support + 10.0))
    return float(prime05_score)

class Seam40:
    def __init__(self):
        self.prev = None
        self.slopes = deque(maxlen=5)
        self.next_y = 0
        self.support = 0.0

    def step(self, y, row_trace, row_retrace, prime05_score):
        if y != self.next_y or y >= 1024:
            raise ValueError(f'Expected next row {self.next_y}, got {y}')
        t = np.asarray(row_trace, dtype=np.float32)
        r = np.asarray(row_retrace, dtype=np.float32)
        if t.ndim != 1 or t.shape != r.shape or (y and self.prev.shape != t.shape):
            raise ValueError('Inconsistent trace/retrace row shapes')
        if not (np.isfinite(t).all() and np.isfinite(r).all() and 0 <= prime05_score <= 1):
            raise ValueError('Invalid input')
        off = np.median(t-r, keepdims=True)
        h = np.minimum(t - 0.5*off, r + 0.5*off).astype(np.float64)
        if self.prev is not None:
            dy = h - self.prev
            self.slopes.append(dy - np.median(dy))
        self.prev = h
        self.next_y += 1
        self.support = 0.0
        if y >= 105:
            a,b,jump,c,d = self.slopes
            bound = np.maximum.reduce([abs(a),abs(b),abs(c),abs(d)])
            self.support = float(np.clip(jump - 1.25*bound - 0.2,0.,1.).sum())
        return combine_score(prime05_score,self.support)
