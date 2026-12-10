#!/usr/bin/env python3
"""Sign-preserving ball square and a patched arctangent.

arb v*v and v**2 return a ball with negative lower bound when v has relative radius above 1/2. This module provides
a sign-preserving square and an atanA with f' = 1/(1+v^2), f'' = -2v/(1+v^2)^2 built on it, and installs them in
pin_model, left_cells and hyperdual. Library module (python-flint balls).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hyperdual as J
import pin_model as R
import left_cells as C1
from pin_model import arb


def sq(v):
    lo, hi = v.lower(), v.upper()
    if lo > 0 or hi < 0:
        a, b = abs(lo), abs(hi)
        m, M = (a, b) if a < b else (b, a)
        return (m * m).union(M * M)
    M = max(abs(lo), abs(hi))
    return arb(0).union(M * M)


def atanA(x):
    v = J.val(x)
    w = 1 + sq(v)
    return J.lift(x, v.atan(), 1 / w, -2 * v / (w * w))


for mod in (R, C1, J, sys.modules[__name__]):
    setattr(mod, "atanA", atanA)
