from ...smp import *
from .multiple_choice import extract_answer_from_item
import numpy as np
import re

C = [0.5, 0.55, 0.6, 0.65, 0.70, 0.75, 0.8, 0.85, 0.9, 0.95]

def calculate_MRA(pred, ans):
    final_score = 0
    r_diff = abs(pred-ans) / ans
    for c in C:
        if r_diff < (1- c):
            final_score+= 1
    return final_score / 10