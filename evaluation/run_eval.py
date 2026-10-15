import argparse
import csv
import json
import random
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import psutil

from evaluation.setups import SETUPS

DATA = Path("evaluation/datasets")
SEED = 42

# 