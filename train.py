# Trains a better OCR model
import os
import argparse
import torch
from torch.utils.data import DataLoader
from torch import nn, optim
