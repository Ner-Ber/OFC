"""
"""

import datetime
import logging
import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mpl_colors
import sys
import tqdm
from ofc import grid
from absl import app, flags


DEFAULT_FORECASTS_CACHE_RELATIVE_DIR = os.path.join(
    os.path.dirname(__file__), "..", "results/saved_grids"
)

_GRID_TYPE = flags.DEFINE_string(
    "grid_type",
    "NNCoulombFrictionCountTime",
    "Type of grid to use. Options: NNCoulombFrictionCountTime, "
    "NNCoulombFrictionGrid, ThermalOFCGrid.",
)

_RUNNING_STEPS = flags.DEFINE_integer(
    "running_steps",
    10_000,
    "Number of steps to run the grid.",
)

_TRANSIENT_STEPS = flags.DEFINE_integer(
    'transient_steps',
    0,
    'Number of transient steps to run before saving.',
)

_GRID_HEIGHT = flags.DEFINE_integer(
    "grid_height",
    128,
    "Height of the grid.",
)

_GRID_WIDTH = flags.DEFINE_integer(
    "grid_width",
    None,
    "Width of the grid.",
)

_BOUNDARY_SIZE = flags.DEFINE_integer(
    "boundary_size",
    0,
    "Size of the boundary.",
)

_STORE_EVERY = flags.DEFINE_integer(
    "store_every",
    1,
    "Save every n steps.",
)

_SAVE_EVERY = flags.DEFINE_integer(
    "save_every",
    400,
    "size of splits to save as file.",
)


_GRID_PARAMS = flags.DEFINE_multi_string(
    'grid_param',
    [],  # Default value is an empty list
    'Define ADDITIONAL grid parameters as KEY=VALUE pairs. Can be specified multiple times.'
    'Example: --grid_param=f_s=0.01 --grid_param=alpha=2.4'
)


_PROG_BAR = flags.DEFINE_boolean('show_prog_bar', True, 'Show progress bar.')

_CACHE_DIR = flags.DEFINE_string(
    "cache_dir", DEFAULT_FORECASTS_CACHE_RELATIVE_DIR, "Forecasts cache directory."
)

_WARNING_FILTER = flags.DEFINE_string(
    "warning_filter",
    'ignore',
    "Filter warnings level for warnings.filterwarnings(''warning_filter''). Defaults to ''ignore''"
)


def _parse_kv_pair(kv_string: str):
  """Parses a 'key=value' string into a (key, value) tuple, with type inference."""
  if '=' not in kv_string:
    raise ValueError(f"Invalid grid_param format: '{kv_string}'. Expected 'key=value'.")

  key, value_str = kv_string.split('=', 1)  # Split only on the first '='

  # Attempt to infer type (simple inference for common types)
  if value_str.lower() in ('true', 'false'):
    return key, value_str.lower() == 'true'
  try:
    return key, int(value_str)
  except ValueError:
    pass
  try:
    return key, float(value_str)
  except ValueError:
    pass
  # If no other type, keep as string
  return key, value_str


def _parse_grid_params_to_kwargs():
  grid_kwargs = {}
  for param_str in _GRID_PARAMS.value:
    try:
      key, value = _parse_kv_pair(param_str)
      grid_kwargs[key] = value
    except ValueError as e:
      print(f"Warning: Skipping malformed model_param '{param_str}': {e}")
      # Or raise an error: raise app.UsageError(f"Invalid --model_param: {e}")
  return grid_kwargs


def _create_total_kwargs():
  """Creates a dictionary of all parameters for the grid."""
  total_kwargs = {
      'n': _GRID_HEIGHT.value,
      'm': (_GRID_WIDTH.value if
            (_GRID_WIDTH.value is not None) else _GRID_HEIGHT.value),
      'boundary_size': _BOUNDARY_SIZE.value,
      'store_every': _STORE_EVERY.value,
  }
  grid_kwargs = _parse_grid_params_to_kwargs()
  total_kwargs.update(grid_kwargs)
  return total_kwargs


def main(_):
  warnings.filterwarnings(_WARNING_FILTER.value, category=RuntimeWarning)
  grid_kwargs = _create_total_kwargs()

  logging.info(f"Constructing grid with parameters: {grid_kwargs}")
  grid_creator = getattr(grid, _GRID_TYPE.value)
  grid_inst = grid_creator(**grid_kwargs)
  logging.info(f"Grid created: {grid_inst}")
  now_str = datetime.datetime.now().strftime("%y%m%d_%H%M%S")
  save_dir = os.path.join(_CACHE_DIR.value, f'{now_str}_{str(grid_inst)}')
  os.makedirs(save_dir)
  logging.info(f"Creating directory for saving: {save_dir}")
  logging.info('Running grid...')
  grid_inst.run(
      _RUNNING_STEPS.value,
      transient_steps=_TRANSIENT_STEPS.value,
      display_progress=_PROG_BAR.value,
      save_split_len=_SAVE_EVERY.value,
      split_saving_dir=save_dir,
  )
  logging.info('Grid run completed.')
  logging.info(f"Saving grid to {_CACHE_DIR.value}...")
  saving_comment = f"_steps{_RUNNING_STEPS.value}_transient_{_TRANSIENT_STEPS.value}"
  # make a sub directory with todays date and time:
  grid_inst.save_grid_inst(save_dir, saving_comment)
  # save the json file with the parameters used to create the grid
  grid_inst.save_json(save_dir, saving_comment)

  # try_grid = grid.NNCoulombFrictionGrid(
  # try_grid = grid.NNCoulombFrictionCountTime(
  #     f_s=10,
  #     increment=0.01,
  #     alpha=0.2,
  #     n=128,
  #     m=128,
  #     boundary_size=2,
  #     store_every=1,
  # )
  # # try_grid.run(10000, transient_steps=10000, progress=True)
  # try_grid.run(10_000, transient_steps=0, display_progress=True)


if __name__ == "__main__":
  app.run(main)
