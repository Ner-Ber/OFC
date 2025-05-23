import unittest
import numpy as np
import parameterized

from ofc import grid


class TestGridFunctionalitySimpleGrid(unittest.TestCase):

  def setUp(self):
    self.test_grid_template = np.zeros((3, 3))
    self.test_grid_template[1, 1] = 1
    self.alpha = 0.25         # coupling. 1 - no loss, 0 - entire loss of energy
    self.f_s = 10

  def _init_grid(self, increment=0.01):
    self.grid_inst = grid.NNCoulombFrictionCountTime(
        f_s=self.f_s,
        increment=increment,
        alpha=self.alpha,
        n=3,
        m=3,
        boundary_size=0,
        save_every=None,
    )

  def _zero_the_grid(self, center_val):
    self.grid_inst.grid = np.zeros_like(self.test_grid_template)
    self.grid_inst.grid[1, 1] = center_val
    print("grid_inst.grid after zero\n", self.grid_inst.grid)

  @parameterized.parameterized.expand([
      ('immediate_avalanche', 10, 0.01, 0),
      ('delayed avalanche', 9, 0.01, 100),
  ])
  def test_time_to_event_center_at_f_s(self, name, center_val, increment, expected_dt):
    self._init_grid(increment)
    self._zero_the_grid(center_val)
    observables = self.grid_inst._update_step()
    expected_grid = np.zeros((3, 3))
    expected_grid += np.array([[0, 1, 0],
                               [1, 0, 1],
                               [0, 1, 0]]) * (self.f_s / 4)
    print("expected grid\n", expected_grid)
    print("grid_inst.grid\n", self.grid_inst.grid)
    self.assertTrue(np.allclose(self.grid_inst.grid, expected_grid))
    print("observables['dt']\n", observables["dt"])
    self.assertTrue(np.allclose(observables["dt"], expected_dt))

  # def test_time_to_event_center_at_f_s_2(self):
  #   observables = self.grid_inst._update_step()
  #   expected_grid = np.zeros((3, 3))
  #   expected_grid += np.array([[0, 1, 0],
  #                             [1, 0, 1],
  #                             [0, 1, 0]]) * (self.f_s / 4)
  #   print("expected grid\n", expected_grid)
  #   print("grid_inst.grid\n", self.grid_inst.grid)
  #   self.assertTrue(np.allclose(self.grid_inst.grid, expected_grid))
  #   self.assertTrue(np.allclose(observables["dt"], 0))


# if __name__ == "__main__":
#   unittest.main()
