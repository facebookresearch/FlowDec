# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from scripts.estimate_flowdec_params import per_band_rmse


class PerBandRMSETest(unittest.TestCase):
    def test_complex_frames(self):
        diff = torch.tensor([[3 + 4j, 0, 0, 0], [1j, -1j, 1, -1]])
        torch.testing.assert_close(per_band_rmse(diff), torch.tensor([2.5, 1.0]))

    def test_single_frame(self):
        diff = torch.tensor([[3 + 4j], [0j]])
        torch.testing.assert_close(per_band_rmse(diff), torch.tensor([5.0, 0.0]))
