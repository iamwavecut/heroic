# SPDX-License-Identifier: AGPL-3.0-or-later

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import torch
from safetensors.torch import save_file

from heretic.tensor_check import check_tensors, tensor_shapes


class TensorCheckTests(unittest.TestCase):
    def save_checkpoint(self, tensors: dict[str, torch.Tensor]) -> str:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        save_file(tensors, str(Path(temporary_directory.name) / "model.safetensors"))
        return temporary_directory.name

    def test_reads_names_and_shapes_from_a_local_checkpoint(self) -> None:
        directory = self.save_checkpoint(
            {"a.weight": torch.zeros(2, 3), "b.bias": torch.zeros(4)}
        )

        self.assertEqual(
            tensor_shapes(directory),
            {"a.weight": [2, 3], "b.bias": [4]},
        )

    def test_unreadable_location_gives_no_shapes(self) -> None:
        with redirect_stdout(StringIO()):
            self.assertEqual(tensor_shapes("/nonexistent/heretic/checkpoint"), {})

    def test_identical_checkpoint_has_no_differences(self) -> None:
        source = {"a.weight": [2, 3]}
        directory = self.save_checkpoint({"a.weight": torch.zeros(2, 3)})

        with redirect_stdout(StringIO()):
            self.assertEqual(check_tensors(source, directory), {})

    def test_reports_missing_extra_and_reshaped_tensors(self) -> None:
        source = {"kept": [2], "reshaped": [2, 3], "missing": [5]}
        directory = self.save_checkpoint(
            {
                "kept": torch.zeros(2),
                "reshaped": torch.zeros(3, 2),
                "extra": torch.zeros(1),
            }
        )

        with redirect_stdout(StringIO()):
            differences = check_tensors(source, directory)

        self.assertEqual(
            differences,
            {
                "extra": [None, [1]],
                "missing": [[5], None],
                "reshaped": [[2, 3], [3, 2]],
            },
        )

    def test_no_source_inventory_skips_the_check(self) -> None:
        directory = self.save_checkpoint({"a.weight": torch.zeros(1)})

        self.assertIsNone(check_tensors({}, directory))


if __name__ == "__main__":
    unittest.main()
