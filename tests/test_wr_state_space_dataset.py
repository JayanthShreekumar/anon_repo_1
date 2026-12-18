import unittest

import numpy as np
import pandas as pd

from data.wr_state_space_dataset import replace_known_sentinels


class ReplaceKnownSentinelsTest(unittest.TestCase):
    def test_carries_previous_chtemp_across_middle_sentinels(self) -> None:
        values = pd.DataFrame(
            {
                "CHTempPort": [140.0, -32768.0, -32768.0, 146.0],
                "EGTp": [600.0, 601.0, 602.0, 603.0],
            }
        )

        cleaned = replace_known_sentinels(values)

        np.testing.assert_array_equal(
            cleaned["CHTempPort"].to_numpy(),
            np.asarray([140.0, 140.0, 140.0, 146.0]),
        )
        np.testing.assert_array_equal(cleaned["EGTp"], values["EGTp"])

    def test_uses_next_valid_chtemp_for_leading_sentinel(self) -> None:
        values = pd.DataFrame({"CHTempPort": [-32768.0, 145.0, 146.0]})

        cleaned = replace_known_sentinels(values)

        np.testing.assert_array_equal(
            cleaned["CHTempPort"].to_numpy(),
            np.asarray([145.0, 145.0, 146.0]),
        )


if __name__ == "__main__":
    unittest.main()
