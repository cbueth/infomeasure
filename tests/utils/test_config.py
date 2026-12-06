"""Test configuration class for the infomeasure module."""

import pytest

from infomeasure.utils import Config


class TestConfig:
    """Test configuration class for the infomeasure module."""

    def test_get(self):
        """Test the get method of the Config class."""
        assert Config.get("base") == "e"

    def test_set(self):
        """Test the set method of the Config class."""
        Config.set("base", 10)
        assert Config.get("base") == 10
        Config.set("base", 2)
        assert Config.get("base") == 2
        Config.set("base", "e")
        assert Config.get("base") == "e"

    def test_set_invalid_key(self):
        """Test setting an invalid key."""
        with pytest.raises(KeyError):
            Config.set("invalid_key", 10)

    def test_get_invalid_key(self):
        """Test getting an invalid key."""
        with pytest.raises(KeyError):
            Config.get("invalid_key")

    def test_set_invalid_value(self):
        """Test setting an invalid value."""
        with pytest.raises(TypeError):
            Config.set("base", "invalid_value")

    @pytest.mark.parametrize(
        "unit, expected_base",
        [
            ("bits", 2),
            ("dits", 10),
            ("shannon", 2),
            ("shannons", 2),
            ("nats", "e"),
            ("hartley", 10),
            ("nat", "e"),
            ("hartleys", 10),
            ("bans", 10),
            ("ban", 10),
            ("bit", 2),
            ("dit", 10),
        ],
    )
    def test_set_get_logarithmic_unit(self, unit, expected_base):
        """Test the set_logarithmic_unit method of the Config class."""
        Config.set_logarithmic_unit(unit)
        assert Config.get("base") == expected_base
        assert (
            unit[:-1] if unit.endswith("s") else unit
        ) in Config.get_logarithmic_unit()
        Config.get_logarithmic_unit_description()

    def test_get_unknown_unit(self):
        """Test getting an unknown logarithmic unit and description."""
        Config.set("base", 3)
        assert Config.get_logarithmic_unit() == "unknown (base 3)"
        with pytest.raises(
            ValueError, match="No description for logarithmic unit: base 3"
        ):
            Config.get_logarithmic_unit_description()

    def test_set_logarithmic_unit_invalid(self):
        """Test setting an invalid logarithmic unit."""
        with pytest.raises(ValueError):
            Config.set_logarithmic_unit("invalid_unit")

    def test_reset(self):
        """Test the reset method of the Config class."""
        Config.set("base", 10)
        Config.set("statistical_test_method", "block_bootstrap")
        Config.set("statistical_test_block_len", 4)
        Config.reset()
        assert Config.get("base") == "e"
        assert Config.get("statistical_test_method") == "permutation_test"
        assert Config.get("statistical_test_block_len") is None

    @pytest.mark.parametrize(
        "method",
        [
            "permutation_test",
            "bootstrap",
            "block_bootstrap",
            "block_permutation",
            "circular_shift",
        ],
    )
    def test_statistical_test_method_options(self, method):
        """All statistical test methods are accepted by Config."""
        try:
            Config.set("statistical_test_method", method)
            assert Config.get("statistical_test_method") == method
        finally:
            Config.reset()

    def test_statistical_test_block_len_validation(self):
        """statistical_test_block_len accepts >= 1 ints or None, and rejects invalid values."""
        try:
            Config.set("statistical_test_block_len", 5)
            assert Config.get("statistical_test_block_len") == 5
            Config.set("statistical_test_block_len", None)
            assert Config.get("statistical_test_block_len") is None

            for bad_val in (0, -3):
                with pytest.raises(ValueError):
                    Config.set("statistical_test_block_len", bad_val)

            for bad_type in (True, False, 1.5, "4"):
                with pytest.raises(TypeError):
                    Config.set("statistical_test_block_len", bad_type)
        finally:
            Config.reset()
