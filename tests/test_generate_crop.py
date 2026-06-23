import unittest

from PIL import Image

import generate


class DummyTokenizer:
    def encode(self, text, add_special_tokens=False):
        # Make lengths easy to reason about without depending on HF tokenizer.
        return [ord(ch) for ch in text]


class GenerateCropHelpersTest(unittest.TestCase):
    def test_dynamic_preprocess_wide_image_uses_two_horizontal_crops(self):
        image = Image.new("RGB", (800, 400), "white")
        crops, crop_shape = generate.dynamic_preprocess(image, image_size=640)

        self.assertEqual(crop_shape, (2, 1))
        self.assertEqual(len(crops), 2)
        self.assertEqual(crops[0].size, (640, 640))

    def test_prepare_image_tensors_small_crop_mode_uses_global_only(self):
        image = Image.new("RGB", (400, 200), "white")
        global_tensor, local_tensor, crop_shape = generate.prepare_image_tensors(
            image, crop_mode=True, base_size=1024, image_size=640
        )

        self.assertEqual(tuple(global_tensor.shape), (1, 1024, 1024, 3))
        self.assertIsNone(local_tensor)
        self.assertEqual(crop_shape, (1, 1))

    def test_crop_token_count_matches_feature_count_formula(self):
        token_block = generate.build_image_tokens(
            image_size=640, base_size=1024, crop_mode=True, crop_shape=(2, 1)
        )
        expected = generate.expected_image_feature_count(
            image_size=640, base_size=1024, crop_mode=True, crop_shape=(2, 1)
        )

        self.assertEqual(len(token_block), 483)
        self.assertEqual(len(token_block), expected)

    def test_build_input_tokens_keeps_bos_and_mask_count(self):
        tokens, mask = generate.build_input_tokens(
            DummyTokenizer(),
            "A<image>B",
            has_image=True,
            image_size=640,
            base_size=1024,
            crop_mode=True,
            crop_shape=(2, 1),
        )

        self.assertEqual(tokens[0], generate.BOS_ID)
        self.assertFalse(mask[0])
        self.assertEqual(sum(mask), 483)
        self.assertEqual(len(tokens), len(mask))

    def test_no_crop_1024_count_remains_base_compatible(self):
        self.assertEqual(
            generate.expected_image_feature_count(
                image_size=1024, base_size=1024, crop_mode=False, crop_shape=(1, 1)
            ),
            273,
        )


if __name__ == "__main__":
    unittest.main()
