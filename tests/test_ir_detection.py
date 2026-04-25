#!/usr/bin/env python3
"""
Tests for IR Drone Detection
=============================
Unit tests for IR augmentation, dataset loading, and model inference.
"""

import sys
import os
import unittest
import tempfile
import shutil
from pathlib import Path

import numpy as np
import cv2
import torch

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.ir_augmentations import (
    IRNoiseAugmentation,
    IRContrastAugmentation,
    IRHistogramNormalization,
    IRAugmentationPipeline,
    RGBToIRTransform,
)
from src.models.dronenet import DroneNet


class TestIRAugmentations(unittest.TestCase):
    """Test IR augmentation pipeline."""
    
    def setUp(self):
        """Create test image."""
        self.test_img = np.random.randint(0, 255, (320, 320, 3), dtype=np.uint8)
        self.gray_img = np.random.randint(0, 255, (320, 320), dtype=np.uint8)
    
    def test_noise_augmentation(self):
        """Test noise augmentation produces valid output."""
        aug = IRNoiseAugmentation(apply_prob=1.0)
        result = aug(self.test_img)
        
        self.assertEqual(result.shape, self.test_img.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.all(result >= 0))
        self.assertTrue(np.all(result <= 255))
    
    def test_contrast_augmentation(self):
        """Test contrast augmentation."""
        aug = IRContrastAugmentation(apply_prob=1.0)
        result = aug(self.test_img)
        
        self.assertEqual(result.shape, self.test_img.shape)
        self.assertEqual(result.dtype, np.uint8)
    
    def test_histogram_normalization(self):
        """Test histogram normalization."""
        aug = IRHistogramNormalization(apply_prob=1.0)
        result = aug(self.test_img)
        
        # Output might be grayscale converted back to BGR
        self.assertEqual(len(result.shape), 3)
        self.assertEqual(result.dtype, np.uint8)
    
    def test_full_pipeline(self):
        """Test complete IR augmentation pipeline."""
        pipeline = IRAugmentationPipeline()
        result = pipeline(self.test_img)
        
        self.assertEqual(len(result.shape), 3)
        self.assertEqual(result.dtype, np.uint8)
    
    def test_rgb_to_ir_transform(self):
        """Test RGB to IR conversion."""
        transform = RGBToIRTransform()
        result = transform(self.test_img)
        
        self.assertEqual(result.shape, self.test_img.shape)
        self.assertEqual(result.dtype, np.uint8)


class TestDroneNetModel(unittest.TestCase):
    """Test DroneNet model."""
    
    def setUp(self):
        """Create model instance."""
        self.model = DroneNet(num_classes=1, img_size=320)
        self.device = "cpu"
    
    def test_model_forward(self):
        """Test model forward pass."""
        batch = torch.randn(2, 3, 320, 320)
        
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(batch)
        
        # Check output shapes
        self.assertIn("heatmap", outputs)
        self.assertIn("offset", outputs)
        self.assertIn("size", outputs)
        
        self.assertEqual(outputs["heatmap"].shape[0], 2)
        self.assertEqual(outputs["heatmap"].shape[1], 1)  # num_classes
    
    def test_model_detect(self):
        """Test detection on numpy image."""
        # Create a test image
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        self.model.eval()
        detections = self.model.detect(
            test_image, conf_threshold=0.1, nms_threshold=0.5
        )
        
        # Detections may be empty, that's ok
        self.assertIsInstance(detections, list)
    
    def test_model_loss(self):
        """Test loss computation."""
        batch = torch.randn(2, 3, 320, 320)
        targets = [
            {"boxes": torch.tensor([[100, 100, 150, 150]], dtype=torch.float32)},
            {"boxes": torch.tensor([[50, 50, 100, 100]], dtype=torch.float32)},
        ]
        
        self.model.train()
        outputs = self.model(batch)
        losses = self.model.compute_loss(outputs, targets)
        
        self.assertIn("total", losses)
        self.assertIn("heatmap", losses)
        self.assertTrue(losses["total"].item() >= 0)


class TestDatasetLoading(unittest.TestCase):
    """Test dataset loading functionality."""
    
    def setUp(self):
        """Create temporary dataset."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create directory structure
        img_dir = Path(self.temp_dir) / "train" / "images"
        lbl_dir = Path(self.temp_dir) / "train" / "labels"
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        
        # Create test images and labels
        for i in range(5):
            img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            cv2.imwrite(str(img_dir / f"test_{i}.jpg"), img)
            
            with open(lbl_dir / f"test_{i}.txt", 'w') as f:
                f.write("0 0.5 0.5 0.1 0.1\n")
        
        self.img_dir = img_dir
        self.lbl_dir = lbl_dir
    
    def tearDown(self):
        """Cleanup temporary files."""
        shutil.rmtree(self.temp_dir)
    
    def test_dataset_initialization(self):
        """Test IRDroneDataset can be created."""
        # Import here to avoid issues
        from train_ir_dronenet import IRDroneDataset
        
        dataset = IRDroneDataset(
            images_dir=str(self.img_dir),
            labels_dir=str(self.lbl_dir),
            img_size=320,
            augment=False,
        )
        
        self.assertEqual(len(dataset), 5)
    
    def test_dataset_getitem(self):
        """Test dataset item retrieval."""
        from train_ir_dronenet import IRDroneDataset
        
        dataset = IRDroneDataset(
            images_dir=str(self.img_dir),
            labels_dir=str(self.lbl_dir),
            img_size=320,
            augment=False,
            ir_augment=False,
        )
        
        image, target = dataset[0]
        
        self.assertEqual(image.shape, (3, 320, 320))
        self.assertIn("boxes", target)
        self.assertEqual(target["boxes"].shape[1], 4)


class TestInferenceOnIRImage(unittest.TestCase):
    """Test inference on sample IR image."""
    
    def test_inference_on_original_jpg(self):
        """Test model can run inference on the user's IR image."""
        ir_image_path = Path(__file__).parent.parent / "data" / "sample_videos" / "original.jpg"
        
        if not ir_image_path.exists():
            self.skipTest("IR image not found")
        
        # Load image
        image = cv2.imread(str(ir_image_path))
        self.assertIsNotNone(image)
        
        # Create model
        model = DroneNet(num_classes=1, img_size=320)
        model.eval()
        
        # Use the detect() method which handles preprocessing
        detections = model.detect(
            image, conf_threshold=0.01, nms_threshold=0.5
        )
        
        # Should not crash
        self.assertIsInstance(detections, list)
        print(f"   IR image inference: {len(detections)} raw detections")


if __name__ == "__main__":
    print("=" * 60)
    print("🧪 Running IR Detection Tests")
    print("=" * 60)
    
    unittest.main(verbosity=2)
