"""HTTP workflow checks using the real checkpoints and an isolated annotation DB."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import classifier, database
from backend.main import app


async def request(method, path, body=b"", query="", content_type="application/octet-stream"):
    messages = []
    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}
    async def send(message):
        messages.append(message)
    await app({"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
               "method": method, "scheme": "http", "path": path, "raw_path": path.encode(),
               "query_string": query.encode(), "root_path": "", "server": ("test", 80),
               "client": ("test", 1), "headers": [(b"content-type", content_type.encode())]}, receive, send)
    payload = b"".join(item.get("body", b"") for item in messages[1:])
    return messages[0]["status"], json.loads(payload) if payload else None


class ClassifierAPITest(unittest.IsolatedAsyncioTestCase):
    async def test_catalog_and_evaluation_examples(self):
        status, catalog = await request("GET", "/classifier/models")
        self.assertEqual(status, 200)
        self.assertEqual(len(catalog["models"]), 6)
        self.assertEqual(catalog["split_counts"], {"train": 600, "val": 150, "test": 150})
        for model in catalog["models"]:
            status, result = await request("GET", f"/classifier/results/{model['id']}")
            self.assertEqual(status, 200)
            self.assertEqual(len(result["examples"]), 150)
            self.assertEqual(sum(item["correct"] for item in result["examples"]), model["correct"])
            self.assertEqual(sum(map(sum, result["confusion_matrix"])), 150)
            self.assertEqual(len(result["history"]), 100)

    async def test_prediction_matches_saved_evaluation_for_every_checkpoint(self):
        report = classifier.read_json(classifier.OUTPUTS / "test_results.json")
        for row in report["results"]:
            # Check one failure and one success when available.
            examples = [next(p for p in row["predictions"] if p["actual"] == p["predicted"]),
                        next(p for p in row["predictions"] if p["actual"] != p["predicted"])]
            for example in examples:
                content = (classifier.ROOT / "data" / "hw2" / example["path"]).read_bytes()
                status, result = await request("POST", "/classifier/predict", content,
                                               f"model_id={row['model']}_{row['selection']}&compare=false")
                self.assertEqual(status, 200)
                self.assertEqual(result["predictions"][0]["predicted_class"], example["predicted"])
                self.assertAlmostEqual(sum(p["probability"] for p in result["predictions"][0]["probabilities"]), 1, places=5)

    async def test_compare_same_image_and_input_errors(self):
        content = (classifier.ROOT / "public" / "samples" / "image_044.jpg").read_bytes()
        status, result = await request("POST", "/classifier/predict", content)
        self.assertEqual(status, 200)
        self.assertEqual([p["model_id"] for p in result["predictions"]],
                         ["convnext_loss", "mlp_loss", "fixed_fusion_loss"])
        for body, query, expected in [(b"", "", 400), (b"not an image", "", 400),
                                      (content, "model_id=unknown", 404),
                                      (b"x" * (10 * 1024 * 1024 + 1), "", 413)]:
            status, _ = await request("POST", "/classifier/predict", body, query)
            self.assertEqual(status, expected)
        status, _ = await request("GET", "/classifier/results/unknown")
        self.assertEqual(status, 404)

    async def test_missing_model_data_has_clear_error(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(classifier, "OUTPUTS", Path(directory)):
            status, result = await request("GET", "/classifier/models")
            self.assertEqual(status, 503)
            self.assertIn("README", result["detail"])

    async def test_annotation_workflow_still_works(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(database, "DATABASE_PATH", Path(directory) / "annotations.db"):
            database.initialize_database()
            status, images = await request("GET", "/images")
            self.assertEqual(status, 200)
            self.assertEqual(len(images), 50)
            image_id = images[0]["id"]
            body = json.dumps(dict(label="test", x=0.1, y=0.1, width=0.2, height=0.2)).encode()
            status, annotation = await request("POST", f"/images/{image_id}/annotations", body, content_type="application/json")
            self.assertEqual(status, 201)
            status, rows = await request("GET", f"/images/{image_id}/annotations")
            self.assertEqual(len(rows), 1)
            status, _ = await request("DELETE", f"/annotations/{annotation['id']}")
            self.assertEqual(status, 204)


if __name__ == "__main__":
    unittest.main()
