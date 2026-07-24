# src.inference package — structured JSON extraction pipeline
#
# Public API:
#   generate.run_inference()         — single-sample generation
#   generate.run_batch_inference()   — padded-batch generation
#   postprocess.postprocess_single() — full post-processing for one sample
#   postprocess.postprocess_batch()  — batch post-processing with repair stats
#   postprocess.RepairStats          — repair-rate tracking dataclass
#   pipeline.batch_predict()         — end-to-end orchestrator
#   pipeline.BatchPredictionResult   — structured result from batch_predict
