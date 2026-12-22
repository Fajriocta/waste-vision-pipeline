const PREDICTIONS_SHEET = "predictions";
const TRAINING_SHEET = "training_log";
const DASHBOARD_SHEET = "dashboard";

const LABELS = ["cardboard", "glass", "metal", "paper", "plastic", "trash"];

const STATUS_AUTO = "auto_labeled";
const STATUS_REVIEW = "needs_review";

const PREDICTION_FIELDS = [
  "pred_id",
  "predicted_at",
  "file_name",
  "pred_label",
  "confidence",
  "status",
  "top2_label",
  "reviewed_label",
] as const;

const TRAINING_FIELDS = [
  "run_id",
  "trained_at",
  "test_accuracy",
  "macro_f1",
  "threshold",
  "auto_label_coverage",
] as const;

type PredictionField = (typeof PREDICTION_FIELDS)[number];
type TrainingField = (typeof TRAINING_FIELDS)[number];

const CHART_COLUMN = 8;
const CHART_WIDTH = 620;
const CHART_HEIGHT = 300;
